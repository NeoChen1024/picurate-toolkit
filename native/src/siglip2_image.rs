//! SigLIP2 NaFlex image tower, matching Google's official bilinear position resampling and attention pooling.

use crate::arena::ScratchVec;
use crate::blob::Blob;
use crate::error::{Error, Result};
use crate::image::{SIGLIP_PATCH, resize_f32_bilinear_aa_hwc};
use crate::ops::{
    AttentionMask, Int8PackedKeys, Int8PackedValues, LinearPart, LinearWeight, PrepackedKeys,
    add_in_place, attention_key_panels, attention_online, attention_online_packed,
    attention_scratch_len, attention_value_blocks, avx512_vnni_supported, gelu_tanh_in_place,
    layer_norm, linear, linear_fused, pack_attention_keys, pack_attention_keys_u8,
    pack_attention_values, pack_attention_values_i8, padded_attention_keys,
    scatter_heads_row_major, with_attention_workspace,
};
use crate::siglip2::Siglip2TextModel;
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Debug, Clone, Deserialize)]
pub struct Siglip2VisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub layer_norm_eps: f32,
    pub hidden_act: String,
    pub patch_size: usize,
    pub position_embedding_grid: usize,
}

#[derive(Clone, Copy)]
struct VisionAttentionJob {
    batch_index: usize,
    head: usize,
    qb: usize,
    qcount: usize,
}

struct VisionLayerWeights<'a> {
    layer_norm1_weight: &'a [f32],
    layer_norm1_bias: &'a [f32],
    q_weight: LinearWeight<'a>,
    q_bias: &'a [f32],
    k_weight: LinearWeight<'a>,
    k_bias: &'a [f32],
    v_weight: LinearWeight<'a>,
    v_bias: &'a [f32],
    out_weight: LinearWeight<'a>,
    out_bias: &'a [f32],
    layer_norm2_weight: &'a [f32],
    layer_norm2_bias: &'a [f32],
    fc1_weight: LinearWeight<'a>,
    fc1_bias: &'a [f32],
    fc2_weight: LinearWeight<'a>,
    fc2_bias: &'a [f32],
}

/// SigLIP2 NaFlex vision tower loaded from a full SigLIP2 blob.
pub struct Siglip2VisionModel<'a> {
    config: Siglip2VisionConfig,
    patch_weight: LinearWeight<'a>,
    patch_bias: &'a [f32],
    position_embedding: &'a [f32],
    layers: Vec<VisionLayerWeights<'a>>,
    post_norm_weight: &'a [f32],
    post_norm_bias: &'a [f32],
    pool_latent: &'a [f32],
    pool_q_weight: LinearWeight<'a>,
    pool_q_bias: &'a [f32],
    pool_kv_weight: LinearWeight<'a>,
    pool_kv_bias: &'a [f32],
    pool_out_weight: LinearWeight<'a>,
    pool_out_bias: &'a [f32],
    pool_norm_weight: &'a [f32],
    pool_norm_bias: &'a [f32],
    pool_fc1_weight: LinearWeight<'a>,
    pool_fc1_bias: &'a [f32],
    pool_fc2_weight: LinearWeight<'a>,
    pool_fc2_bias: &'a [f32],
    int8_attention: bool,
}

fn shape2(rows: usize, cols: usize) -> [usize; 2] {
    [rows, cols]
}

impl<'a> Siglip2VisionModel<'a> {
    pub fn from_blob(blob: &'a Blob) -> Result<Self> {
        let metadata = blob.metadata();
        if metadata.model != "siglip2" {
            return Err(Error::new(format!(
                "blob model {:?} is not a full siglip2 model",
                metadata.model
            )));
        }
        let vision_value = metadata
            .config
            .get("vision")
            .ok_or_else(|| Error::new("SigLIP2 full config is missing `vision`"))?;
        let config: Siglip2VisionConfig = serde_json::from_value(vision_value.clone())?;
        if config.hidden_act != "gelu_pytorch_tanh" {
            return Err(Error::new(format!(
                "unsupported SigLIP2 vision activation {:?}",
                config.hidden_act
            )));
        }
        if config.num_hidden_layers == 0
            || config.hidden_size == 0
            || config.num_attention_heads == 0
        {
            return Err(Error::new("invalid SigLIP2 vision geometry"));
        }
        if config.hidden_size % config.num_attention_heads != 0
            || config.hidden_size / config.num_attention_heads == 0
        {
            return Err(Error::new(
                "SigLIP2 vision hidden_size must be divisible by num_attention_heads",
            ));
        }
        let hidden = config.hidden_size;
        let mlp = config.intermediate_size;
        let patch_size = config.patch_size;
        if patch_size != SIGLIP_PATCH {
            return Err(Error::new(format!(
                "unsupported SigLIP2 vision patch size {patch_size}"
            )));
        }
        let patch_dim = patch_size * patch_size * 3;
        let patch_weight = blob.linear_exact(
            "vision_model.embeddings.patch_embedding.weight",
            &shape2(hidden, patch_dim),
        )?;
        let patch_bias =
            blob.tensor_exact("vision_model.embeddings.patch_embedding.bias", &[hidden])?;
        let pos_grid = config.position_embedding_grid;
        let position_embedding = blob.tensor_exact(
            "vision_model.embeddings.position_embedding.weight",
            &shape2(pos_grid * pos_grid, hidden),
        )?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for index in 0..config.num_hidden_layers {
            let prefix = format!("vision_model.encoder.layers.{index}");
            let name = |suffix: &str| format!("{prefix}.{suffix}");
            layers.push(VisionLayerWeights {
                layer_norm1_weight: blob.tensor_exact(&name("layer_norm1.weight"), &[hidden])?,
                layer_norm1_bias: blob.tensor_exact(&name("layer_norm1.bias"), &[hidden])?,
                q_weight: blob
                    .linear_exact(&name("self_attn.q_proj.weight"), &shape2(hidden, hidden))?,
                q_bias: blob.tensor_exact(&name("self_attn.q_proj.bias"), &[hidden])?,
                k_weight: blob
                    .linear_exact(&name("self_attn.k_proj.weight"), &shape2(hidden, hidden))?,
                k_bias: blob.tensor_exact(&name("self_attn.k_proj.bias"), &[hidden])?,
                v_weight: blob
                    .linear_exact(&name("self_attn.v_proj.weight"), &shape2(hidden, hidden))?,
                v_bias: blob.tensor_exact(&name("self_attn.v_proj.bias"), &[hidden])?,
                out_weight: blob
                    .linear_exact(&name("self_attn.out_proj.weight"), &shape2(hidden, hidden))?,
                out_bias: blob.tensor_exact(&name("self_attn.out_proj.bias"), &[hidden])?,
                layer_norm2_weight: blob.tensor_exact(&name("layer_norm2.weight"), &[hidden])?,
                layer_norm2_bias: blob.tensor_exact(&name("layer_norm2.bias"), &[hidden])?,
                fc1_weight: blob.linear_exact(&name("mlp.fc1.weight"), &shape2(mlp, hidden))?,
                fc1_bias: blob.tensor_exact(&name("mlp.fc1.bias"), &[mlp])?,
                fc2_weight: blob.linear_exact(&name("mlp.fc2.weight"), &shape2(hidden, mlp))?,
                fc2_bias: blob.tensor_exact(&name("mlp.fc2.bias"), &[hidden])?,
            });
        }

        let post_norm_weight =
            blob.tensor_exact("vision_model.post_layernorm.weight", &[hidden])?;
        let post_norm_bias = blob.tensor_exact("vision_model.post_layernorm.bias", &[hidden])?;

        let pool_in_proj_weight = blob.tensor_exact(
            "vision_model.head.attention.in_proj_weight",
            &shape2(3 * hidden, hidden),
        )?;
        let pool_in_proj_bias =
            blob.tensor_exact("vision_model.head.attention.in_proj_bias", &[3 * hidden])?;
        let pool_q_weight = LinearWeight::RowMajor(&pool_in_proj_weight[..hidden * hidden]);
        let pool_kv_weight = LinearWeight::RowMajor(&pool_in_proj_weight[hidden * hidden..]);
        let pool_q_bias = &pool_in_proj_bias[..hidden];
        let pool_kv_bias = &pool_in_proj_bias[hidden..];
        let pool_latent = blob.tensor_exact("vision_model.head.probe", &[1, 1, hidden])?;
        let pool_out_weight = blob.linear_exact(
            "vision_model.head.attention.out_proj.weight",
            &shape2(hidden, hidden),
        )?;
        let pool_out_bias =
            blob.tensor_exact("vision_model.head.attention.out_proj.bias", &[hidden])?;
        let pool_norm_weight =
            blob.tensor_exact("vision_model.head.layernorm.weight", &[hidden])?;
        let pool_norm_bias = blob.tensor_exact("vision_model.head.layernorm.bias", &[hidden])?;
        let pool_fc1_weight =
            blob.linear_exact("vision_model.head.mlp.fc1.weight", &shape2(mlp, hidden))?;
        let pool_fc1_bias = blob.tensor_exact("vision_model.head.mlp.fc1.bias", &[mlp])?;
        let pool_fc2_weight =
            blob.linear_exact("vision_model.head.mlp.fc2.weight", &shape2(hidden, mlp))?;
        let pool_fc2_bias = blob.tensor_exact("vision_model.head.mlp.fc2.bias", &[hidden])?;

        Ok(Self {
            config,
            patch_weight,
            patch_bias,
            position_embedding,
            layers,
            post_norm_weight,
            post_norm_bias,
            pool_latent,
            pool_q_weight,
            pool_q_bias,
            pool_kv_weight,
            pool_kv_bias,
            pool_out_weight,
            pool_out_bias,
            pool_norm_weight,
            pool_norm_bias,
            pool_fc1_weight,
            pool_fc1_bias,
            pool_fc2_weight,
            pool_fc2_bias,
            int8_attention: blob.is_w8a8_quantized() && avx512_vnni_supported(),
        })
    }

    pub fn config(&self) -> &Siglip2VisionConfig {
        &self.config
    }

    /// Encode a batch of padded patch grids: `patches` `[batch, seq_len, 768]` normalized to [-1, 1],
    /// `patch_coord` `[batch, seq_len, 2]` (row, col), `patch_valid` `[batch, seq_len]` 0/1.
    /// Returns raw `[batch, hidden_size]` tower embeddings.
    pub fn encode_with_trace<F>(
        &self,
        patches: &[f32],
        patch_coord: &[i64],
        patch_valid: &[u8],
        batch: usize,
        seq_len: usize,
        mut trace: F,
    ) -> Result<Vec<f32>>
    where
        F: FnMut(&str, &[f32], &[usize]) -> Result<()>,
    {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let mlp = cfg.intermediate_size;
        let heads = cfg.num_attention_heads;
        let head_dim = hidden / heads;
        let eps = cfg.layer_norm_eps;
        let patch_dim = cfg.patch_size * cfg.patch_size * 3;
        if batch == 0 || seq_len == 0 {
            return Err(Error::new(
                "SigLIP2 vision batch and seq_len must be positive",
            ));
        }
        if patches.len() != batch * seq_len * patch_dim
            || patch_coord.len() != batch * seq_len * 2
            || patch_valid.len() != batch * seq_len
        {
            return Err(Error::new("SigLIP2 vision input shapes mismatch"));
        }
        if patch_valid.iter().any(|&value| value > 1) {
            return Err(Error::new("SigLIP2 patch_valid must contain 0/1 values"));
        }
        let m = batch * seq_len;

        let mut x = ScratchVec::zeroed(m * hidden);
        linear(
            patches,
            m,
            patch_dim,
            hidden,
            self.patch_weight,
            Some(self.patch_bias),
            &mut x,
        );

        // Resample the learned 16x16 position grid once per distinct (rows, cols) shape, then add position
        // embeddings to valid patches.
        let pos_grid = cfg.position_embedding_grid;
        let mut resized_cache: HashMap<(usize, usize), Vec<f32>> = HashMap::new();
        let mut grids = Vec::with_capacity(batch);
        for b in 0..batch {
            let mut rows = 0usize;
            let mut cols = 0usize;
            for i in 0..seq_len {
                if patch_valid[b * seq_len + i] == 0 {
                    continue;
                }
                let row = patch_coord[(b * seq_len + i) * 2];
                let col = patch_coord[(b * seq_len + i) * 2 + 1];
                if row < 0 || col < 0 {
                    return Err(Error::new("valid SIGLIP2 patch has negative coordinate"));
                }
                rows = rows.max(row as usize + 1);
                cols = cols.max(col as usize + 1);
            }
            if rows == 0 || cols == 0 {
                return Err(Error::new(format!(
                    "SigLIP2 image {b} has no valid patches"
                )));
            }
            grids.push((rows, cols));
            if !resized_cache.contains_key(&(rows, cols)) {
                let table = resize_f32_bilinear_aa_hwc(
                    self.position_embedding,
                    pos_grid,
                    pos_grid,
                    hidden,
                    rows,
                    cols,
                )?;
                resized_cache.insert((rows, cols), table);
            }
        }
        for b in 0..batch {
            let (rows, cols) = grids[b];
            let table = resized_cache
                .get(&(rows, cols))
                .ok_or_else(|| Error::new("missing resized SigLIP2 position table"))?;
            for i in 0..seq_len {
                let token = b * seq_len + i;
                if patch_valid[token] == 0 {
                    continue;
                }
                let row = patch_coord[token * 2] as usize;
                let col = patch_coord[token * 2 + 1] as usize;
                if row >= rows || col >= cols {
                    return Err(Error::new("SigLIP2 patch coordinate exceeds its grid"));
                }
                let source = &table[(row * cols + col) * hidden..(row * cols + col + 1) * hidden];
                let dst = &mut x[token * hidden..(token + 1) * hidden];
                for d in 0..hidden {
                    dst[d] += source[d];
                }
            }
        }
        trace("image_patch_embedding", &x, &[batch, seq_len, hidden])?;

        let mut normed = ScratchVec::zeroed(m * hidden);
        let mut q = ScratchVec::zeroed(m * hidden);
        let mut k = ScratchVec::zeroed(m * hidden);
        let mut v = ScratchVec::zeroed(m * hidden);
        let mut attn = ScratchVec::zeroed(m * hidden);
        let mut proj = ScratchVec::zeroed(m * hidden);
        let mut mlp_hidden = ScratchVec::zeroed(m * mlp);
        const QUERY_BLOCK: usize = 32;
        let packed_key_cols = padded_attention_keys(seq_len);
        let packed_key_panels = attention_key_panels(seq_len);
        let padded_head_dim = head_dim.next_multiple_of(16);
        let value_blocks = attention_value_blocks(seq_len);
        let key_panel_bytes = head_dim * 16;
        let key_bytes_per_head = packed_key_panels * key_panel_bytes;
        let v_block_bytes = 32 * padded_head_dim;
        let v_bytes_per_head = value_blocks * v_block_bytes;
        let v_scales_per_head = value_blocks * padded_head_dim;
        let head_instances = batch * heads;
        let int8_attention = self.int8_attention;
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut attn_head_out = Vec::new();
        let mut shared_k_u8 = Vec::new();
        let mut shared_k_scales = Vec::new();
        let mut shared_v_i8 = Vec::new();
        let mut shared_v_scales = Vec::new();
        let mut vision_jobs: Vec<VisionAttentionJob> = Vec::new();

        for (layer_index, layer) in self.layers.iter().enumerate() {
            layer_norm(
                &x,
                m,
                hidden,
                layer.layer_norm1_weight,
                layer.layer_norm1_bias,
                eps,
                &mut normed,
            );
            let mut projections = [
                LinearPart {
                    out_dim: hidden,
                    weight: layer.q_weight,
                    bias: Some(layer.q_bias),
                    out: &mut q,
                },
                LinearPart {
                    out_dim: hidden,
                    weight: layer.k_weight,
                    bias: Some(layer.k_bias),
                    out: &mut k,
                },
                LinearPart {
                    out_dim: hidden,
                    weight: layer.v_weight,
                    bias: Some(layer.v_bias),
                    out: &mut v,
                },
            ];
            linear_fused(&normed, m, hidden, &mut projections);
            attn_head_out.resize(heads * m * head_dim, 0.0);
            if int8_attention {
                shared_k_u8.resize(head_instances * key_bytes_per_head, 0);
                shared_k_scales.resize(head_instances * packed_key_panels, 0.0);
                shared_v_i8.resize(head_instances * v_bytes_per_head, 0);
                shared_v_scales.resize(head_instances * v_scales_per_head, 0.0);
                let pack_instance = |instance: usize,
                                     kd: &mut [u8],
                                     ks: &mut [f32],
                                     vd: &mut [i8],
                                     vs: &mut [f32]| {
                    let b = instance / heads;
                    let head = instance % heads;
                    let token_base = b * seq_len * hidden;
                    let k_batch = &k[token_base..token_base + seq_len * hidden];
                    let v_batch = &v[token_base..token_base + seq_len * hidden];
                    let valid = &patch_valid[b * seq_len..(b + 1) * seq_len];
                    pack_attention_keys_u8(
                        k_batch,
                        hidden,
                        head * head_dim,
                        head_dim,
                        seq_len,
                        Some(valid),
                        packed_key_panels,
                        kd,
                        ks,
                        false,
                    );
                    pack_attention_values_i8(
                        v_batch,
                        hidden,
                        head * head_dim,
                        head_dim,
                        seq_len,
                        Some(valid),
                        value_blocks,
                        vd,
                        vs,
                        false,
                    );
                };
                if crate::runtime::threads() > 1 && head_instances > 1 {
                    crate::runtime::install(|| {
                        shared_k_u8
                            .par_chunks_mut(key_bytes_per_head)
                            .zip(shared_k_scales.par_chunks_mut(packed_key_panels))
                            .zip(shared_v_i8.par_chunks_mut(v_bytes_per_head))
                            .zip(shared_v_scales.par_chunks_mut(v_scales_per_head))
                            .enumerate()
                            .for_each(|(instance, (((kd, ks), vd), vs))| {
                                pack_instance(instance, kd, ks, vd, vs);
                            });
                    });
                } else {
                    for instance in 0..head_instances {
                        pack_instance(
                            instance,
                            &mut shared_k_u8[instance * key_bytes_per_head
                                ..(instance + 1) * key_bytes_per_head],
                            &mut shared_k_scales
                                [instance * packed_key_panels..(instance + 1) * packed_key_panels],
                            &mut shared_v_i8
                                [instance * v_bytes_per_head..(instance + 1) * v_bytes_per_head],
                            &mut shared_v_scales
                                [instance * v_scales_per_head..(instance + 1) * v_scales_per_head],
                        );
                    }
                }

                vision_jobs.clear();
                for batch_index in 0..batch {
                    for head in 0..heads {
                        let mut qb = 0usize;
                        while qb < seq_len {
                            let qcount = (seq_len - qb).min(QUERY_BLOCK);
                            vision_jobs.push(VisionAttentionJob {
                                batch_index,
                                head,
                                qb,
                                qcount,
                            });
                            qb += qcount;
                        }
                    }
                }
                let out_ptr = attn_head_out.as_mut_ptr() as usize;
                let process_job = |job: &VisionAttentionJob| {
                    let instance = job.batch_index * heads + job.head;
                    let k_data = &shared_k_u8
                        [instance * key_bytes_per_head..(instance + 1) * key_bytes_per_head];
                    let k_scales = &shared_k_scales
                        [instance * packed_key_panels..(instance + 1) * packed_key_panels];
                    let v_data = &shared_v_i8
                        [instance * v_bytes_per_head..(instance + 1) * v_bytes_per_head];
                    let v_scales = &shared_v_scales
                        [instance * v_scales_per_head..(instance + 1) * v_scales_per_head];
                    let b = job.batch_index;
                    let head = job.head;
                    let token_base = b * seq_len;
                    let q_batch = &q[token_base * hidden..(token_base + seq_len) * hidden];
                    let k_batch = &k[token_base * hidden..(token_base + seq_len) * hidden];
                    let v_batch = &v[token_base * hidden..(token_base + seq_len) * hidden];
                    let valid = &patch_valid[b * seq_len..(b + 1) * seq_len];
                    let out_start = (head * m + b * seq_len + job.qb) * head_dim;
                    let out_slice = unsafe {
                        std::slice::from_raw_parts_mut(
                            (out_ptr as *mut f32).add(out_start),
                            job.qcount * head_dim,
                        )
                    };
                    with_attention_workspace(|workspace| {
                        let scratch_len = attention_scratch_len(QUERY_BLOCK, head_dim);
                        if workspace.scratch.len() < scratch_len {
                            workspace.scratch.resize(scratch_len, 0.0);
                        }
                        let scratch = &mut workspace.scratch[..scratch_len];
                        attention_online_packed(
                            &q_batch[job.qb * hidden..],
                            hidden,
                            head * head_dim,
                            k_batch,
                            hidden,
                            head * head_dim,
                            PrepackedKeys::Int8(Int8PackedKeys {
                                data: k_data,
                                scales: k_scales,
                                panels: packed_key_panels,
                            }),
                            Some(Int8PackedValues {
                                data: v_data,
                                scales: v_scales,
                                padded_head_dim,
                                blocks: value_blocks,
                            }),
                            v_batch,
                            hidden,
                            head * head_dim,
                            head_dim,
                            job.qcount,
                            seq_len,
                            attn_scale,
                            AttentionMask {
                                valid: Some(valid),
                                q_positions: None,
                                k_positions: None,
                                window: None,
                                int8_qk: true,
                            },
                            out_slice,
                            head_dim,
                            0,
                            scratch,
                            &mut workspace.int8,
                        );
                    });
                };
                if crate::runtime::threads() > 1 && vision_jobs.len() > 1 {
                    crate::runtime::install(|| {
                        vision_jobs.par_iter().for_each(process_job);
                    });
                } else {
                    for job in &vision_jobs {
                        process_job(job);
                    }
                }
            } else {
                let process_head = |head: usize, head_out: &mut [f32]| {
                    head_out.fill(0.0);
                    let head_offset = head * head_dim;
                    with_attention_workspace(|workspace| {
                        let keys_len = head_dim * packed_key_cols;
                        let values_len = seq_len * head_dim;
                        let u8_keys_len = packed_key_panels * head_dim * 16;
                        let u8_values_len = value_blocks * 32 * padded_head_dim;
                        let value_scales_len = value_blocks * padded_head_dim;
                        let scratch_len = attention_scratch_len(QUERY_BLOCK, head_dim);
                        if !int8_attention && workspace.packed_keys.len() < keys_len {
                            workspace.packed_keys.resize(keys_len, 0.0);
                        }
                        if int8_attention && workspace.packed_keys_u8.len() < u8_keys_len {
                            workspace.packed_keys_u8.resize(u8_keys_len, 128);
                        }
                        if int8_attention && workspace.packed_key_scales.len() < packed_key_panels {
                            workspace.packed_key_scales.resize(packed_key_panels, 0.0);
                        }
                        if int8_attention && workspace.packed_values_i8.len() < u8_values_len {
                            workspace.packed_values_i8.resize(u8_values_len, 0);
                        }
                        if int8_attention && workspace.packed_value_scales.len() < value_scales_len
                        {
                            workspace.packed_value_scales.resize(value_scales_len, 0.0);
                        }
                        if !int8_attention && workspace.packed_values.len() < values_len {
                            workspace.packed_values.resize(values_len, 0.0);
                        }
                        if workspace.scratch.len() < scratch_len {
                            workspace.scratch.resize(scratch_len, 0.0);
                        }
                        let packed_keys = if int8_attention {
                            &mut workspace.packed_keys[..0]
                        } else {
                            &mut workspace.packed_keys[..keys_len]
                        };
                        let packed_keys_u8 = if int8_attention {
                            &mut workspace.packed_keys_u8[..u8_keys_len]
                        } else {
                            &mut workspace.packed_keys_u8[..0]
                        };
                        let packed_key_scales = if int8_attention {
                            &mut workspace.packed_key_scales[..packed_key_panels]
                        } else {
                            &mut workspace.packed_key_scales[..0]
                        };
                        let packed_values = if int8_attention {
                            &mut workspace.packed_values[..0]
                        } else {
                            &mut workspace.packed_values[..values_len]
                        };
                        let packed_values_i8 = if int8_attention {
                            &mut workspace.packed_values_i8[..u8_values_len]
                        } else {
                            &mut workspace.packed_values_i8[..0]
                        };
                        let packed_value_scales = if int8_attention {
                            &mut workspace.packed_value_scales[..value_scales_len]
                        } else {
                            &mut workspace.packed_value_scales[..0]
                        };
                        let scratch = &mut workspace.scratch[..scratch_len];
                        let int8_scratch = &mut workspace.int8;
                        for b in 0..batch {
                            let base = b * seq_len;
                            let q_batch = &q[base * hidden..(base + seq_len) * hidden];
                            let k_batch = &k[base * hidden..(base + seq_len) * hidden];
                            let v_batch = &v[base * hidden..(base + seq_len) * hidden];
                            let valid = &patch_valid[base..base + seq_len];
                            if int8_attention {
                                pack_attention_keys_u8(
                                    k_batch,
                                    hidden,
                                    head_offset,
                                    head_dim,
                                    seq_len,
                                    Some(valid),
                                    packed_key_panels,
                                    packed_keys_u8,
                                    packed_key_scales,
                                    false,
                                );
                            } else {
                                pack_attention_keys(
                                    k_batch,
                                    hidden,
                                    head_offset,
                                    head_dim,
                                    seq_len,
                                    packed_key_cols,
                                    packed_keys,
                                );
                            }
                            if int8_attention {
                                pack_attention_values_i8(
                                    v_batch,
                                    hidden,
                                    head_offset,
                                    head_dim,
                                    seq_len,
                                    Some(valid),
                                    value_blocks,
                                    packed_values_i8,
                                    packed_value_scales,
                                    false,
                                );
                            } else {
                                pack_attention_values(
                                    v_batch,
                                    hidden,
                                    head_offset,
                                    head_dim,
                                    seq_len,
                                    packed_values,
                                );
                            }
                            let prepacked = if int8_attention {
                                PrepackedKeys::Int8(Int8PackedKeys {
                                    data: packed_keys_u8,
                                    scales: packed_key_scales,
                                    panels: packed_key_panels,
                                })
                            } else {
                                PrepackedKeys::Fp32 {
                                    data: packed_keys,
                                    stride: packed_key_cols,
                                }
                            };
                            let prepacked_values = if int8_attention {
                                Some(Int8PackedValues {
                                    data: packed_values_i8,
                                    scales: packed_value_scales,
                                    padded_head_dim,
                                    blocks: value_blocks,
                                })
                            } else {
                                None
                            };
                            let (v_arg, v_stride_arg, v_head_offset_arg) = if int8_attention {
                                (v_batch, hidden, head_offset)
                            } else {
                                (&packed_values[..], head_dim, 0)
                            };
                            let mut qb = 0usize;
                            while qb < seq_len {
                                let qcount = (seq_len - qb).min(QUERY_BLOCK);
                                attention_online_packed(
                                    &q_batch[qb * hidden..],
                                    hidden,
                                    head_offset,
                                    k_batch,
                                    hidden,
                                    head_offset,
                                    prepacked,
                                    prepacked_values,
                                    v_arg,
                                    v_stride_arg,
                                    v_head_offset_arg,
                                    head_dim,
                                    qcount,
                                    seq_len,
                                    attn_scale,
                                    AttentionMask {
                                        valid: Some(valid),
                                        q_positions: None,
                                        k_positions: None,
                                        window: None,
                                        int8_qk: int8_attention,
                                    },
                                    &mut head_out
                                        [(base + qb) * head_dim..(base + seq_len) * head_dim],
                                    head_dim,
                                    0,
                                    scratch,
                                    int8_scratch,
                                );
                                qb += qcount;
                            }
                        }
                    });
                };
                let head_chunk_len = m * head_dim;
                if crate::runtime::threads() > 1 && m >= 32 && heads >= 2 {
                    crate::runtime::install(|| {
                        attn_head_out
                            .par_chunks_mut(head_chunk_len)
                            .enumerate()
                            .for_each(|(head, head_out)| process_head(head, head_out));
                    });
                } else {
                    for (head, head_out) in
                        attn_head_out.chunks_exact_mut(head_chunk_len).enumerate()
                    {
                        process_head(head, head_out);
                    }
                }
            }
            scatter_heads_row_major(&attn_head_out, heads, m, head_dim, &mut attn);
            linear(
                &attn,
                m,
                hidden,
                hidden,
                layer.out_weight,
                Some(layer.out_bias),
                &mut proj,
            );
            add_in_place(&mut x[..m * hidden], &proj);

            layer_norm(
                &x,
                m,
                hidden,
                layer.layer_norm2_weight,
                layer.layer_norm2_bias,
                eps,
                &mut normed,
            );
            linear(
                &normed,
                m,
                hidden,
                mlp,
                layer.fc1_weight,
                Some(layer.fc1_bias),
                &mut mlp_hidden,
            );
            gelu_tanh_in_place(&mut mlp_hidden);
            linear(
                &mlp_hidden,
                m,
                mlp,
                hidden,
                layer.fc2_weight,
                Some(layer.fc2_bias),
                &mut proj,
            );
            add_in_place(&mut x[..m * hidden], &proj);
            trace(
                &format!("image_layer_{layer_index:02}"),
                &x,
                &[batch, seq_len, hidden],
            )?;
        }

        layer_norm(
            &x,
            m,
            hidden,
            self.post_norm_weight,
            self.post_norm_bias,
            eps,
            &mut normed,
        );
        trace("image_final_norm", &normed, &[batch, seq_len, hidden])?;

        // ONE-query attention pool with the learned probe.
        let mut pool_q = ScratchVec::zeroed(batch * hidden);
        let mut pool_latent_batch = ScratchVec::zeroed(batch * hidden);
        for b in 0..batch {
            pool_latent_batch[b * hidden..(b + 1) * hidden].copy_from_slice(self.pool_latent);
        }
        linear(
            &pool_latent_batch,
            batch,
            hidden,
            hidden,
            self.pool_q_weight,
            Some(self.pool_q_bias),
            &mut pool_q,
        );
        let mut pool_kv = ScratchVec::zeroed(m * hidden * 2);
        linear(
            &normed,
            m,
            hidden,
            hidden * 2,
            self.pool_kv_weight,
            Some(self.pool_kv_bias),
            &mut pool_kv,
        );
        let mut pooled = ScratchVec::zeroed(batch * hidden);
        let mut pool_head_out = vec![0.0f32; heads * batch * head_dim];
        let process_pool_head = |head: usize, head_out: &mut [f32]| {
            head_out.fill(0.0);
            let head_offset = head * head_dim;
            with_attention_workspace(|workspace| {
                let scratch_len = attention_scratch_len(1, head_dim);
                if workspace.scratch.len() < scratch_len {
                    workspace.scratch.resize(scratch_len, 0.0);
                }
                let scratch = &mut workspace.scratch[..scratch_len];
                for b in 0..batch {
                    let base = b * seq_len;
                    let pool_mask = AttentionMask {
                        valid: Some(&patch_valid[base..base + seq_len]),
                        q_positions: None,
                        k_positions: None,
                        window: None,
                        int8_qk: false,
                    };
                    let kv_batch = &pool_kv[base * hidden * 2..];
                    attention_online(
                        &pool_q[b * hidden..],
                        hidden,
                        head_offset,
                        kv_batch,
                        hidden * 2,
                        head_offset,
                        kv_batch,
                        hidden * 2,
                        hidden + head_offset,
                        head_dim,
                        1,
                        seq_len,
                        attn_scale,
                        pool_mask,
                        &mut head_out[b * head_dim..(b + 1) * head_dim],
                        head_dim,
                        0,
                        scratch,
                        &mut workspace.int8,
                    );
                }
            });
        };
        let pool_chunk_len = batch * head_dim;
        if crate::runtime::threads() > 1 && batch * seq_len >= 128 && heads >= 2 {
            crate::runtime::install(|| {
                pool_head_out
                    .par_chunks_mut(pool_chunk_len)
                    .enumerate()
                    .for_each(|(head, head_out)| process_pool_head(head, head_out));
            });
        } else {
            for (head, head_out) in pool_head_out.chunks_exact_mut(pool_chunk_len).enumerate() {
                process_pool_head(head, head_out);
            }
        }
        scatter_heads_row_major(&pool_head_out, heads, batch, head_dim, &mut pooled);
        let mut pool_proj = vec![0.0f32; batch * hidden];
        linear(
            &pooled,
            batch,
            hidden,
            hidden,
            self.pool_out_weight,
            Some(self.pool_out_bias),
            &mut pool_proj,
        );
        let mut pool_norm = ScratchVec::zeroed(batch * hidden);
        layer_norm(
            &pool_proj,
            batch,
            hidden,
            self.pool_norm_weight,
            self.pool_norm_bias,
            eps,
            &mut pool_norm,
        );
        let mut pool_mlp = ScratchVec::zeroed(batch * mlp);
        linear(
            &pool_norm,
            batch,
            hidden,
            mlp,
            self.pool_fc1_weight,
            Some(self.pool_fc1_bias),
            &mut pool_mlp,
        );
        gelu_tanh_in_place(&mut pool_mlp);
        let mut pool_residual = ScratchVec::zeroed(batch * hidden);
        linear(
            &pool_mlp,
            batch,
            mlp,
            hidden,
            self.pool_fc2_weight,
            Some(self.pool_fc2_bias),
            &mut pool_residual,
        );
        add_in_place(&mut pool_proj, &pool_residual);
        trace("image_pool_projection", &pool_proj, &[batch, hidden])?;
        Ok(pool_proj)
    }
}

/// Full SigLIP2 model: text tower and NaFlex image tower sharing one blob.
pub struct Siglip2Model<'a> {
    pub text: Siglip2TextModel<'a>,
    pub image: Siglip2VisionModel<'a>,
}

impl<'a> Siglip2Model<'a> {
    pub fn from_blob(blob: &'a Blob) -> Result<Self> {
        let text = Siglip2TextModel::from_blob(blob)?;
        let image = Siglip2VisionModel::from_blob(blob)?;
        Ok(Self { text, image })
    }
}
