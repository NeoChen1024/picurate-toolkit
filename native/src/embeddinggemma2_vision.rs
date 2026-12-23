//! EmbeddingGemma 2 (Gemma 4) vision tower: patch embedder, 16 bidirectional layers with axial 2D RoPE,
//! 3x3 patch pooling, and the scale-free RMSNorm + linear projection into the text hidden size.

use crate::arena::ScratchVec;
use crate::blob::Blob;
use crate::error::{Error, Result};
use crate::ops::{
    AttentionMask, Int8PackedKeys, Int8PackedValues, LinearPart, LinearWeight, PrepackedKeys,
    apply_rope_row, attention_key_panels, attention_online_packed, attention_scratch_len,
    attention_value_blocks, avx512_vnni_supported, gelu_mul_in_place, linear, linear_fused,
    pack_attention_keys, pack_attention_keys_u8, pack_attention_values, pack_attention_values_i8,
    padded_attention_keys, rms_norm, rms_norm_add_into, rms_norm_in_place, scatter_heads_row_major,
    with_attention_workspace,
};
use rayon::prelude::*;
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddingGemma2VisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub pooling_kernel_size: usize,
    pub position_embedding_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub hidden_activation: String,
    #[serde(default)]
    pub standardize: bool,
    #[serde(default = "default_output_length")]
    pub default_output_length: usize,
}

fn default_output_length() -> usize {
    280
}

struct VisionAttentionWeights<'a> {
    q_weight: LinearWeight<'a>,
    k_weight: LinearWeight<'a>,
    v_weight: LinearWeight<'a>,
    o_weight: LinearWeight<'a>,
    q_norm_weight: &'a [f32],
    k_norm_weight: &'a [f32],
}

#[derive(Clone, Copy)]
struct VisionAttentionJob {
    batch_index: usize,
    head: usize,
    qb: usize,
    qcount: usize,
}

struct VisionLayerWeights<'a> {
    input_layernorm_weight: &'a [f32],
    post_attention_layernorm_weight: &'a [f32],
    pre_feedforward_layernorm_weight: &'a [f32],
    post_feedforward_layernorm_weight: &'a [f32],
    attention: VisionAttentionWeights<'a>,
    gate_proj_weight: LinearWeight<'a>,
    up_proj_weight: LinearWeight<'a>,
    down_proj_weight: LinearWeight<'a>,
}

/// Vision tower borrowing its FP32 weights from a full EmbeddingGemma 2 blob.
pub struct EmbeddingGemma2VisionModel<'a> {
    config: EmbeddingGemma2VisionConfig,
    patch_input_proj: LinearWeight<'a>,
    position_table: &'a [f32],
    layers: Vec<VisionLayerWeights<'a>>,
    embed_projection: LinearWeight<'a>,
    embed_output_dim: usize,
    int8_attention: bool,
}

fn shape2(rows: usize, cols: usize) -> [usize; 2] {
    [rows, cols]
}

fn shape3(a: usize, b: usize, c: usize) -> [usize; 3] {
    [a, b, c]
}

fn isqrt_checked(value: usize) -> Option<usize> {
    let root = (value as f64).sqrt().round() as usize;
    (root * root == value).then_some(root)
}

fn apply_axial_rope(
    values: &mut [f32],
    total_tokens: usize,
    heads: usize,
    head_dim: usize,
    half_freqs: usize,
    rope_cos: &[f32],
    rope_sin: &[f32],
) {
    let _profile = crate::profile::scope(crate::profile::Phase::Rope);
    let head_block = head_dim / 2;
    let y_offset = total_tokens * half_freqs;
    let row_width = heads * head_dim;
    assert_eq!(values.len(), total_tokens * row_width, "axial RoPE shape");
    let apply_token = |token: usize, token_values: &mut [f32]| {
        let base_offset = token * half_freqs;
        let cos_x = &rope_cos[base_offset..base_offset + half_freqs];
        let sin_x = &rope_sin[base_offset..base_offset + half_freqs];
        let cos_y = &rope_cos[y_offset + base_offset..y_offset + base_offset + half_freqs];
        let sin_y = &rope_sin[y_offset + base_offset..y_offset + base_offset + half_freqs];
        for head in 0..heads {
            let row = &mut token_values[head * head_dim..(head + 1) * head_dim];
            apply_rope_row(&mut row[..head_block], cos_x, sin_x);
            apply_rope_row(&mut row[head_block..head_dim], cos_y, sin_y);
        }
    };
    if crate::runtime::threads() > 1 && total_tokens >= 16 && values.len() >= 16_384 {
        crate::runtime::install(|| {
            values
                .par_chunks_mut(row_width)
                .enumerate()
                .for_each(|(token, token_values)| apply_token(token, token_values));
        });
    } else {
        for (token, token_values) in values.chunks_exact_mut(row_width).enumerate() {
            apply_token(token, token_values);
        }
    }
}

impl<'a> EmbeddingGemma2VisionModel<'a> {
    pub fn from_blob(blob: &'a Blob, text_hidden_size: usize) -> Result<Self> {
        let metadata = blob.metadata();
        if metadata.model != "embeddinggemma2" {
            return Err(Error::new(format!(
                "blob model {:?} is not a full embeddinggemma2 model",
                metadata.model
            )));
        }
        let vision_value = metadata
            .config
            .get("vision")
            .ok_or_else(|| Error::new("EmbeddingGemma2 full config is missing `vision`"))?;
        let config: EmbeddingGemma2VisionConfig = serde_json::from_value(vision_value.clone())?;
        if config.hidden_activation != "gelu_pytorch_tanh" {
            return Err(Error::new(format!(
                "unsupported EmbeddingGemma2 vision activation {:?}",
                config.hidden_activation
            )));
        }
        if config.standardize {
            return Err(Error::new(
                "EmbeddingGemma2 vision standardize=true is not supported",
            ));
        }
        if config.num_hidden_layers == 0 || config.hidden_size == 0 {
            return Err(Error::new("invalid EmbeddingGemma2 vision layer geometry"));
        }
        if config.num_attention_heads == 0
            || config.num_attention_heads * config.head_dim != config.hidden_size
            || config.num_key_value_heads != config.num_attention_heads
            || config.head_dim % 4 != 0
        {
            return Err(Error::new(
                "EmbeddingGemma2 vision expects MHA with hidden = heads * head_dim and head_dim divisible by 4",
            ));
        }
        if config.pooling_kernel_size == 0 || config.patch_size == 0 {
            return Err(Error::new(
                "invalid EmbeddingGemma2 vision patch/pooling size",
            ));
        }

        let hidden = config.hidden_size;
        let intermediate = config.intermediate_size;
        let patch_dim = config.patch_size * config.patch_size * 3;
        let patch_input_proj = blob.linear_exact(
            "vision_tower.patch_embedder.input_proj.weight",
            &shape2(hidden, patch_dim),
        )?;
        let position_table = blob.tensor_exact(
            "vision_tower.patch_embedder.position_embedding_table",
            &shape3(2, config.position_embedding_size, hidden),
        )?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let q_dim = config.num_attention_heads * config.head_dim;
        let kv_dim = config.num_key_value_heads * config.head_dim;
        for index in 0..config.num_hidden_layers {
            let prefix = format!("vision_tower.encoder.layers.{index}");
            let name = |suffix: &str| format!("{prefix}.{suffix}");
            layers.push(VisionLayerWeights {
                input_layernorm_weight: blob
                    .tensor_exact(&name("input_layernorm.weight"), &[hidden])?,
                post_attention_layernorm_weight: blob
                    .tensor_exact(&name("post_attention_layernorm.weight"), &[hidden])?,
                pre_feedforward_layernorm_weight: blob
                    .tensor_exact(&name("pre_feedforward_layernorm.weight"), &[hidden])?,
                post_feedforward_layernorm_weight: blob
                    .tensor_exact(&name("post_feedforward_layernorm.weight"), &[hidden])?,
                attention: VisionAttentionWeights {
                    q_weight: blob.linear_exact(
                        &name("self_attn.q_proj.linear.weight"),
                        &shape2(q_dim, hidden),
                    )?,
                    k_weight: blob.linear_exact(
                        &name("self_attn.k_proj.linear.weight"),
                        &shape2(kv_dim, hidden),
                    )?,
                    v_weight: blob.linear_exact(
                        &name("self_attn.v_proj.linear.weight"),
                        &shape2(kv_dim, hidden),
                    )?,
                    o_weight: blob.linear_exact(
                        &name("self_attn.o_proj.linear.weight"),
                        &shape2(hidden, q_dim),
                    )?,
                    q_norm_weight: blob
                        .tensor_exact(&name("self_attn.q_norm.weight"), &[config.head_dim])?,
                    k_norm_weight: blob
                        .tensor_exact(&name("self_attn.k_norm.weight"), &[config.head_dim])?,
                },
                gate_proj_weight: blob.linear_exact(
                    &name("mlp.gate_proj.linear.weight"),
                    &shape2(intermediate, hidden),
                )?,
                up_proj_weight: blob.linear_exact(
                    &name("mlp.up_proj.linear.weight"),
                    &shape2(intermediate, hidden),
                )?,
                down_proj_weight: blob.linear_exact(
                    &name("mlp.down_proj.linear.weight"),
                    &shape2(hidden, intermediate),
                )?,
            });
        }

        let embed_projection = blob.linear_exact(
            "embed_vision.embedding_projection.weight",
            &shape2(text_hidden_size, hidden),
        )?;

        Ok(Self {
            config,
            patch_input_proj,
            position_table,
            layers,
            embed_projection,
            embed_output_dim: text_hidden_size,
            int8_attention: blob.is_w8a8_quantized() && avx512_vnni_supported(),
        })
    }

    pub fn config(&self) -> &EmbeddingGemma2VisionConfig {
        &self.config
    }

    /// Encode a batch of padded patch grids and return the projected soft tokens flattened across images.
    ///
    /// Traces: `vision_patch_embedding`, `vision_layer_XX`, `vision_pooled_tokens`, `vision_soft_tokens`.
    pub fn encode_with_trace<F>(
        &self,
        pixel_values: &[f32],
        position_ids: &[i64],
        batch: usize,
        max_patches: usize,
        mut trace: F,
    ) -> Result<Vec<f32>>
    where
        F: FnMut(&str, &[f32], &[usize]) -> Result<()>,
    {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let heads = cfg.num_attention_heads;
        let head_dim = cfg.head_dim;
        let patch_size = cfg.patch_size;
        let patch_dim = patch_size * patch_size * 3;
        let intermediate = cfg.intermediate_size;
        let eps = cfg.rms_norm_eps;
        let pool_k = cfg.pooling_kernel_size;
        let pool_area = pool_k * pool_k;
        if batch == 0 || max_patches == 0 {
            return Err(Error::new("vision batch and patch budget must be positive"));
        }
        if max_patches % pool_area != 0 {
            return Err(Error::new(format!(
                "max_patches {max_patches} is not divisible by pooling area {pool_area}"
            )));
        }
        if pixel_values.len() != batch * max_patches * patch_dim {
            return Err(Error::new(format!(
                "pixel_values length {} mismatches batch {batch} x patches {max_patches} x patch_dim {patch_dim}",
                pixel_values.len()
            )));
        }
        if position_ids.len() != batch * max_patches * 2 {
            return Err(Error::new(
                "image_position_ids length mismatches patch batch",
            ));
        }
        let output_length = max_patches / pool_area;
        let pool_kernel = isqrt_checked(max_patches / output_length)
            .ok_or_else(|| Error::new("vision pooling geometry is not square"))?;
        if pool_kernel != pool_k {
            return Err(Error::new(format!(
                "vision pool kernel {pool_kernel} does not match config {pool_k}"
            )));
        }
        let total_tokens = batch * max_patches;

        let mut valid = vec![false; total_tokens];
        for token in 0..total_tokens {
            let x = position_ids[token * 2];
            let y = position_ids[token * 2 + 1];
            let padding = x == -1 && y == -1;
            if !padding {
                if x < 0
                    || y < 0
                    || x as usize >= cfg.position_embedding_size
                    || y as usize >= cfg.position_embedding_size
                {
                    return Err(Error::new(format!(
                        "invalid image position ({x}, {y}) for table size {}",
                        cfg.position_embedding_size
                    )));
                }
                valid[token] = true;
            }
        }

        let valid_bytes: Vec<u8> = valid
            .iter()
            .map(|&value| if value { 1 } else { 0 })
            .collect();

        // Patch embedding: pixels in [0,1] are transformed by 2*(x - 0.5), then projected. Padding pixels are zero
        // and therefore become the constant -1 vector; only their position embedding is zeroed.
        let mut scaled_pixels = ScratchVec::zeroed(total_tokens * patch_dim);
        for (dst, &src) in scaled_pixels.iter_mut().zip(pixel_values.iter()) {
            *dst = 2.0 * (src - 0.5);
        }
        let mut x = ScratchVec::zeroed(total_tokens * hidden);
        linear(
            &scaled_pixels,
            total_tokens,
            patch_dim,
            hidden,
            self.patch_input_proj,
            None,
            &mut x,
        );
        drop(scaled_pixels);
        for token in 0..total_tokens {
            if !valid[token] {
                continue;
            }
            let pos_x = position_ids[token * 2] as usize;
            let pos_y = position_ids[token * 2 + 1] as usize;
            let table_x = &self.position_table[pos_x * hidden..(pos_x + 1) * hidden];
            let table_y = &self.position_table[(cfg.position_embedding_size + pos_y) * hidden
                ..(cfg.position_embedding_size + pos_y + 1) * hidden];
            let dst = &mut x[token * hidden..(token + 1) * hidden];
            for d in 0..hidden {
                dst[d] += table_x[d] + table_y[d];
            }
        }
        trace("vision_patch_embedding", &x, &[batch, max_patches, hidden])?;

        // Axial RoPE precomputation. Each token carries (x, y) patch coordinates; the 64-dim head is split into
        // two 32-dim blocks, each rotatable with half-head 16 frequencies.
        let spatial_dim = head_dim / 2;
        let half_freqs = spatial_dim / 2;
        let mut inv_freq = Vec::with_capacity(half_freqs);
        for i in 0..half_freqs {
            let exponent = (2 * i) as f32 / spatial_dim as f32;
            inv_freq.push(1.0 / cfg.rope_theta.powf(exponent));
        }
        let mut rope_cos = ScratchVec::zeroed(2 * total_tokens * half_freqs);
        let mut rope_sin = ScratchVec::zeroed(2 * total_tokens * half_freqs);
        for token in 0..total_tokens {
            let pos_x = position_ids[token * 2] as f32;
            let pos_y = position_ids[token * 2 + 1] as f32;
            let cos_offset = token * half_freqs;
            for f in 0..half_freqs {
                let angle_x = pos_x * inv_freq[f];
                let angle_y = pos_y * inv_freq[f];
                rope_cos[cos_offset + f] = angle_x.cos();
                rope_cos[total_tokens * half_freqs + cos_offset + f] = angle_y.cos();
                rope_sin[cos_offset + f] = angle_x.sin();
                rope_sin[total_tokens * half_freqs + cos_offset + f] = angle_y.sin();
            }
        }

        let q_dim = heads * head_dim;
        let mut normed = ScratchVec::zeroed(total_tokens * hidden);
        let mut q = ScratchVec::zeroed(total_tokens * q_dim);
        let mut k = ScratchVec::zeroed(total_tokens * q_dim);
        let mut v = ScratchVec::zeroed(total_tokens * q_dim);
        let mut attn = ScratchVec::zeroed(total_tokens * hidden);
        let mut proj = ScratchVec::zeroed(total_tokens * hidden);
        let mut mlp_gate = ScratchVec::zeroed(total_tokens * intermediate);
        let mut mlp_up = ScratchVec::zeroed(total_tokens * intermediate);
        const QUERY_BLOCK: usize = 32;
        let packed_key_cols = padded_attention_keys(max_patches);
        let packed_key_panels = attention_key_panels(max_patches);
        let padded_head_dim = head_dim.next_multiple_of(16);
        let value_blocks = attention_value_blocks(max_patches);
        let key_panel_bytes = head_dim * 16;
        let key_bytes_per_head = packed_key_panels * key_panel_bytes;
        let v_block_bytes = 32 * padded_head_dim;
        let v_bytes_per_head = value_blocks * v_block_bytes;
        let v_scales_per_head = value_blocks * padded_head_dim;
        let head_instances = batch * heads;
        let int8_attention = self.int8_attention;
        let mut attn_head_out = Vec::new();
        let mut shared_k_u8 = Vec::new();
        let mut shared_k_scales = Vec::new();
        let mut shared_v_i8 = Vec::new();
        let mut shared_v_scales = Vec::new();
        let mut vision_jobs: Vec<VisionAttentionJob> = Vec::new();

        for (layer_index, layer) in self.layers.iter().enumerate() {
            let attention = &layer.attention;
            rms_norm(
                &x,
                total_tokens,
                hidden,
                Some(layer.input_layernorm_weight),
                eps,
                &mut normed,
            );
            let mut projections = [
                LinearPart {
                    out_dim: q_dim,
                    weight: attention.q_weight,
                    bias: None,
                    out: &mut q,
                },
                LinearPart {
                    out_dim: q_dim,
                    weight: attention.k_weight,
                    bias: None,
                    out: &mut k,
                },
                LinearPart {
                    out_dim: q_dim,
                    weight: attention.v_weight,
                    bias: None,
                    out: &mut v,
                },
            ];
            linear_fused(&normed, total_tokens, hidden, &mut projections);
            rms_norm_in_place(
                &mut q,
                total_tokens * heads,
                head_dim,
                Some(attention.q_norm_weight),
                eps,
            );
            rms_norm_in_place(
                &mut k,
                total_tokens * heads,
                head_dim,
                Some(attention.k_norm_weight),
                eps,
            );
            rms_norm_in_place(&mut v, total_tokens * heads, head_dim, None, eps);

            // Apply axial RoPE to queries and keys.
            apply_axial_rope(
                &mut q,
                total_tokens,
                heads,
                head_dim,
                half_freqs,
                &rope_cos,
                &rope_sin,
            );
            apply_axial_rope(
                &mut k,
                total_tokens,
                heads,
                head_dim,
                half_freqs,
                &rope_cos,
                &rope_sin,
            );

            // Bidirectional attention, keys masked by the per-image valid-patch mask. Scaling is 1.0 as in the
            // official Gemma 4 vision attention.
            attn_head_out.resize(heads * total_tokens * head_dim, 0.0);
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
                    let token_base = b * max_patches * hidden;
                    let k_batch = &k[token_base..token_base + max_patches * hidden];
                    let v_batch = &v[token_base..token_base + max_patches * hidden];
                    let valid = &valid_bytes[b * max_patches..(b + 1) * max_patches];
                    pack_attention_keys_u8(
                        k_batch,
                        hidden,
                        head * head_dim,
                        head_dim,
                        max_patches,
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
                        max_patches,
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
                        while qb < max_patches {
                            let qcount = (max_patches - qb).min(QUERY_BLOCK);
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
                    let token_base = b * max_patches;
                    let q_batch = &q[token_base * hidden..(token_base + max_patches) * hidden];
                    let k_batch = &k[token_base * hidden..(token_base + max_patches) * hidden];
                    let v_batch = &v[token_base * hidden..(token_base + max_patches) * hidden];
                    let valid = &valid_bytes[b * max_patches..(b + 1) * max_patches];
                    let out_start = (head * total_tokens + b * max_patches + job.qb) * head_dim;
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
                            max_patches,
                            1.0,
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
                        let values_len = max_patches * head_dim;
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
                            let valid_base = b * max_patches;
                            let k_batch =
                                &k[valid_base * hidden..(valid_base + max_patches) * hidden];
                            let v_batch =
                                &v[valid_base * hidden..(valid_base + max_patches) * hidden];
                            let q_batch =
                                &q[valid_base * hidden..(valid_base + max_patches) * hidden];
                            let valid = &valid_bytes[valid_base..valid_base + max_patches];
                            if int8_attention {
                                pack_attention_keys_u8(
                                    k_batch,
                                    hidden,
                                    head_offset,
                                    head_dim,
                                    max_patches,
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
                                    max_patches,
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
                                    max_patches,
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
                                    max_patches,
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
                            while qb < max_patches {
                                let qcount = (max_patches - qb).min(QUERY_BLOCK);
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
                                    max_patches,
                                    1.0,
                                    AttentionMask {
                                        valid: Some(valid),
                                        q_positions: None,
                                        k_positions: None,
                                        window: None,
                                        int8_qk: int8_attention,
                                    },
                                    &mut head_out[(valid_base + qb) * head_dim
                                        ..(valid_base + max_patches) * head_dim],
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
                let head_chunk_len = total_tokens * head_dim;
                if crate::runtime::threads() > 1 && total_tokens >= 32 && heads >= 2 {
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
            scatter_heads_row_major(&attn_head_out, heads, total_tokens, head_dim, &mut attn);
            linear(
                &attn,
                total_tokens,
                hidden,
                hidden,
                attention.o_weight,
                None,
                &mut proj,
            );
            rms_norm_add_into(
                &proj,
                total_tokens,
                hidden,
                Some(layer.post_attention_layernorm_weight),
                eps,
                &mut x,
            );

            rms_norm(
                &x,
                total_tokens,
                hidden,
                Some(layer.pre_feedforward_layernorm_weight),
                eps,
                &mut normed,
            );
            let mut mlp_projections = [
                LinearPart {
                    out_dim: intermediate,
                    weight: layer.gate_proj_weight,
                    bias: None,
                    out: &mut mlp_gate,
                },
                LinearPart {
                    out_dim: intermediate,
                    weight: layer.up_proj_weight,
                    bias: None,
                    out: &mut mlp_up,
                },
            ];
            linear_fused(&normed, total_tokens, hidden, &mut mlp_projections);
            gelu_mul_in_place(&mut mlp_gate, &mlp_up);
            linear(
                &mlp_gate,
                total_tokens,
                intermediate,
                hidden,
                layer.down_proj_weight,
                None,
                &mut proj,
            );
            rms_norm_add_into(
                &proj,
                total_tokens,
                hidden,
                Some(layer.post_feedforward_layernorm_weight),
                eps,
                &mut x,
            );
            trace(
                &format!("vision_layer_{layer_index:02}"),
                &x,
                &[batch, max_patches, hidden],
            )?;
        }

        // 3x3 pooling. Padding states are zeroed before pooling; each valid pooled block is then scaled by
        // sqrt(hidden_size) in FP32 and stripped of the output_length padding slots.
        let pool_scale = (hidden as f32).sqrt();
        let inv_pool_area = 1.0f32 / pool_area as f32;
        let mut pooled_blocks: Vec<Vec<f32>> = Vec::with_capacity(batch);
        let mut block_valid: Vec<Vec<bool>> = Vec::with_capacity(batch);
        for b in 0..batch {
            let mut block_max_x = 0usize;
            for i in 0..max_patches {
                let pos_x = position_ids[(b * max_patches + i) * 2].max(0) as usize;
                block_max_x = block_max_x.max(pos_x + 1);
            }
            let blocks_per_row = block_max_x / pool_kernel;
            if blocks_per_row == 0 {
                return Err(Error::new("vision pooling has zero blocks per row"));
            }
            let mut pooled = vec![0.0f32; output_length * hidden];
            let mut touched = vec![false; output_length];
            for i in 0..max_patches {
                let token = b * max_patches + i;
                let clamped_x = position_ids[token * 2].max(0) as usize;
                let clamped_y = position_ids[token * 2 + 1].max(0) as usize;
                let kernel_idx =
                    (clamped_x / pool_kernel) + blocks_per_row * (clamped_y / pool_kernel);
                if kernel_idx >= output_length || !valid[token] {
                    continue;
                }
                touched[kernel_idx] = true;
                let source = &x[token * hidden..(token + 1) * hidden];
                let dst = &mut pooled[kernel_idx * hidden..(kernel_idx + 1) * hidden];
                for d in 0..hidden {
                    dst[d] += source[d] * inv_pool_area;
                }
            }
            for value in &mut pooled {
                *value *= pool_scale;
            }
            pooled_blocks.push(pooled);
            block_valid.push(touched);
        }
        let total_valid_blocks: usize = block_valid
            .iter()
            .map(|valid_blocks| valid_blocks.iter().filter(|&&valid| valid).count())
            .sum();
        if total_valid_blocks == 0 {
            return Err(Error::new("vision tower produced zero soft tokens"));
        }
        let mut pooled_valid = Vec::with_capacity(total_valid_blocks * hidden);
        for b in 0..batch {
            for block in 0..output_length {
                if block_valid[b][block] {
                    pooled_valid
                        .extend_from_slice(&pooled_blocks[b][block * hidden..(block + 1) * hidden]);
                }
            }
        }
        trace(
            "vision_pooled_tokens",
            &pooled_valid,
            &[total_valid_blocks, hidden],
        )?;

        // Multimodal embedder: scale-free RMSNorm followed by the 768 -> 512 linear projection.
        let mut normed_soft = ScratchVec::zeroed(total_valid_blocks * hidden);
        rms_norm(
            &pooled_valid,
            total_valid_blocks,
            hidden,
            None,
            eps,
            &mut normed_soft,
        );
        let mut soft_tokens = vec![0.0f32; total_valid_blocks * self.embed_output_dim];
        linear(
            &normed_soft,
            total_valid_blocks,
            hidden,
            self.embed_output_dim,
            self.embed_projection,
            None,
            &mut soft_tokens,
        );
        trace(
            "vision_soft_tokens",
            &soft_tokens,
            &[total_valid_blocks, self.embed_output_dim],
        )?;
        Ok(soft_tokens)
    }
}
