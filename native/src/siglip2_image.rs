//! SigLIP2 NaFlex image tower, reusing the shared SigLIP2 encoder block and attention pooling.

use crate::arena::ScratchVec;
use crate::error::{Error, Result};
use crate::image::{SIGLIP_PATCH, resize_f32_bilinear_aa_hwc};
use crate::model_dir::{LinearSpan, ModelDir, TensorSpan};
use crate::ops::{
    AttentionMask, add_in_place, attention_online, attention_online_stripe, attention_scratch_len,
    deterministic_kv_splits, gelu_tanh_in_place, layer_norm, linear, reduce_split_kv_stripes,
    scatter_heads_row_major, with_attention_workspace,
};
use crate::siglip2::{
    Siglip2EncoderLayer, Siglip2TextModel, load_siglip2_encoder_layers, run_siglip2_encoder_layers,
};
use crate::simd::validate_model_isa;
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

/// Pre-validated SigLIP2 NaFlex vision tower sharing its backing [`ModelDir`].
#[derive(Clone)]
pub struct Siglip2VisionModel {
    dir: ModelDir,
    config: Siglip2VisionConfig,
    patch_weight: LinearSpan,
    patch_bias: TensorSpan,
    position_embedding: TensorSpan,
    layers: Vec<Siglip2EncoderLayer>,
    post_norm_weight: TensorSpan,
    post_norm_bias: TensorSpan,
    pool_latent: TensorSpan,
    pool_q_weight: LinearSpan,
    pool_in_proj_bias: TensorSpan,
    pool_kv_weight: LinearSpan,
    pool_out_weight: LinearSpan,
    pool_out_bias: TensorSpan,
    pool_norm_weight: TensorSpan,
    pool_norm_bias: TensorSpan,
    pool_fc1_weight: LinearSpan,
    pool_fc1_bias: TensorSpan,
    pool_fc2_weight: LinearSpan,
    pool_fc2_bias: TensorSpan,
    int8_attention: bool,
}

impl Siglip2VisionModel {
    pub fn from_dir(dir: &ModelDir) -> Result<Self> {
        validate_model_isa(dir.is_w8a8_quantized())?;
        let metadata = dir.metadata();
        if metadata.model != "siglip2" {
            return Err(Error::new(format!(
                "model {:?} is not a full siglip2 model",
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
            || config.hidden_size % config.num_attention_heads != 0
        {
            return Err(Error::new("invalid SigLIP2 vision geometry"));
        }
        if config.patch_size != SIGLIP_PATCH {
            return Err(Error::new(format!(
                "unsupported SigLIP2 vision patch size {}",
                config.patch_size
            )));
        }

        let hidden = config.hidden_size;
        let mlp = config.intermediate_size;
        let patch_dim = config.patch_size * config.patch_size * 3;
        let patch_weight = dir.linear_span(
            "vision_model.embeddings.patch_embedding.weight",
            hidden,
            patch_dim,
        )?;
        let patch_bias = dir.f32_span("vision_model.embeddings.patch_embedding.bias", &[hidden])?;
        let pos_grid = config.position_embedding_grid;
        let position_embedding = dir.f32_span(
            "vision_model.embeddings.position_embedding.weight",
            &[pos_grid * pos_grid, hidden],
        )?;
        let layers = load_siglip2_encoder_layers(
            dir,
            "vision_model",
            config.num_hidden_layers,
            hidden,
            mlp,
        )?;
        let post_norm_weight = dir.f32_span("vision_model.post_layernorm.weight", &[hidden])?;
        let post_norm_bias = dir.f32_span("vision_model.post_layernorm.bias", &[hidden])?;

        let pool_in_proj_weight = dir.linear_span(
            "vision_model.head.attention.in_proj_weight",
            3 * hidden,
            hidden,
        )?;
        let pool_q_weight = ModelDir::slice_fp32_linear_span(pool_in_proj_weight, 0, hidden)?;
        let pool_kv_weight =
            ModelDir::slice_fp32_linear_span(pool_in_proj_weight, hidden, 2 * hidden)?;
        let pool_in_proj_bias =
            dir.f32_span("vision_model.head.attention.in_proj_bias", &[3 * hidden])?;

        let pool_latent = dir.f32_span("vision_model.head.probe", &[1, 1, hidden])?;
        let pool_out_weight = dir.linear_span(
            "vision_model.head.attention.out_proj.weight",
            hidden,
            hidden,
        )?;
        let pool_out_bias = dir.f32_span("vision_model.head.attention.out_proj.bias", &[hidden])?;
        let pool_norm_weight = dir.f32_span("vision_model.head.layernorm.weight", &[hidden])?;
        let pool_norm_bias = dir.f32_span("vision_model.head.layernorm.bias", &[hidden])?;
        let pool_fc1_weight = dir.linear_span("vision_model.head.mlp.fc1.weight", mlp, hidden)?;
        let pool_fc1_bias = dir.f32_span("vision_model.head.mlp.fc1.bias", &[mlp])?;
        let pool_fc2_weight = dir.linear_span("vision_model.head.mlp.fc2.weight", hidden, mlp)?;
        let pool_fc2_bias = dir.f32_span("vision_model.head.mlp.fc2.bias", &[hidden])?;

        Ok(Self {
            dir: dir.clone(),
            config,
            patch_weight,
            patch_bias,
            position_embedding,
            layers,
            post_norm_weight,
            post_norm_bias,
            pool_latent,
            pool_q_weight,
            pool_in_proj_bias,
            pool_kv_weight,
            pool_out_weight,
            pool_out_bias,
            pool_norm_weight,
            pool_norm_bias,
            pool_fc1_weight,
            pool_fc1_bias,
            pool_fc2_weight,
            pool_fc2_bias,
            int8_attention: dir.is_w8a8_quantized(),
        })
    }

    pub fn config(&self) -> &Siglip2VisionConfig {
        &self.config
    }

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
        validate_model_isa(self.int8_attention)?;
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
        if patch_valid.iter().any(|&v| v > 1) {
            return Err(Error::new("SigLIP2 patch_valid must contain 0/1 values"));
        }
        let m = batch * seq_len;

        let mut x = ScratchVec::zeroed(m * hidden);
        linear(
            patches,
            m,
            patch_dim,
            hidden,
            self.dir.linear_weight(self.patch_weight),
            Some(self.dir.f32_slice(self.patch_bias)),
            &mut x,
        );

        let pos_grid = cfg.position_embedding_grid;
        let pos_emb = self.dir.f32_slice(self.position_embedding);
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
                    return Err(Error::new("valid SigLIP2 patch has negative coordinate"));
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
                resized_cache.insert(
                    (rows, cols),
                    resize_f32_bilinear_aa_hwc(pos_emb, pos_grid, pos_grid, hidden, rows, cols)?,
                );
            }
        }
        for (b, &(rows, cols)) in grids.iter().enumerate() {
            let table = &resized_cache[&(rows, cols)];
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
                add_in_place(
                    &mut x[token * hidden..(token + 1) * hidden],
                    &table[(row * cols + col) * hidden..(row * cols + col + 1) * hidden],
                );
            }
        }
        trace("image_patch_embedding", &x, &[batch, seq_len, hidden])?;

        run_siglip2_encoder_layers(
            &self.dir,
            &self.layers,
            &mut x,
            batch,
            seq_len,
            hidden,
            mlp,
            heads,
            eps,
            Some(patch_valid),
            self.int8_attention,
            "image_layer",
            &mut trace,
        )?;

        let mut normed = ScratchVec::zeroed(m * hidden);
        layer_norm(
            &x,
            m,
            hidden,
            self.dir.f32_slice(self.post_norm_weight),
            self.dir.f32_slice(self.post_norm_bias),
            eps,
            &mut normed,
        );
        trace("image_final_norm", &normed, &[batch, seq_len, hidden])?;

        let in_proj_bias = self.dir.f32_slice(self.pool_in_proj_bias);
        let q_bias = &in_proj_bias[..hidden];
        let kv_bias = &in_proj_bias[hidden..];
        let probe = self.dir.f32_slice(self.pool_latent);

        let mut pool_q = ScratchVec::zeroed(batch * hidden);
        let mut pool_latent_batch = ScratchVec::zeroed(batch * hidden);
        for b in 0..batch {
            pool_latent_batch[b * hidden..(b + 1) * hidden].copy_from_slice(probe);
        }
        linear(
            &pool_latent_batch,
            batch,
            hidden,
            hidden,
            self.dir.linear_weight(self.pool_q_weight),
            Some(q_bias),
            &mut pool_q,
        );
        let mut pool_kv = ScratchVec::zeroed(m * hidden * 2);
        linear(
            &normed,
            m,
            hidden,
            hidden * 2,
            self.dir.linear_weight(self.pool_kv_weight),
            Some(kv_bias),
            &mut pool_kv,
        );

        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut pool_head_out = vec![0.0f32; heads * batch * head_dim];
        let threads = crate::runtime::threads();
        let base_pool_tasks = heads * batch;
        let k_blocks = seq_len.div_ceil(32);
        let splits = deterministic_kv_splits(heads, k_blocks);
        if splits > 1 && base_pool_tasks > 0 {
            let n_stripes = base_pool_tasks * splits;
            let mut stripe_out = vec![0.0f32; n_stripes * head_dim];
            let mut stripe_max = vec![[f32::NEG_INFINITY; 32]; n_stripes];
            let mut stripe_sum = vec![[0.0f32; 32]; n_stripes];
            let run_stripe = |(idx, ((dst, smax), ssum)): (
                usize,
                ((&mut [f32], &mut [f32; 32]), &mut [f32; 32]),
            )| {
                let task = idx / splits;
                let s = idx % splits;
                let head = task / batch;
                let b = task % batch;
                let b0 = s * k_blocks / splits;
                let b1 = (s + 1) * k_blocks / splits;
                let head_offset = head * head_dim;
                let base = b * seq_len;
                with_attention_workspace(|ws| {
                    let need = attention_scratch_len(1, head_dim);
                    if ws.scratch.len() < need {
                        ws.scratch.resize(need, 0.0);
                    }
                    let mask = AttentionMask {
                        valid: Some(&patch_valid[base..base + seq_len]),
                        q_positions: None,
                        k_positions: None,
                        window: None,
                        int8_qk: false,
                    };
                    let kv_batch = &pool_kv[base * hidden * 2..];
                    let (rm, rs) = attention_online_stripe(
                        &pool_q[b * hidden..],
                        hidden,
                        head_offset,
                        kv_batch,
                        hidden * 2,
                        head_offset,
                        None,
                        None,
                        kv_batch,
                        hidden * 2,
                        hidden + head_offset,
                        head_dim,
                        1,
                        seq_len,
                        b0 * 32,
                        (b1 * 32).min(seq_len),
                        attn_scale,
                        mask,
                        dst,
                        head_dim,
                        0,
                        &mut ws.scratch[..need],
                        &mut ws.int8,
                    );
                    *smax = rm;
                    *ssum = rs;
                });
            };
            if threads > 1 && n_stripes > 1 {
                crate::runtime::install(|| {
                    stripe_out
                        .par_chunks_mut(head_dim)
                        .zip(stripe_max.par_iter_mut())
                        .zip(stripe_sum.par_iter_mut())
                        .enumerate()
                        .with_max_len(1)
                        .for_each(run_stripe);
                });
            } else {
                for item in stripe_out
                    .chunks_exact_mut(head_dim)
                    .zip(stripe_max.iter_mut())
                    .zip(stripe_sum.iter_mut())
                    .enumerate()
                {
                    run_stripe(item);
                }
            }
            for task in 0..base_pool_tasks {
                let s0 = task * splits;
                let s1 = s0 + splits;
                reduce_split_kv_stripes(
                    &stripe_out[s0 * head_dim..s1 * head_dim],
                    head_dim,
                    &stripe_max[s0..s1],
                    &stripe_sum[s0..s1],
                    1,
                    head_dim,
                    &mut pool_head_out[task * head_dim..(task + 1) * head_dim],
                    head_dim,
                );
            }
        } else if threads > 1 && m >= 128 && base_pool_tasks >= 2 {
            crate::runtime::install(|| {
                pool_head_out
                    .par_chunks_mut(head_dim)
                    .enumerate()
                    .with_max_len(1)
                    .for_each(|(task, dst)| {
                        let head = task / batch;
                        let b = task % batch;
                        let head_offset = head * head_dim;
                        let base = b * seq_len;
                        with_attention_workspace(|ws| {
                            let need = attention_scratch_len(1, head_dim);
                            if ws.scratch.len() < need {
                                ws.scratch.resize(need, 0.0);
                            }
                            let mask = AttentionMask {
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
                                mask,
                                dst,
                                head_dim,
                                0,
                                &mut ws.scratch[..need],
                                &mut ws.int8,
                            );
                        });
                    });
            });
        } else {
            for head in 0..heads {
                let head_offset = head * head_dim;
                with_attention_workspace(|ws| {
                    let need = attention_scratch_len(1, head_dim);
                    if ws.scratch.len() < need {
                        ws.scratch.resize(need, 0.0);
                    }
                    for b in 0..batch {
                        let base = b * seq_len;
                        let mask = AttentionMask {
                            valid: Some(&patch_valid[base..base + seq_len]),
                            q_positions: None,
                            k_positions: None,
                            window: None,
                            int8_qk: false,
                        };
                        let kv_batch = &pool_kv[base * hidden * 2..];
                        let task = head * batch + b;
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
                            mask,
                            &mut pool_head_out[task * head_dim..(task + 1) * head_dim],
                            head_dim,
                            0,
                            &mut ws.scratch[..need],
                            &mut ws.int8,
                        );
                    }
                });
            }
        }
        let mut pooled = ScratchVec::zeroed(batch * hidden);
        scatter_heads_row_major(&pool_head_out, heads, batch, head_dim, &mut pooled);

        let mut pool_proj = vec![0.0f32; batch * hidden];
        linear(
            &pooled,
            batch,
            hidden,
            hidden,
            self.dir.linear_weight(self.pool_out_weight),
            Some(self.dir.f32_slice(self.pool_out_bias)),
            &mut pool_proj,
        );
        let mut pool_norm = ScratchVec::zeroed(batch * hidden);
        layer_norm(
            &pool_proj,
            batch,
            hidden,
            self.dir.f32_slice(self.pool_norm_weight),
            self.dir.f32_slice(self.pool_norm_bias),
            eps,
            &mut pool_norm,
        );
        let mut pool_mlp = ScratchVec::zeroed(batch * mlp);
        linear(
            &pool_norm,
            batch,
            hidden,
            mlp,
            self.dir.linear_weight(self.pool_fc1_weight),
            Some(self.dir.f32_slice(self.pool_fc1_bias)),
            &mut pool_mlp,
        );
        gelu_tanh_in_place(&mut pool_mlp);
        let mut pool_res = ScratchVec::zeroed(batch * hidden);
        linear(
            &pool_mlp,
            batch,
            mlp,
            hidden,
            self.dir.linear_weight(self.pool_fc2_weight),
            Some(self.dir.f32_slice(self.pool_fc2_bias)),
            &mut pool_res,
        );
        add_in_place(&mut pool_proj, &pool_res);
        trace("image_pool_projection", &pool_proj, &[batch, hidden])?;
        Ok(pool_proj)
    }
}

/// Full SigLIP2 model: text tower and NaFlex image tower sharing one [`ModelDir`].
#[derive(Clone)]
pub struct Siglip2Model {
    pub text: Siglip2TextModel,
    pub image: Siglip2VisionModel,
}

impl Siglip2Model {
    pub fn from_dir(dir: &ModelDir) -> Result<Self> {
        Ok(Self {
            text: Siglip2TextModel::from_dir(dir)?,
            image: Siglip2VisionModel::from_dir(dir)?,
        })
    }
}
