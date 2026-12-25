//! EmbeddingGemma 2 (Gemma 4) vision tower, reusing shared Gemma-4 gated-MLP/QKV-norm blocks and
//! the shared parallel `bidirectional_batch_attention` scheduler.

use crate::arena::ScratchVec;
use crate::embeddinggemma2::{GemmaGatedMlp, run_gemma_gated_mlp, run_gemma_qkv_proj_and_norm};
use crate::error::{Error, Result};
use crate::model_dir::{LinearSpan, ModelDir, TensorSpan};
use crate::ops::{
    BatchAttentionScratch, apply_rope_row, bidirectional_batch_attention, linear, rms_norm,
    rms_norm_add_into,
};
use crate::simd::validate_model_isa;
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

#[derive(Clone, Copy)]
struct VisionLayerSpans {
    input_layernorm: TensorSpan,
    post_attention_layernorm: TensorSpan,
    q_weight: LinearSpan,
    k_weight: LinearSpan,
    v_weight: LinearSpan,
    o_weight: LinearSpan,
    q_norm: TensorSpan,
    k_norm: TensorSpan,
    mlp: GemmaGatedMlp,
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
    let apply_token = |token: usize, token_values: &mut [f32]| {
        let base = token * half_freqs;
        let cos_x = &rope_cos[base..base + half_freqs];
        let sin_x = &rope_sin[base..base + half_freqs];
        let cos_y = &rope_cos[y_offset + base..y_offset + base + half_freqs];
        let sin_y = &rope_sin[y_offset + base..y_offset + base + half_freqs];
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
                .with_max_len(crate::runtime::task_rows(total_tokens, row_width))
                .for_each(|(token, tv)| apply_token(token, tv));
        });
    } else {
        for (token, tv) in values.chunks_exact_mut(row_width).enumerate() {
            apply_token(token, tv);
        }
    }
}

/// Pre-validated EmbeddingGemma 2 vision tower sharing its backing [`ModelDir`].
#[derive(Clone)]
pub struct EmbeddingGemma2VisionModel {
    dir: ModelDir,
    config: EmbeddingGemma2VisionConfig,
    patch_input_proj: LinearSpan,
    position_table: TensorSpan,
    layers: Vec<VisionLayerSpans>,
    embed_projection: LinearSpan,
    embed_output_dim: usize,
    int8_attention: bool,
}

impl EmbeddingGemma2VisionModel {
    pub fn from_dir(dir: &ModelDir, text_hidden_size: usize) -> Result<Self> {
        validate_model_isa(dir.is_w8a8_quantized())?;
        let metadata = dir.metadata();
        if metadata.model != "embeddinggemma2" {
            return Err(Error::new(format!(
                "model {:?} is not a full embeddinggemma2 model",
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
        if config.num_hidden_layers == 0
            || config.hidden_size == 0
            || config.num_attention_heads == 0
            || config.num_attention_heads * config.head_dim != config.hidden_size
            || config.num_key_value_heads != config.num_attention_heads
            || config.head_dim % 4 != 0
            || config.pooling_kernel_size == 0
            || config.patch_size == 0
        {
            return Err(Error::new("invalid EmbeddingGemma2 vision geometry"));
        }

        let hidden = config.hidden_size;
        let intermediate = config.intermediate_size;
        let patch_dim = config.patch_size * config.patch_size * 3;
        let patch_input_proj = dir.linear_span(
            "vision_tower.patch_embedder.input_proj.weight",
            hidden,
            patch_dim,
        )?;
        let position_table = dir.f32_span(
            "vision_tower.patch_embedder.position_embedding_table",
            &[2, config.position_embedding_size, hidden],
        )?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for index in 0..config.num_hidden_layers {
            let prefix = format!("vision_tower.encoder.layers.{index}");
            let name = |suffix: &str| format!("{prefix}.{suffix}");
            layers.push(VisionLayerSpans {
                input_layernorm: dir.f32_span(&name("input_layernorm.weight"), &[hidden])?,
                post_attention_layernorm: dir
                    .f32_span(&name("post_attention_layernorm.weight"), &[hidden])?,
                q_weight: dir.linear_span(
                    &name("self_attn.q_proj.linear.weight"),
                    hidden,
                    hidden,
                )?,
                k_weight: dir.linear_span(
                    &name("self_attn.k_proj.linear.weight"),
                    hidden,
                    hidden,
                )?,
                v_weight: dir.linear_span(
                    &name("self_attn.v_proj.linear.weight"),
                    hidden,
                    hidden,
                )?,
                o_weight: dir.linear_span(
                    &name("self_attn.o_proj.linear.weight"),
                    hidden,
                    hidden,
                )?,
                q_norm: dir.f32_span(&name("self_attn.q_norm.weight"), &[config.head_dim])?,
                k_norm: dir.f32_span(&name("self_attn.k_norm.weight"), &[config.head_dim])?,
                mlp: GemmaGatedMlp {
                    pre_norm: dir.f32_span(&name("pre_feedforward_layernorm.weight"), &[hidden])?,
                    post_norm: dir
                        .f32_span(&name("post_feedforward_layernorm.weight"), &[hidden])?,
                    gate_proj: dir.linear_span(
                        &name("mlp.gate_proj.linear.weight"),
                        intermediate,
                        hidden,
                    )?,
                    up_proj: dir.linear_span(
                        &name("mlp.up_proj.linear.weight"),
                        intermediate,
                        hidden,
                    )?,
                    down_proj: dir.linear_span(
                        &name("mlp.down_proj.linear.weight"),
                        hidden,
                        intermediate,
                    )?,
                },
            });
        }

        let embed_projection = dir.linear_span(
            "embed_vision.embedding_projection.weight",
            text_hidden_size,
            hidden,
        )?;

        Ok(Self {
            dir: dir.clone(),
            config,
            patch_input_proj,
            position_table,
            layers,
            embed_projection,
            embed_output_dim: text_hidden_size,
            int8_attention: dir.is_w8a8_quantized(),
        })
    }

    pub fn config(&self) -> &EmbeddingGemma2VisionConfig {
        &self.config
    }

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
        validate_model_isa(self.int8_attention)?;
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let heads = cfg.num_attention_heads;
        let head_dim = cfg.head_dim;
        let patch_dim = cfg.patch_size * cfg.patch_size * 3;
        let intermediate = cfg.intermediate_size;
        let eps = cfg.rms_norm_eps;
        let pool_k = cfg.pooling_kernel_size;
        let pool_area = pool_k * pool_k;
        if batch == 0 || max_patches == 0 || max_patches % pool_area != 0 {
            return Err(Error::new("invalid vision batch or max_patches"));
        }
        if pixel_values.len() != batch * max_patches * patch_dim
            || position_ids.len() != batch * max_patches * 2
        {
            return Err(Error::new(
                "vision pixel_values / position_ids shape mismatch",
            ));
        }
        let output_length = max_patches / pool_area;
        let total_tokens = batch * max_patches;

        let mut valid_bytes = vec![0u8; total_tokens];
        for token in 0..total_tokens {
            let x = position_ids[token * 2];
            let y = position_ids[token * 2 + 1];
            if !(x == -1 && y == -1) {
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
                valid_bytes[token] = 1;
            }
        }

        let mut scaled_pixels = ScratchVec::zeroed(total_tokens * patch_dim);
        for (dst, &src) in scaled_pixels.iter_mut().zip(pixel_values) {
            *dst = 2.0 * (src - 0.5);
        }
        let mut x = ScratchVec::zeroed(total_tokens * hidden);
        linear(
            &scaled_pixels,
            total_tokens,
            patch_dim,
            hidden,
            self.dir.linear_weight(self.patch_input_proj),
            None,
            &mut x,
        );
        drop(scaled_pixels);

        let pos_table = self.dir.f32_slice(self.position_table);
        for token in 0..total_tokens {
            if valid_bytes[token] == 0 {
                continue;
            }
            let pos_x = position_ids[token * 2] as usize;
            let pos_y = position_ids[token * 2 + 1] as usize;
            let tx = &pos_table[pos_x * hidden..(pos_x + 1) * hidden];
            let ty = &pos_table[(cfg.position_embedding_size + pos_y) * hidden
                ..(cfg.position_embedding_size + pos_y + 1) * hidden];
            let dst = &mut x[token * hidden..(token + 1) * hidden];
            for d in 0..hidden {
                dst[d] += tx[d] + ty[d];
            }
        }
        trace("vision_patch_embedding", &x, &[batch, max_patches, hidden])?;

        let spatial_dim = head_dim / 2;
        let half_freqs = spatial_dim / 2;
        let inv_freq: Vec<f32> = (0..half_freqs)
            .map(|i| 1.0 / cfg.rope_theta.powf((2 * i) as f32 / spatial_dim as f32))
            .collect();
        let mut rope_cos = ScratchVec::zeroed(2 * total_tokens * half_freqs);
        let mut rope_sin = ScratchVec::zeroed(2 * total_tokens * half_freqs);
        for token in 0..total_tokens {
            let px = position_ids[token * 2] as f32;
            let py = position_ids[token * 2 + 1] as f32;
            let off = token * half_freqs;
            for (f, &freq) in inv_freq.iter().enumerate() {
                let ax = px * freq;
                let ay = py * freq;
                rope_cos[off + f] = ax.cos();
                rope_cos[total_tokens * half_freqs + off + f] = ay.cos();
                rope_sin[off + f] = ax.sin();
                rope_sin[total_tokens * half_freqs + off + f] = ay.sin();
            }
        }

        let mut normed = ScratchVec::zeroed(total_tokens * hidden);
        let mut q = ScratchVec::zeroed(total_tokens * hidden);
        let mut k = ScratchVec::zeroed(total_tokens * hidden);
        let mut v = ScratchVec::zeroed(total_tokens * hidden);
        let mut attn = ScratchVec::zeroed(total_tokens * hidden);
        let mut proj = ScratchVec::zeroed(total_tokens * hidden);
        let mut mlp_gate = ScratchVec::zeroed(total_tokens * intermediate);
        let mut mlp_up = ScratchVec::zeroed(total_tokens * intermediate);
        let mut attn_scratch = BatchAttentionScratch::default();

        for (layer_index, layer) in self.layers.iter().enumerate() {
            crate::runtime::check_aborted()?;
            run_gemma_qkv_proj_and_norm(
                &self.dir,
                &x,
                total_tokens,
                hidden,
                layer.input_layernorm,
                layer.q_weight,
                layer.k_weight,
                layer.v_weight,
                heads,
                heads,
                head_dim,
                layer.q_norm,
                layer.k_norm,
                eps,
                &mut normed,
                &mut q,
                &mut k,
                &mut v,
            );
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

            bidirectional_batch_attention(
                &q,
                &k,
                &v,
                batch,
                max_patches,
                heads,
                head_dim,
                1.0,
                Some(&valid_bytes),
                self.int8_attention,
                &mut attn_scratch,
                &mut attn,
            );

            linear(
                &attn,
                total_tokens,
                hidden,
                hidden,
                self.dir.linear_weight(layer.o_weight),
                None,
                &mut proj,
            );
            rms_norm_add_into(
                &proj,
                total_tokens,
                hidden,
                Some(self.dir.f32_slice(layer.post_attention_layernorm)),
                eps,
                &mut x,
            );

            run_gemma_gated_mlp(
                &self.dir,
                &layer.mlp,
                &mut x,
                total_tokens,
                hidden,
                intermediate,
                eps,
                &mut normed,
                &mut mlp_gate,
                &mut mlp_up,
                &mut proj,
            );
            trace(
                &format!("vision_layer_{layer_index:02}"),
                &x,
                &[batch, max_patches, hidden],
            )?;
        }

        let pool_scale = (hidden as f32).sqrt();
        let inv_pool_area = 1.0f32 / pool_area as f32;
        let mut pooled_valid = Vec::new();
        for b in 0..batch {
            let mut block_max_x = 0usize;
            for i in 0..max_patches {
                let px = position_ids[(b * max_patches + i) * 2].max(0) as usize;
                block_max_x = block_max_x.max(px + 1);
            }
            let blocks_per_row = block_max_x / pool_k;
            if blocks_per_row == 0 {
                return Err(Error::new("vision pooling has zero blocks per row"));
            }
            let mut pooled = vec![0.0f32; output_length * hidden];
            let mut touched = vec![false; output_length];
            for i in 0..max_patches {
                let token = b * max_patches + i;
                if valid_bytes[token] == 0 {
                    continue;
                }
                let cx = position_ids[token * 2] as usize;
                let cy = position_ids[token * 2 + 1] as usize;
                let kernel_idx = (cx / pool_k) + blocks_per_row * (cy / pool_k);
                if kernel_idx >= output_length {
                    continue;
                }
                touched[kernel_idx] = true;
                crate::ops::axpy_scaled(
                    &mut pooled[kernel_idx * hidden..(kernel_idx + 1) * hidden],
                    &x[token * hidden..(token + 1) * hidden],
                    inv_pool_area,
                );
            }
            for block in 0..output_length {
                if touched[block] {
                    let slice = &mut pooled[block * hidden..(block + 1) * hidden];
                    for v in slice.iter_mut() {
                        *v *= pool_scale;
                    }
                    pooled_valid.extend_from_slice(slice);
                }
            }
        }
        let total_valid_blocks = pooled_valid.len() / hidden;
        if total_valid_blocks == 0 {
            return Err(Error::new("vision tower produced zero soft tokens"));
        }
        trace(
            "vision_pooled_tokens",
            &pooled_valid,
            &[total_valid_blocks, hidden],
        )?;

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
            self.dir.linear_weight(self.embed_projection),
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
