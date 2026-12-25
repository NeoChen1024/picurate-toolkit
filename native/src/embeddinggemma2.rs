//! EmbeddingGemma 2 text backbone and shared Gemma-4-style gated-MLP / QKV-norm building blocks.

use crate::arena::ScratchVec;
use crate::error::{Error, Result};
use crate::model_dir::{LinearSpan, ModelDir, TensorSpan};
use crate::ops::{
    LinearPart, VarlenAttentionScratch, apply_rope_row, gelu_mul_in_place, linear, linear_fused,
    rms_norm, rms_norm_add_into, rms_norm_add_scaled_into, rms_norm_in_place, varlen_gqa_attention,
};
use crate::simd::validate_model_isa;
use rayon::prelude::*;
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddingGemma2TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub embedding_dim: usize,
    pub hidden_size_per_layer_input: usize,
    pub rms_norm_eps: f32,
    pub sliding_window: usize,
    pub hidden_activation: String,
    pub layer_types: Vec<String>,
    pub layer_head_dims: Vec<usize>,
    pub layer_num_key_value_heads: Vec<usize>,
    pub sliding_rope_theta: f32,
    pub full_rope_theta: f32,
    pub max_length: usize,
    #[serde(default = "default_image_token_id")]
    pub image_token_id: u32,
    #[serde(default = "default_audio_token_id")]
    pub audio_token_id: u32,
    #[serde(default = "default_boa_token_id")]
    pub boa_token_id: u32,
    #[serde(default = "default_eoa_token_id")]
    pub eoa_token_id: u32,
    #[serde(default = "default_pad_token_id")]
    pub pad_token_id: usize,
}

fn default_image_token_id() -> u32 {
    258880
}

fn default_audio_token_id() -> u32 {
    258881
}

fn default_boa_token_id() -> u32 {
    256000
}

fn default_eoa_token_id() -> u32 {
    258883
}

fn default_pad_token_id() -> usize {
    0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LayerKind {
    Sliding,
    Full,
}

struct RopeTable {
    cos: Vec<f32>,
    sin: Vec<f32>,
    half_dim: usize,
}

fn build_rope_table(seq_len: usize, head_dim: usize, theta: f32) -> RopeTable {
    let half_dim = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half_dim)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / head_dim as f32))
        .collect();
    let mut cos = vec![0.0f32; seq_len * half_dim];
    let mut sin = vec![0.0f32; seq_len * half_dim];
    for pos in 0..seq_len {
        for (i, &freq) in inv_freq.iter().enumerate() {
            let angle = pos as f32 * freq;
            cos[pos * half_dim + i] = angle.cos();
            sin[pos * half_dim + i] = angle.sin();
        }
    }
    RopeTable { cos, sin, half_dim }
}

fn apply_rope(
    values: &mut [f32],
    positions: &[usize],
    heads: usize,
    head_dim: usize,
    table: &RopeTable,
) {
    let _profile = crate::profile::scope(crate::profile::Phase::Rope);
    let half = table.half_dim;
    let row_width = heads * head_dim;
    let apply_token = |token: usize, token_values: &mut [f32]| {
        let position = positions[token];
        let cos_row = &table.cos[position * half..(position + 1) * half];
        let sin_row = &table.sin[position * half..(position + 1) * half];
        for head in 0..heads {
            apply_rope_row(
                &mut token_values[head * head_dim..(head + 1) * head_dim],
                cos_row,
                sin_row,
            );
        }
    };
    if crate::runtime::threads() > 1
        && positions.len() * row_width >= 16_384
        && positions.len() >= 16
    {
        crate::runtime::install(|| {
            values
                .par_chunks_mut(row_width)
                .enumerate()
                .with_max_len(crate::runtime::task_rows(positions.len(), row_width))
                .for_each(|(token, tv)| apply_token(token, tv));
        });
    } else {
        for (token, tv) in values.chunks_exact_mut(row_width).enumerate() {
            apply_token(token, tv);
        }
    }
}

/// Shared Gemma-4-style QKV projection + per-head Q/K/V RMSNorm helper (used by both EG2 text and vision).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_gemma_qkv_proj_and_norm(
    dir: &ModelDir,
    x: &[f32],
    tokens: usize,
    hidden: usize,
    input_norm: TensorSpan,
    q_weight: LinearSpan,
    k_weight: LinearSpan,
    v_weight: LinearSpan,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    q_norm: TensorSpan,
    k_norm: TensorSpan,
    eps: f32,
    normed: &mut [f32],
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
) {
    let q_dim = q_heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    rms_norm(
        x,
        tokens,
        hidden,
        Some(dir.f32_slice(input_norm)),
        eps,
        normed,
    );
    let mut projections = [
        LinearPart {
            out_dim: q_dim,
            weight: dir.linear_weight(q_weight),
            bias: None,
            out: &mut q[..tokens * q_dim],
        },
        LinearPart {
            out_dim: kv_dim,
            weight: dir.linear_weight(k_weight),
            bias: None,
            out: &mut k[..tokens * kv_dim],
        },
        LinearPart {
            out_dim: kv_dim,
            weight: dir.linear_weight(v_weight),
            bias: None,
            out: &mut v[..tokens * kv_dim],
        },
    ];
    linear_fused(normed, tokens, hidden, &mut projections);
    rms_norm_in_place(
        &mut q[..tokens * q_dim],
        tokens * q_heads,
        head_dim,
        Some(dir.f32_slice(q_norm)),
        eps,
    );
    rms_norm_in_place(
        &mut k[..tokens * kv_dim],
        tokens * kv_heads,
        head_dim,
        Some(dir.f32_slice(k_norm)),
        eps,
    );
    rms_norm_in_place(
        &mut v[..tokens * kv_dim],
        tokens * kv_heads,
        head_dim,
        None,
        eps,
    );
}

/// Shared Gemma-4-style pre/post-RMSNorm gated-GELU MLP block (`x += post_norm(down(gelu(gate(pre_norm(x))) * up(pre_norm(x))))`).
#[derive(Clone, Copy)]
pub(crate) struct GemmaGatedMlp {
    pub pre_norm: TensorSpan,
    pub post_norm: TensorSpan,
    pub gate_proj: LinearSpan,
    pub up_proj: LinearSpan,
    pub down_proj: LinearSpan,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_gemma_gated_mlp(
    dir: &ModelDir,
    mlp: &GemmaGatedMlp,
    x: &mut [f32],
    tokens: usize,
    hidden: usize,
    intermediate: usize,
    eps: f32,
    normed: &mut [f32],
    gate_buf: &mut [f32],
    up_buf: &mut [f32],
    proj_buf: &mut [f32],
) {
    rms_norm(
        x,
        tokens,
        hidden,
        Some(dir.f32_slice(mlp.pre_norm)),
        eps,
        normed,
    );
    let mut parts = [
        LinearPart {
            out_dim: intermediate,
            weight: dir.linear_weight(mlp.gate_proj),
            bias: None,
            out: gate_buf,
        },
        LinearPart {
            out_dim: intermediate,
            weight: dir.linear_weight(mlp.up_proj),
            bias: None,
            out: up_buf,
        },
    ];
    linear_fused(normed, tokens, hidden, &mut parts);
    gelu_mul_in_place(gate_buf, up_buf);
    linear(
        gate_buf,
        tokens,
        intermediate,
        hidden,
        dir.linear_weight(mlp.down_proj),
        None,
        proj_buf,
    );
    rms_norm_add_into(
        proj_buf,
        tokens,
        hidden,
        Some(dir.f32_slice(mlp.post_norm)),
        eps,
        x,
    );
}

#[derive(Clone, Copy)]
struct TextAttentionSpans {
    kind: LayerKind,
    head_dim: usize,
    kv_heads: usize,
    q_weight: LinearSpan,
    k_weight: LinearSpan,
    v_weight: LinearSpan,
    o_weight: LinearSpan,
    q_norm_weight: TensorSpan,
    k_norm_weight: TensorSpan,
}

#[derive(Clone, Copy)]
struct TextLayerSpans {
    input_layernorm: TensorSpan,
    post_attention_layernorm: TensorSpan,
    attention: TextAttentionSpans,
    mlp: GemmaGatedMlp,
    ple_input_gate: LinearSpan,
    ple_projection: LinearSpan,
    ple_post_norm: TensorSpan,
    layer_scalar: f32,
}

/// Row-major `[batch, seq_len]` token layout that the trace tensors of a masked batch keep.
struct TraceLayout<'a> {
    batch: usize,
    seq_len: usize,
    /// `[batch, seq_len]` index of each token of the forward pass.
    slots: &'a [usize],
}

impl TraceLayout<'_> {
    /// Pass a per-token tensor `[tokens, tail..]` to `trace` as `[batch, seq_len, tail..]`.
    /// A masked token has no value in the forward pass, so its entries are zero.
    fn emit<F>(&self, trace: &mut F, name: &str, values: &[f32], tail: &[usize]) -> Result<()>
    where
        F: FnMut(&str, &[f32], &[usize]) -> Result<()>,
    {
        let mut shape = vec![self.batch, self.seq_len];
        shape.extend_from_slice(tail);
        if self.slots.len() == self.batch * self.seq_len {
            return trace(name, values, &shape);
        }
        let width: usize = tail.iter().product();
        let mut padded = vec![0.0f32; self.batch * self.seq_len * width];
        for (token, &slot) in self.slots.iter().enumerate() {
            padded[slot * width..(slot + 1) * width]
                .copy_from_slice(&values[token * width..(token + 1) * width]);
        }
        trace(name, &padded, &shape)
    }
}

/// Pre-validated EmbeddingGemma 2 text backbone sharing its backing [`ModelDir`].
#[derive(Clone)]
pub struct EmbeddingGemma2TextModel {
    dir: ModelDir,
    config: EmbeddingGemma2TextConfig,
    token_embedding: TensorSpan,
    embedding_projection: LinearSpan,
    final_norm_weight: TensorSpan,
    ple_projection_weight: LinearSpan,
    ple_projection_norm_weight: TensorSpan,
    layers: Vec<TextLayerSpans>,
    int8_attention: bool,
}

impl EmbeddingGemma2TextModel {
    pub fn from_dir(dir: &ModelDir) -> Result<Self> {
        validate_model_isa(dir.is_w8a8_quantized())?;
        let metadata = dir.metadata();
        let config_value = match metadata.model.as_str() {
            "embeddinggemma2_text" => metadata.config.clone(),
            "embeddinggemma2" => metadata
                .config
                .get("text")
                .cloned()
                .ok_or_else(|| Error::new("EmbeddingGemma2 full config is missing `text`"))?,
            other => {
                return Err(Error::new(format!(
                    "model {other:?} is not embeddinggemma2_text or embeddinggemma2"
                )));
            }
        };
        let config: EmbeddingGemma2TextConfig = serde_json::from_value(config_value)?;
        if config.hidden_activation != "gelu_pytorch_tanh" {
            return Err(Error::new(format!(
                "unsupported EmbeddingGemma 2 activation {:?}",
                config.hidden_activation
            )));
        }
        let num_layers = config.num_hidden_layers;
        if num_layers == 0
            || config.max_length == 0
            || config.num_attention_heads == 0
            || config.hidden_size_per_layer_input == 0
        {
            return Err(Error::new("invalid EmbeddingGemma 2 geometry"));
        }
        if config.layer_types.len() != num_layers
            || config.layer_head_dims.len() != num_layers
            || config.layer_num_key_value_heads.len() != num_layers
        {
            return Err(Error::new(
                "EmbeddingGemma 2 per-layer config arrays do not match num_hidden_layers",
            ));
        }

        let hidden = config.hidden_size;
        let intermediate = config.intermediate_size;
        let embedding_dim = config.embedding_dim;
        let per_layer_input = config.hidden_size_per_layer_input;
        let ple_dim = num_layers * per_layer_input;
        let q_heads = config.num_attention_heads;

        let token_embedding = dir.f32_span(
            "language_model.embed_tokens.weight",
            &[config.vocab_size, hidden],
        )?;
        let embedding_projection = dir.linear_span(
            "language_model.embedding_projection.weight",
            embedding_dim,
            hidden,
        )?;
        let final_norm_weight = dir.f32_span("language_model.norm.weight", &[hidden])?;
        let ple_projection_weight = dir.linear_span(
            "language_model.ple.per_layer_model_projection.weight",
            ple_dim,
            hidden,
        )?;
        let ple_projection_norm_weight = dir.f32_span(
            "language_model.ple.per_layer_projection_norm.weight",
            &[per_layer_input],
        )?;

        let mut sliding_hd = None;
        let mut full_hd = None;
        let mut layers = Vec::with_capacity(num_layers);
        for index in 0..num_layers {
            let kind = match config.layer_types[index].as_str() {
                "sliding_attention" => LayerKind::Sliding,
                "full_attention" => LayerKind::Full,
                other => {
                    return Err(Error::new(format!(
                        "unsupported EmbeddingGemma 2 layer type {other:?} at layer {index}"
                    )));
                }
            };
            let head_dim = config.layer_head_dims[index];
            let kv_heads = config.layer_num_key_value_heads[index];
            if head_dim == 0 || kv_heads == 0 || q_heads % kv_heads != 0 || head_dim % 2 != 0 {
                return Err(Error::new(format!(
                    "invalid EmbeddingGemma 2 attention geometry at layer {index}"
                )));
            }
            let slot = match kind {
                LayerKind::Sliding => &mut sliding_hd,
                LayerKind::Full => &mut full_hd,
            };
            if let Some(prev) = *slot {
                if prev != head_dim {
                    return Err(Error::new(format!(
                        "EmbeddingGemma 2 head_dim varies within layer type at layer {index}"
                    )));
                }
            } else {
                *slot = Some(head_dim);
            }

            let q_dim = q_heads * head_dim;
            let kv_dim = kv_heads * head_dim;
            let prefix = format!("language_model.layers.{index}");
            let name = |suffix: &str| format!("{prefix}.{suffix}");
            let scalar_span = dir.f32_span(&name("layer_scalar"), &[1])?;
            let layer_scalar = dir.f32_slice(scalar_span)[0];
            layers.push(TextLayerSpans {
                input_layernorm: dir.f32_span(&name("input_layernorm.weight"), &[hidden])?,
                post_attention_layernorm: dir
                    .f32_span(&name("post_attention_layernorm.weight"), &[hidden])?,
                attention: TextAttentionSpans {
                    kind,
                    head_dim,
                    kv_heads,
                    q_weight: dir.linear_span(&name("self_attn.q_proj.weight"), q_dim, hidden)?,
                    k_weight: dir.linear_span(&name("self_attn.k_proj.weight"), kv_dim, hidden)?,
                    v_weight: dir.linear_span(&name("self_attn.v_proj.weight"), kv_dim, hidden)?,
                    o_weight: dir.linear_span(&name("self_attn.o_proj.weight"), hidden, q_dim)?,
                    q_norm_weight: dir.f32_span(&name("self_attn.q_norm.weight"), &[head_dim])?,
                    k_norm_weight: dir.f32_span(&name("self_attn.k_norm.weight"), &[head_dim])?,
                },
                mlp: GemmaGatedMlp {
                    pre_norm: dir.f32_span(&name("pre_feedforward_layernorm.weight"), &[hidden])?,
                    post_norm: dir
                        .f32_span(&name("post_feedforward_layernorm.weight"), &[hidden])?,
                    gate_proj: dir.linear_span(
                        &name("mlp.gate_proj.weight"),
                        intermediate,
                        hidden,
                    )?,
                    up_proj: dir.linear_span(&name("mlp.up_proj.weight"), intermediate, hidden)?,
                    down_proj: dir.linear_span(
                        &name("mlp.down_proj.weight"),
                        hidden,
                        intermediate,
                    )?,
                },
                ple_input_gate: dir.linear_span(
                    &name("ple_block.per_layer_input_gate.weight"),
                    per_layer_input,
                    hidden,
                )?,
                ple_projection: dir.linear_span(
                    &name("ple_block.per_layer_projection.weight"),
                    hidden,
                    per_layer_input,
                )?,
                ple_post_norm: dir.f32_span(
                    &name("ple_block.post_per_layer_input_norm.weight"),
                    &[hidden],
                )?,
                layer_scalar,
            });
        }

        Ok(Self {
            dir: dir.clone(),
            config,
            token_embedding,
            embedding_projection,
            final_norm_weight,
            ple_projection_weight,
            ple_projection_norm_weight,
            layers,
            int8_attention: dir.is_w8a8_quantized(),
        })
    }

    pub fn config(&self) -> &EmbeddingGemma2TextConfig {
        &self.config
    }

    pub fn encode_ids(
        &self,
        token_ids: &[u32],
        attention_mask: &[u8],
        batch: usize,
        seq_len: usize,
    ) -> Result<Vec<f32>> {
        self.encode_ids_with_trace(token_ids, attention_mask, batch, seq_len, |_, _, _| Ok(()))
    }

    pub fn encode_ids_with_trace<F>(
        &self,
        token_ids: &[u32],
        attention_mask: &[u8],
        batch: usize,
        seq_len: usize,
        trace: F,
    ) -> Result<Vec<f32>>
    where
        F: FnMut(&str, &[f32], &[usize]) -> Result<()>,
    {
        self.encode_ids_with_images_and_trace(
            token_ids,
            attention_mask,
            batch,
            seq_len,
            None,
            trace,
        )
    }

    pub fn encode_ids_with_images_and_trace<F>(
        &self,
        token_ids: &[u32],
        attention_mask: &[u8],
        batch: usize,
        seq_len: usize,
        image_embeddings: Option<&[f32]>,
        trace: F,
    ) -> Result<Vec<f32>>
    where
        F: FnMut(&str, &[f32], &[usize]) -> Result<()>,
    {
        self.encode_ids_with_multimodal_and_trace(
            token_ids,
            attention_mask,
            batch,
            seq_len,
            image_embeddings,
            None,
            trace,
        )
    }

    /// Encode `[batch, seq_len]` token rows that carry a `0/1` attention mask.
    ///
    /// The method removes the masked tokens and runs the forward pass of
    /// [`Self::encode_packed_with_multimodal`]. The result of a row depends only on its unmasked
    /// tokens and on their row offsets, which are the token positions. A right-padded row
    /// therefore gets the result that the same row gets in a packed batch. Image and audio
    /// features belong to the unmasked placeholder tokens, in row order. Trace tensors keep the
    /// `[batch, seq_len, ..]` layout and are zero at the masked tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_ids_with_multimodal_and_trace<F>(
        &self,
        token_ids: &[u32],
        attention_mask: &[u8],
        batch: usize,
        seq_len: usize,
        image_embeddings: Option<&[f32]>,
        audio_embeddings: Option<&[f32]>,
        mut trace: F,
    ) -> Result<Vec<f32>>
    where
        F: FnMut(&str, &[f32], &[usize]) -> Result<()>,
    {
        if batch == 0
            || seq_len == 0
            || token_ids.len() != batch * seq_len
            || attention_mask.len() != batch * seq_len
        {
            return Err(Error::new(format!(
                "invalid batch token/mask shape: batch {batch}, sequence {seq_len}, ids {}, mask {}",
                token_ids.len(),
                attention_mask.len()
            )));
        }
        if seq_len > self.config.max_length {
            return Err(Error::new(format!(
                "input sequence has {seq_len} tokens, exceeding EmbeddingGemma 2 context limit {}",
                self.config.max_length
            )));
        }
        if attention_mask.iter().any(|&v| v > 1) {
            return Err(Error::new("attention_mask must contain 0/1 values"));
        }
        let mut packed_ids = Vec::with_capacity(token_ids.len());
        let mut positions = Vec::with_capacity(token_ids.len());
        let mut slots = Vec::with_capacity(token_ids.len());
        let mut ranges = Vec::with_capacity(batch);
        for row in 0..batch {
            let start = packed_ids.len();
            for offset in 0..seq_len {
                let slot = row * seq_len + offset;
                if attention_mask[slot] != 0 {
                    packed_ids.push(token_ids[slot]);
                    positions.push(offset);
                    slots.push(slot);
                }
            }
            if packed_ids.len() == start {
                return Err(Error::new(format!("sequence {row} has no valid tokens")));
            }
            ranges.push((start, packed_ids.len()));
        }
        let layout = TraceLayout {
            batch,
            seq_len,
            slots: &slots,
        };
        self.forward_impl(
            &packed_ids,
            &positions,
            &ranges,
            Some(&layout),
            image_embeddings,
            audio_embeddings,
            &mut trace,
        )
    }

    pub fn encode_packed(&self, token_ids: &[u32], cu_seqlens: &[usize]) -> Result<Vec<f32>> {
        self.encode_packed_with_multimodal(token_ids, cu_seqlens, None, None)
    }

    pub fn encode_packed_with_images(
        &self,
        token_ids: &[u32],
        cu_seqlens: &[usize],
        image_embeddings: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        self.encode_packed_with_multimodal(token_ids, cu_seqlens, image_embeddings, None)
    }

    pub fn encode_packed_with_multimodal(
        &self,
        token_ids: &[u32],
        cu_seqlens: &[usize],
        image_embeddings: Option<&[f32]>,
        audio_embeddings: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        if cu_seqlens.len() < 2 || token_ids.is_empty() {
            return Err(Error::new(
                "packed batch needs at least one non-empty sequence",
            ));
        }
        if cu_seqlens[0] != 0 || cu_seqlens[cu_seqlens.len() - 1] != token_ids.len() {
            return Err(Error::new(format!(
                "packed cu_seqlens must start at 0 and end at {}, got {:?}",
                token_ids.len(),
                cu_seqlens
            )));
        }
        let mut ranges = Vec::with_capacity(cu_seqlens.len() - 1);
        let mut positions = Vec::with_capacity(token_ids.len());
        let mut cursor = 0usize;
        for pair in cu_seqlens.windows(2) {
            let (start, end) = (pair[0], pair[1]);
            if start != cursor || end <= start || end > token_ids.len() {
                return Err(Error::new(format!(
                    "invalid packed cu_seqlens boundary segment {start}..{end} after {cursor}"
                )));
            }
            let length = end - start;
            if length > self.config.max_length {
                return Err(Error::new(format!(
                    "packed sequence has {length} tokens, exceeding EmbeddingGemma 2 context limit {}",
                    self.config.max_length
                )));
            }
            positions.extend(0..length);
            ranges.push((start, end));
            cursor = end;
        }
        self.forward_impl(
            token_ids,
            &positions,
            &ranges,
            None,
            image_embeddings,
            audio_embeddings,
            &mut |_, _, _| Ok(()),
        )
    }

    /// Run the text backbone over packed sequences: `sequence_ranges` splits `token_ids` into
    /// consecutive non-empty sequences, and `positions` holds the RoPE position of each token,
    /// ascending in each sequence. Both public entry points end here, so they share one arithmetic.
    #[allow(clippy::too_many_arguments)]
    fn forward_impl<F>(
        &self,
        token_ids: &[u32],
        positions: &[usize],
        sequence_ranges: &[(usize, usize)],
        trace_layout: Option<&TraceLayout>,
        image_embeddings: Option<&[f32]>,
        audio_embeddings: Option<&[f32]>,
        trace: &mut F,
    ) -> Result<Vec<f32>>
    where
        F: FnMut(&str, &[f32], &[usize]) -> Result<()>,
    {
        validate_model_isa(self.int8_attention)?;
        let cfg = &self.config;
        let total = token_ids.len();
        if total == 0 || positions.len() != total {
            return Err(Error::new(
                "packed batch is empty or positions length mismatches tokens",
            ));
        }
        let rope_positions = positions.iter().max().map_or(0, |&last| last + 1);

        let hidden = cfg.hidden_size;
        let num_layers = cfg.num_hidden_layers;
        let intermediate = cfg.intermediate_size;
        let per = cfg.hidden_size_per_layer_input;
        let ple_dim = num_layers * per;
        let embedding_dim = cfg.embedding_dim;
        let q_heads = cfg.num_attention_heads;
        let eps = cfg.rms_norm_eps;

        let tok_table = self.dir.f32_slice(self.token_embedding);
        let embed_scale = (hidden as f32).sqrt();
        let mut x = ScratchVec::zeroed(total * hidden);
        let mut image_token_positions = Vec::new();
        let mut audio_token_positions = Vec::new();
        for (token_index, &token_id) in token_ids.iter().enumerate() {
            let token = if token_id == cfg.image_token_id {
                image_token_positions.push(token_index);
                cfg.pad_token_id
            } else if token_id == cfg.audio_token_id {
                audio_token_positions.push(token_index);
                cfg.pad_token_id
            } else {
                token_id as usize
            };
            if token >= cfg.vocab_size {
                return Err(Error::new(format!(
                    "token id {token} at token {token_index} is outside vocab {}",
                    cfg.vocab_size
                )));
            }
            let src = &tok_table[token * hidden..(token + 1) * hidden];
            let dst = &mut x[token_index * hidden..(token_index + 1) * hidden];
            for d in 0..hidden {
                dst[d] = src[d] * embed_scale;
            }
        }
        if let Some(layout) = trace_layout {
            layout.emit(trace, "text_embeddings_scaled", &x, &[hidden])?;
        }
        match image_embeddings {
            Some(features) => {
                let expected = image_token_positions.len() * hidden;
                if features.len() != expected {
                    return Err(Error::new(format!(
                        "image soft token count mismatch: {} positions need {expected} floats, got {}",
                        image_token_positions.len(),
                        features.len()
                    )));
                }
                for (slot, &pos) in image_token_positions.iter().enumerate() {
                    x[pos * hidden..(pos + 1) * hidden]
                        .copy_from_slice(&features[slot * hidden..(slot + 1) * hidden]);
                }
            }
            None if !image_token_positions.is_empty() => {
                return Err(Error::new(format!(
                    "input contains {} image token placeholders but no image embeddings were provided",
                    image_token_positions.len()
                )));
            }
            None => {}
        }
        match audio_embeddings {
            Some(features) => {
                let expected = audio_token_positions.len() * hidden;
                if features.len() != expected {
                    return Err(Error::new(format!(
                        "audio soft token count mismatch: {} positions need {expected} floats, got {}",
                        audio_token_positions.len(),
                        features.len()
                    )));
                }
                for (slot, &pos) in audio_token_positions.iter().enumerate() {
                    x[pos * hidden..(pos + 1) * hidden]
                        .copy_from_slice(&features[slot * hidden..(slot + 1) * hidden]);
                }
            }
            None if !audio_token_positions.is_empty() => {
                return Err(Error::new(format!(
                    "input contains {} audio token placeholders but no audio embeddings were provided",
                    audio_token_positions.len()
                )));
            }
            None => {}
        }

        let mut ple = ScratchVec::zeroed(total * ple_dim);
        linear(
            &x,
            total,
            hidden,
            ple_dim,
            self.dir.linear_weight(self.ple_projection_weight),
            None,
            &mut ple,
        );
        let ple_scale = 1.0 / (hidden as f32).sqrt();
        for v in ple.iter_mut() {
            *v *= ple_scale;
        }
        rms_norm_in_place(
            &mut ple,
            total * num_layers,
            per,
            Some(self.dir.f32_slice(self.ple_projection_norm_weight)),
            eps,
        );
        if let Some(layout) = trace_layout {
            layout.emit(trace, "text_ple", &ple, &[num_layers, per])?;
        }

        let sliding_rope = self
            .layers
            .iter()
            .find(|l| l.attention.kind == LayerKind::Sliding)
            .map(|l| {
                build_rope_table(rope_positions, l.attention.head_dim, cfg.sliding_rope_theta)
            });
        let full_rope = self
            .layers
            .iter()
            .find(|l| l.attention.kind == LayerKind::Full)
            .map(|l| build_rope_table(rope_positions, l.attention.head_dim, cfg.full_rope_theta));

        let max_q_dim = self
            .layers
            .iter()
            .map(|l| q_heads * l.attention.head_dim)
            .max()
            .unwrap_or(0);
        let max_kv_dim = self
            .layers
            .iter()
            .map(|l| l.attention.kv_heads * l.attention.head_dim)
            .max()
            .unwrap_or(0);

        let mut normed = ScratchVec::zeroed(total * hidden);
        let mut q = ScratchVec::zeroed(total * max_q_dim);
        let mut k = ScratchVec::zeroed(total * max_kv_dim);
        let mut v = ScratchVec::zeroed(total * max_kv_dim);
        let mut attn_out = ScratchVec::zeroed(total * max_q_dim);
        let mut proj_out = ScratchVec::zeroed(total * hidden);
        let mut mlp_gate = ScratchVec::zeroed(total * intermediate);
        let mut mlp_up = ScratchVec::zeroed(total * intermediate);
        let mut ple_layer = ScratchVec::zeroed(total * per);
        let mut ple_gate = ScratchVec::zeroed(total * per);
        let mut attn_scratch = VarlenAttentionScratch::default();

        for (layer_index, layer) in self.layers.iter().enumerate() {
            crate::runtime::check_aborted()?;
            let attn = &layer.attention;
            let head_dim = attn.head_dim;
            let kv_heads = attn.kv_heads;
            let q_dim = q_heads * head_dim;
            let kv_dim = kv_heads * head_dim;

            for token in 0..total {
                let src = (token * num_layers + layer_index) * per;
                ple_layer[token * per..(token + 1) * per].copy_from_slice(&ple[src..src + per]);
            }

            run_gemma_qkv_proj_and_norm(
                &self.dir,
                &x,
                total,
                hidden,
                layer.input_layernorm,
                attn.q_weight,
                attn.k_weight,
                attn.v_weight,
                q_heads,
                kv_heads,
                head_dim,
                attn.q_norm_weight,
                attn.k_norm_weight,
                eps,
                &mut normed,
                &mut q,
                &mut k,
                &mut v,
            );

            let rope = match attn.kind {
                LayerKind::Sliding => sliding_rope.as_ref().expect("sliding RoPE"),
                LayerKind::Full => full_rope.as_ref().expect("full RoPE"),
            };
            apply_rope(&mut q[..total * q_dim], positions, q_heads, head_dim, rope);
            apply_rope(
                &mut k[..total * kv_dim],
                positions,
                kv_heads,
                head_dim,
                rope,
            );

            let window = (attn.kind == LayerKind::Sliding).then_some(cfg.sliding_window);
            varlen_gqa_attention(
                &q[..total * q_dim],
                &k[..total * kv_dim],
                &v[..total * kv_dim],
                positions,
                sequence_ranges,
                None,
                q_heads,
                kv_heads,
                head_dim,
                window,
                1.0,
                self.int8_attention,
                &mut attn_scratch,
                &mut attn_out[..total * q_dim],
            );

            linear(
                &attn_out[..total * q_dim],
                total,
                q_dim,
                hidden,
                self.dir.linear_weight(attn.o_weight),
                None,
                &mut proj_out,
            );
            rms_norm_add_into(
                &proj_out,
                total,
                hidden,
                Some(self.dir.f32_slice(layer.post_attention_layernorm)),
                eps,
                &mut x,
            );

            run_gemma_gated_mlp(
                &self.dir,
                &layer.mlp,
                &mut x,
                total,
                hidden,
                intermediate,
                eps,
                &mut normed,
                &mut mlp_gate,
                &mut mlp_up,
                &mut proj_out,
            );

            linear(
                &x,
                total,
                hidden,
                per,
                self.dir.linear_weight(layer.ple_input_gate),
                None,
                &mut ple_gate,
            );
            gelu_mul_in_place(&mut ple_gate, &ple_layer);
            linear(
                &ple_gate,
                total,
                per,
                hidden,
                self.dir.linear_weight(layer.ple_projection),
                None,
                &mut proj_out,
            );
            rms_norm_add_scaled_into(
                &proj_out,
                total,
                hidden,
                Some(self.dir.f32_slice(layer.ple_post_norm)),
                eps,
                &mut x,
                layer.layer_scalar,
            );
            if let Some(layout) = trace_layout {
                layout.emit(
                    trace,
                    &format!("text_layer_{layer_index:02}"),
                    &x,
                    &[hidden],
                )?;
            }
        }

        rms_norm(
            &x,
            total,
            hidden,
            Some(self.dir.f32_slice(self.final_norm_weight)),
            eps,
            &mut normed,
        );
        if let Some(layout) = trace_layout {
            layout.emit(trace, "text_final_norm", &normed, &[hidden])?;
        }
        let mut projected = ScratchVec::zeroed(total * embedding_dim);
        linear(
            &normed,
            total,
            hidden,
            embedding_dim,
            self.dir.linear_weight(self.embedding_projection),
            None,
            &mut projected,
        );
        if let Some(layout) = trace_layout {
            layout.emit(trace, "text_projected", &projected, &[embedding_dim])?;
            layout.emit(trace, "projected_tokens", &projected, &[embedding_dim])?;
        }

        let sequences = sequence_ranges.len();
        let mut pooled = vec![0.0f32; sequences * embedding_dim];
        for (seq_idx, &(start, end)) in sequence_ranges.iter().enumerate() {
            let dst = &mut pooled[seq_idx * embedding_dim..(seq_idx + 1) * embedding_dim];
            for token_index in start..end {
                crate::ops::axpy_scaled(
                    dst,
                    &projected[token_index * embedding_dim..(token_index + 1) * embedding_dim],
                    1.0,
                );
            }
            let inv = 1.0 / (end - start) as f32;
            for v in dst.iter_mut() {
                *v *= inv;
            }
        }
        if trace_layout.is_some() {
            trace("final_raw", &pooled, &[sequences, embedding_dim])?;
        }
        Ok(pooled)
    }
}
