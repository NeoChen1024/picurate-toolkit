use crate::arena::ScratchVec;
use crate::blob::Blob;
use crate::error::{Error, Result};
use crate::ops::{
    AttentionMask, Int8PackedKeys, Int8PackedValues, LinearPart, LinearWeight, PrepackedKeys,
    apply_rope_row, attention_key_panels, attention_online, attention_online_packed,
    attention_scratch_len, attention_value_blocks, avx512_vnni_supported, gelu_mul_in_place,
    linear, linear_fused, pack_attention_keys_u8, pack_attention_values_i8, rms_norm,
    rms_norm_add_into, rms_norm_add_scaled_into, rms_norm_in_place, with_attention_workspace,
};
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
    #[serde(default = "default_pad_token_id")]
    pub pad_token_id: usize,
}

fn default_image_token_id() -> u32 {
    258880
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

#[derive(Clone, Copy)]
struct TextAttentionJob {
    head: usize,
    start: usize,
    end: usize,
    seq_index: usize,
    qb: usize,
    qcount: usize,
    key_lo: usize,
    key_hi: usize,
}

fn build_rope_table(seq_len: usize, head_dim: usize, theta: f32) -> RopeTable {
    let half_dim = head_dim / 2;
    let mut inv_freq = Vec::with_capacity(half_dim);
    for i in 0..half_dim {
        let exponent = (2 * i) as f32 / head_dim as f32;
        inv_freq.push(1.0 / theta.powf(exponent));
    }
    let mut cos = vec![0.0f32; seq_len * half_dim];
    let mut sin = vec![0.0f32; seq_len * half_dim];
    for pos in 0..seq_len {
        for i in 0..half_dim {
            let angle = pos as f32 * inv_freq[i];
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
    assert_eq!(table.half_dim, head_dim / 2, "RoPE head dimension mismatch");
    assert_eq!(
        values.len(),
        positions.len() * heads * head_dim,
        "RoPE shape"
    );
    let half = table.half_dim;
    let row_width = heads * head_dim;
    let apply_token = |token: usize, token_values: &mut [f32]| {
        let position = positions[token];
        let cos_row = &table.cos[position * half..(position + 1) * half];
        let sin_row = &table.sin[position * half..(position + 1) * half];
        for head in 0..heads {
            let row = &mut token_values[head * head_dim..(head + 1) * head_dim];
            apply_rope_row(row, cos_row, sin_row);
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
                .for_each(|(token, token_values)| apply_token(token, token_values));
        });
    } else {
        for (token, token_values) in values.chunks_exact_mut(row_width).enumerate() {
            apply_token(token, token_values);
        }
    }
}

struct AttentionWeights<'a> {
    kind: LayerKind,
    head_dim: usize,
    kv_heads: usize,
    q_weight: LinearWeight<'a>,
    k_weight: LinearWeight<'a>,
    v_weight: LinearWeight<'a>,
    o_weight: LinearWeight<'a>,
    q_norm_weight: &'a [f32],
    k_norm_weight: &'a [f32],
}

struct LayerWeights<'a> {
    input_layernorm_weight: &'a [f32],
    post_attention_layernorm_weight: &'a [f32],
    pre_feedforward_layernorm_weight: &'a [f32],
    post_feedforward_layernorm_weight: &'a [f32],
    attention: AttentionWeights<'a>,
    gate_proj_weight: LinearWeight<'a>,
    up_proj_weight: LinearWeight<'a>,
    down_proj_weight: LinearWeight<'a>,
    ple_input_gate_weight: LinearWeight<'a>,
    ple_projection_weight: LinearWeight<'a>,
    ple_post_norm_weight: &'a [f32],
    layer_scalar: f32,
}

/// EmbeddingGemma 2 text backbone with its final projection, borrowing FP32 weights from a packed blob.
pub struct EmbeddingGemma2TextModel<'a> {
    config: EmbeddingGemma2TextConfig,
    token_embedding: &'a [f32],
    embedding_projection: LinearWeight<'a>,
    final_norm_weight: &'a [f32],
    ple_projection_weight: LinearWeight<'a>,
    ple_projection_norm_weight: &'a [f32],
    layers: Vec<LayerWeights<'a>>,
    int8_attention: bool,
}

fn shape2(rows: usize, cols: usize) -> [usize; 2] {
    [rows, cols]
}

impl<'a> EmbeddingGemma2TextModel<'a> {
    pub fn from_blob(blob: &'a Blob) -> Result<Self> {
        let metadata = blob.metadata();
        let config_value = match metadata.model.as_str() {
            "embeddinggemma2_text" => metadata.config.clone(),
            "embeddinggemma2" => metadata
                .config
                .get("text")
                .cloned()
                .ok_or_else(|| Error::new("EmbeddingGemma2 full config is missing `text`"))?,
            _ => {
                return Err(Error::new(format!(
                    "blob model {:?} is not embeddinggemma2_text or embeddinggemma2",
                    metadata.model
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
        if num_layers == 0 {
            return Err(Error::new("EmbeddingGemma 2 has no layers"));
        }
        if config.max_length == 0 {
            return Err(Error::new("EmbeddingGemma 2 max_length must be positive"));
        }
        if config.num_attention_heads == 0 || config.hidden_size_per_layer_input == 0 {
            return Err(Error::new("invalid EmbeddingGemma 2 attention/PLE sizes"));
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

        let token_embedding = blob.tensor_exact(
            "language_model.embed_tokens.weight",
            &shape2(config.vocab_size, hidden),
        )?;
        let embedding_projection = blob.linear_exact(
            "language_model.embedding_projection.weight",
            &shape2(embedding_dim, hidden),
        )?;
        let final_norm_weight = blob.tensor_exact("language_model.norm.weight", &[hidden])?;
        let ple_projection_weight = blob.linear_exact(
            "language_model.ple.per_layer_model_projection.weight",
            &shape2(ple_dim, hidden),
        )?;
        let ple_projection_norm_weight = blob.tensor_exact(
            "language_model.ple.per_layer_projection_norm.weight",
            &[per_layer_input],
        )?;

        let mut sliding_head_dim = None;
        let mut full_head_dim = None;
        let mut layer_weights = Vec::with_capacity(num_layers);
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
            let expected_slot = match kind {
                LayerKind::Sliding => &mut sliding_head_dim,
                LayerKind::Full => &mut full_head_dim,
            };
            match expected_slot {
                Some(previous) if *previous != head_dim => {
                    return Err(Error::new(format!(
                        "EmbeddingGemma 2 head_dim varies within layer type at layer {index}"
                    )));
                }
                None => *expected_slot = Some(head_dim),
                _ => {}
            }
            let q_dim = q_heads * head_dim;
            let kv_dim = kv_heads * head_dim;
            let prefix = format!("language_model.layers.{index}");
            let name = |suffix: &str| format!("{prefix}.{suffix}");
            let layer_scalar = blob.tensor_exact(&name("layer_scalar"), &[1])?[0];
            layer_weights.push(LayerWeights {
                input_layernorm_weight: blob
                    .tensor_exact(&name("input_layernorm.weight"), &[hidden])?,
                post_attention_layernorm_weight: blob
                    .tensor_exact(&name("post_attention_layernorm.weight"), &[hidden])?,
                pre_feedforward_layernorm_weight: blob
                    .tensor_exact(&name("pre_feedforward_layernorm.weight"), &[hidden])?,
                post_feedforward_layernorm_weight: blob
                    .tensor_exact(&name("post_feedforward_layernorm.weight"), &[hidden])?,
                attention: AttentionWeights {
                    kind,
                    head_dim,
                    kv_heads,
                    q_weight: blob
                        .linear_exact(&name("self_attn.q_proj.weight"), &shape2(q_dim, hidden))?,
                    k_weight: blob
                        .linear_exact(&name("self_attn.k_proj.weight"), &shape2(kv_dim, hidden))?,
                    v_weight: blob
                        .linear_exact(&name("self_attn.v_proj.weight"), &shape2(kv_dim, hidden))?,
                    o_weight: blob
                        .linear_exact(&name("self_attn.o_proj.weight"), &shape2(hidden, q_dim))?,
                    q_norm_weight: blob
                        .tensor_exact(&name("self_attn.q_norm.weight"), &[head_dim])?,
                    k_norm_weight: blob
                        .tensor_exact(&name("self_attn.k_norm.weight"), &[head_dim])?,
                },
                gate_proj_weight: blob
                    .linear_exact(&name("mlp.gate_proj.weight"), &shape2(intermediate, hidden))?,
                up_proj_weight: blob
                    .linear_exact(&name("mlp.up_proj.weight"), &shape2(intermediate, hidden))?,
                down_proj_weight: blob
                    .linear_exact(&name("mlp.down_proj.weight"), &shape2(hidden, intermediate))?,
                ple_input_gate_weight: blob.linear_exact(
                    &name("ple_block.per_layer_input_gate.weight"),
                    &shape2(per_layer_input, hidden),
                )?,
                ple_projection_weight: blob.linear_exact(
                    &name("ple_block.per_layer_projection.weight"),
                    &shape2(hidden, per_layer_input),
                )?,
                ple_post_norm_weight: blob.tensor_exact(
                    &name("ple_block.post_per_layer_input_norm.weight"),
                    &[hidden],
                )?,
                layer_scalar,
            });
        }

        Ok(Self {
            config,
            token_embedding,
            embedding_projection,
            final_norm_weight,
            ple_projection_weight,
            ple_projection_norm_weight,
            layers: layer_weights,
            int8_attention: blob.is_w8a8_quantized() && avx512_vnni_supported(),
        })
    }

    pub fn config(&self) -> &EmbeddingGemma2TextConfig {
        &self.config
    }

    /// Raw (unnormalized) pooled 768-d text embeddings `[batch, embedding_dim]` for padded batches.
    pub fn encode_ids(
        &self,
        token_ids: &[u32],
        attention_mask: &[u8],
        batch: usize,
        seq_len: usize,
    ) -> Result<Vec<f32>> {
        self.encode_ids_with_trace(token_ids, attention_mask, batch, seq_len, |_, _, _| Ok(()))
    }

    /// Encode a padded batch and report intermediate tensors. Trace names match the R0 golden fixtures:
    /// `text_embeddings_scaled`, `text_ple`, `text_layer_00..`, `text_final_norm`, `text_projected`,
    /// `projected_tokens` and `final_raw`.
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

    /// Padded-batch forward with optional image soft tokens replacing positions whose token id is
    /// `config.image_token_id`.
    pub fn encode_ids_with_images(
        &self,
        token_ids: &[u32],
        attention_mask: &[u8],
        batch: usize,
        seq_len: usize,
        image_embeddings: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        self.encode_ids_with_images_and_trace(
            token_ids,
            attention_mask,
            batch,
            seq_len,
            image_embeddings,
            |_, _, _| Ok(()),
        )
    }

    /// Padded-batch forward with image soft tokens and trace output.
    pub fn encode_ids_with_images_and_trace<F>(
        &self,
        token_ids: &[u32],
        attention_mask: &[u8],
        batch: usize,
        seq_len: usize,
        image_embeddings: Option<&[f32]>,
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
        let mut positions = Vec::with_capacity(batch * seq_len);
        for _ in 0..batch {
            positions.extend(0..seq_len);
        }
        let ranges: Vec<(usize, usize)> = (0..batch)
            .map(|b| (b * seq_len, (b + 1) * seq_len))
            .collect();
        self.forward_impl(
            token_ids,
            &positions,
            &ranges,
            Some(attention_mask),
            Some((batch, seq_len)),
            image_embeddings,
            &mut trace,
        )
    }

    /// Raw pooled embeddings `[num_sequences, embedding_dim]` for varlen-packed sequences (`cu_seqlens` is
    /// `[0, len_0, len_0 + len_1, ...]`). Linear layers run on packed tokens without padding.
    pub fn encode_packed(&self, token_ids: &[u32], cu_seqlens: &[usize]) -> Result<Vec<f32>> {
        self.encode_packed_with_images(token_ids, cu_seqlens, None)
    }

    /// Packed-batch forward with optional image soft tokens.
    pub fn encode_packed_with_images(
        &self,
        token_ids: &[u32],
        cu_seqlens: &[usize],
        image_embeddings: Option<&[f32]>,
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
        if cursor != token_ids.len() {
            return Err(Error::new("packed cu_seqlens does not cover all tokens"));
        }
        self.forward_impl(
            token_ids,
            &positions,
            &ranges,
            None,
            None,
            image_embeddings,
            &mut |_, _, _| Ok(()),
        )
    }

    #[allow(clippy::too_many_lines)]
    fn forward_impl<F>(
        &self,
        token_ids: &[u32],
        positions: &[usize],
        sequence_ranges: &[(usize, usize)],
        key_valid: Option<&[u8]>,
        trace_layout: Option<(usize, usize)>,
        image_embeddings: Option<&[f32]>,
        trace: &mut F,
    ) -> Result<Vec<f32>>
    where
        F: FnMut(&str, &[f32], &[usize]) -> Result<()>,
    {
        let cfg = &self.config;
        let total = token_ids.len();
        if total == 0 || positions.len() != total {
            return Err(Error::new(
                "packed batch is empty or positions length mismatches tokens",
            ));
        }
        if let Some(mask) = key_valid {
            if mask.len() != total || mask.iter().any(|&value| value > 1) {
                return Err(Error::new(
                    "attention_mask must match token count and contain 0/1 values",
                ));
            }
        }
        let mut cursor = 0usize;
        let mut max_seq_len = 0usize;
        for &(start, end) in sequence_ranges {
            if start != cursor || end <= start || end > total {
                return Err(Error::new(format!(
                    "invalid sequence range {start}..{end} after {cursor}"
                )));
            }
            max_seq_len = max_seq_len.max(end - start);
            cursor = end;
        }
        if sequence_ranges.is_empty() || cursor != total {
            return Err(Error::new("sequence ranges must cover every packed token"));
        }
        if max_seq_len > cfg.max_length {
            return Err(Error::new(format!(
                "input sequence has {max_seq_len} tokens, exceeding EmbeddingGemma 2 context limit {}",
                cfg.max_length
            )));
        }
        if let Some((trace_batch, trace_seq)) = trace_layout {
            if trace_batch * trace_seq != total {
                return Err(Error::new("trace layout does not match packed token count"));
            }
        }

        let hidden = cfg.hidden_size;
        let layers = cfg.num_hidden_layers;
        let intermediate = cfg.intermediate_size;
        let per = cfg.hidden_size_per_layer_input;
        let ple_dim = layers * per;
        let embedding_dim = cfg.embedding_dim;
        let q_heads = cfg.num_attention_heads;
        let eps = cfg.rms_norm_eps;

        let embed_scale = (hidden as f32).sqrt();
        let mut x = ScratchVec::zeroed(total * hidden);
        let mut image_token_positions = Vec::new();
        for token_index in 0..total {
            let token_id = token_ids[token_index];
            let is_image = token_id == cfg.image_token_id;
            let token = if is_image {
                image_token_positions.push(token_index);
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
            let source = &self.token_embedding[token * hidden..(token + 1) * hidden];
            let destination = &mut x[token_index * hidden..(token_index + 1) * hidden];
            for d in 0..hidden {
                destination[d] = source[d] * embed_scale;
            }
        }
        if let Some((trace_batch, trace_seq)) = trace_layout {
            trace(
                "text_embeddings_scaled",
                &x,
                &[trace_batch, trace_seq, hidden],
            )?;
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
                for (slot, &token_index) in image_token_positions.iter().enumerate() {
                    x[token_index * hidden..(token_index + 1) * hidden]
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

        // Projection-only PLE: one projection from scaled token embeddings, split per layer and RMS-normalized.
        let mut ple = ScratchVec::zeroed(total * ple_dim);
        linear(
            &x,
            total,
            hidden,
            ple_dim,
            self.ple_projection_weight,
            None,
            &mut ple,
        );
        let ple_scale = (hidden as f32).powf(-0.5);
        for value in ple.iter_mut() {
            *value *= ple_scale;
        }
        rms_norm_in_place(
            &mut ple,
            total * layers,
            per,
            Some(self.ple_projection_norm_weight),
            eps,
        );
        if let Some((trace_batch, trace_seq)) = trace_layout {
            trace("text_ple", &ple, &[trace_batch, trace_seq, layers, per])?;
        }

        let sliding_rope = self
            .layers
            .iter()
            .find(|layer| layer.attention.kind == LayerKind::Sliding)
            .map(|layer| {
                build_rope_table(
                    max_seq_len,
                    layer.attention.head_dim,
                    cfg.sliding_rope_theta,
                )
            });
        let full_rope = self
            .layers
            .iter()
            .find(|layer| layer.attention.kind == LayerKind::Full)
            .map(|layer| {
                build_rope_table(max_seq_len, layer.attention.head_dim, cfg.full_rope_theta)
            });

        let max_q_dim = self
            .layers
            .iter()
            .map(|layer| q_heads * layer.attention.head_dim)
            .max()
            .unwrap_or(0);
        let max_kv_dim = self
            .layers
            .iter()
            .map(|layer| layer.attention.kv_heads * layer.attention.head_dim)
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
        const QUERY_BLOCK: usize = 32;
        let mut attention_jobs: Vec<TextAttentionJob> = Vec::new();
        let mut attention_job_out = ScratchVec::zeroed(0);
        let mut packed_k_u8 = Vec::new();
        let mut packed_k_scales = Vec::new();
        let mut seq_base_panels = Vec::with_capacity(sequence_ranges.len());
        let mut packed_v_i8 = Vec::new();
        let mut packed_v_scales = Vec::new();
        let mut seq_base_v_blocks = Vec::with_capacity(sequence_ranges.len());

        let int8_attention = self.int8_attention;
        for (layer_index, layer) in self.layers.iter().enumerate() {
            let attention = &layer.attention;
            let head_dim = attention.head_dim;
            let kv_heads = attention.kv_heads;
            let q_dim = q_heads * head_dim;
            let kv_dim = kv_heads * head_dim;
            let group_size = q_heads / kv_heads;

            for token in 0..total {
                let src_start = (token * layers + layer_index) * per;
                let dst_start = token * per;
                ple_layer[dst_start..dst_start + per]
                    .copy_from_slice(&ple[src_start..src_start + per]);
            }

            rms_norm(
                &x,
                total,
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
                    out: &mut q[..total * q_dim],
                },
                LinearPart {
                    out_dim: kv_dim,
                    weight: attention.k_weight,
                    bias: None,
                    out: &mut k[..total * kv_dim],
                },
                LinearPart {
                    out_dim: kv_dim,
                    weight: attention.v_weight,
                    bias: None,
                    out: &mut v[..total * kv_dim],
                },
            ];
            linear_fused(&normed, total, hidden, &mut projections);
            rms_norm_in_place(
                &mut q[..total * q_dim],
                total * q_heads,
                head_dim,
                Some(attention.q_norm_weight),
                eps,
            );
            rms_norm_in_place(
                &mut k[..total * kv_dim],
                total * kv_heads,
                head_dim,
                Some(attention.k_norm_weight),
                eps,
            );
            rms_norm_in_place(
                &mut v[..total * kv_dim],
                total * kv_heads,
                head_dim,
                None,
                eps,
            );

            let rope = match attention.kind {
                LayerKind::Sliding => sliding_rope.as_ref().expect("sliding RoPE table"),
                LayerKind::Full => full_rope.as_ref().expect("full RoPE table"),
            };
            apply_rope(&mut q[..total * q_dim], positions, q_heads, head_dim, rope);
            apply_rope(
                &mut k[..total * kv_dim],
                positions,
                kv_heads,
                head_dim,
                rope,
            );

            if int8_attention {
                seq_base_panels.clear();
                let mut total_panels = 0usize;
                for &(start, end) in sequence_ranges {
                    seq_base_panels.push(total_panels);
                    let row_len = end - start;
                    let panels = attention_key_panels(row_len);
                    total_panels += panels * kv_heads;
                }
                let panel_bytes = head_dim * 16;
                packed_k_u8.resize(total_panels * panel_bytes, 128);
                packed_k_scales.resize(total_panels, 0.0);
                let mut panel_cursor = 0usize;
                for &(start, end) in sequence_ranges {
                    let row_len = end - start;
                    let panels = attention_key_panels(row_len);
                    let seq_k = &k[start * kv_dim..end * kv_dim];
                    let valid = key_valid.map(|mask| &mask[start..end]);
                    for kv_head in 0..kv_heads {
                        let data_start = panel_cursor * panel_bytes;
                        let data_end = data_start + panels * panel_bytes;
                        pack_attention_keys_u8(
                            seq_k,
                            kv_dim,
                            kv_head * head_dim,
                            head_dim,
                            row_len,
                            valid,
                            panels,
                            &mut packed_k_u8[data_start..data_end],
                            &mut packed_k_scales[panel_cursor..panel_cursor + panels],
                            true,
                        );
                        panel_cursor += panels;
                    }
                }
                debug_assert_eq!(seq_base_panels.len(), sequence_ranges.len());

                let padded_head_dim = head_dim.next_multiple_of(16);
                let v_block_bytes = 32 * padded_head_dim;
                seq_base_v_blocks.clear();
                let mut total_v_blocks = 0usize;
                for &(start, end) in sequence_ranges {
                    seq_base_v_blocks.push(total_v_blocks);
                    let row_len = end - start;
                    let blocks = attention_value_blocks(row_len);
                    total_v_blocks += blocks * kv_heads;
                }
                packed_v_i8.resize(total_v_blocks * v_block_bytes, 0);
                packed_v_scales.resize(total_v_blocks * padded_head_dim, 0.0);
                let mut v_block_cursor = 0usize;
                for &(start, end) in sequence_ranges {
                    let row_len = end - start;
                    let blocks = attention_value_blocks(row_len);
                    let seq_v = &v[start * kv_dim..end * kv_dim];
                    let valid = key_valid.map(|mask| &mask[start..end]);
                    for kv_head in 0..kv_heads {
                        let data_start = v_block_cursor * v_block_bytes;
                        let data_end = data_start + blocks * v_block_bytes;
                        let scale_start = v_block_cursor * padded_head_dim;
                        let scale_end = scale_start + blocks * padded_head_dim;
                        pack_attention_values_i8(
                            seq_v,
                            kv_dim,
                            kv_head * head_dim,
                            head_dim,
                            row_len,
                            valid,
                            blocks,
                            &mut packed_v_i8[data_start..data_end],
                            &mut packed_v_scales[scale_start..scale_end],
                            true,
                        );
                        v_block_cursor += blocks;
                    }
                }
            }

            attention_jobs.clear();
            for (seq_index, &(start, end)) in sequence_ranges.iter().enumerate() {
                let row_len = end - start;
                let sequence_positions = &positions[start..end];
                let mut qb = 0usize;
                while qb < row_len {
                    let qcount = (row_len - qb).min(QUERY_BLOCK);
                    let (mut key_lo, key_hi) = match attention.kind {
                        LayerKind::Full => (0usize, row_len),
                        LayerKind::Sliding => {
                            let min_pos = sequence_positions[qb];
                            let max_pos = sequence_positions[qb + qcount - 1];
                            let lower = min_pos.saturating_sub(cfg.sliding_window);
                            let upper = max_pos.saturating_add(cfg.sliding_window);
                            let lo = sequence_positions.partition_point(|&pos| pos < lower);
                            let hi = sequence_positions.partition_point(|&pos| pos <= upper);
                            (lo, hi.max(lo))
                        }
                    };
                    if int8_attention {
                        key_lo = (key_lo / 32) * 32;
                    }
                    for head in 0..q_heads {
                        attention_jobs.push(TextAttentionJob {
                            head,
                            start,
                            end,
                            seq_index,
                            qb,
                            qcount,
                            key_lo,
                            key_hi,
                        });
                    }
                    qb += qcount;
                }
            }
            let block_elems = QUERY_BLOCK * head_dim;
            attention_job_out.resize_zeroed(attention_jobs.len() * block_elems);
            let process_job = |job: &TextAttentionJob, out: &mut [f32]| {
                if job.key_hi == job.key_lo {
                    out[..job.qcount * head_dim].fill(0.0);
                    return;
                }
                let kv_head_offset = (job.head / group_size) * head_dim;
                let q_head_offset = job.head * head_dim;
                with_attention_workspace(|workspace| {
                    let scratch_len = attention_scratch_len(QUERY_BLOCK, head_dim);
                    if workspace.scratch.len() < scratch_len {
                        workspace.scratch.resize(scratch_len, 0.0);
                    }
                    let scratch = &mut workspace.scratch[..scratch_len];
                    let q_start = (job.start + job.qb) * q_dim;
                    let k_start = (job.start + job.key_lo) * kv_dim;
                    let v_start = (job.start + job.key_lo) * kv_dim;
                    let sequence_positions = &positions[job.start..job.end];
                    let sliding = attention.kind == LayerKind::Sliding;
                    let mask = AttentionMask {
                        valid: key_valid
                            .map(|mask| &mask[job.start + job.key_lo..job.start + job.key_hi]),
                        q_positions: sliding
                            .then_some(&sequence_positions[job.qb..job.qb + job.qcount]),
                        k_positions: sliding.then_some(&sequence_positions[job.key_lo..job.key_hi]),
                        window: sliding.then_some(cfg.sliding_window),
                        int8_qk: int8_attention,
                    };
                    if int8_attention {
                        let kv_head = job.head / group_size;
                        let seq_panels = attention_key_panels(job.end - job.start);
                        let panel_bytes = head_dim * 16;
                        let panel_start =
                            seq_base_panels[job.seq_index] + kv_head * seq_panels + job.key_lo / 16;
                        let needed_panels = attention_key_panels(job.key_hi - job.key_lo);
                        let data_start = panel_start * panel_bytes;
                        let data_end = data_start + needed_panels * panel_bytes;
                        let int8_keys = Int8PackedKeys {
                            data: &packed_k_u8[data_start..data_end],
                            scales: &packed_k_scales[panel_start..panel_start + needed_panels],
                            panels: needed_panels,
                        };
                        let padded_head_dim = head_dim.next_multiple_of(16);
                        let v_block_bytes = 32 * padded_head_dim;
                        let seq_v_blocks = attention_value_blocks(job.end - job.start);
                        let v_block_start = seq_base_v_blocks[job.seq_index]
                            + kv_head * seq_v_blocks
                            + job.key_lo / 32;
                        let needed_v_blocks = attention_value_blocks(job.key_hi - job.key_lo);
                        let v_data_start = v_block_start * v_block_bytes;
                        let v_data_end = v_data_start + needed_v_blocks * v_block_bytes;
                        let v_scale_start = v_block_start * padded_head_dim;
                        let v_scale_end = v_scale_start + needed_v_blocks * padded_head_dim;
                        let int8_values = Int8PackedValues {
                            data: &packed_v_i8[v_data_start..v_data_end],
                            scales: &packed_v_scales[v_scale_start..v_scale_end],
                            padded_head_dim,
                            blocks: needed_v_blocks,
                        };
                        attention_online_packed(
                            &q[q_start..job.end * q_dim],
                            q_dim,
                            q_head_offset,
                            &k[k_start..(job.start + job.key_hi) * kv_dim],
                            kv_dim,
                            kv_head_offset,
                            PrepackedKeys::Int8(int8_keys),
                            Some(int8_values),
                            &v[v_start..(job.start + job.key_hi) * kv_dim],
                            kv_dim,
                            kv_head_offset,
                            head_dim,
                            job.qcount,
                            job.key_hi - job.key_lo,
                            1.0,
                            mask,
                            out,
                            head_dim,
                            0,
                            scratch,
                            &mut workspace.int8,
                        );
                    } else {
                        attention_online(
                            &q[q_start..job.end * q_dim],
                            q_dim,
                            q_head_offset,
                            &k[k_start..(job.start + job.key_hi) * kv_dim],
                            kv_dim,
                            kv_head_offset,
                            &v[v_start..(job.start + job.key_hi) * kv_dim],
                            kv_dim,
                            kv_head_offset,
                            head_dim,
                            job.qcount,
                            job.key_hi - job.key_lo,
                            1.0,
                            mask,
                            out,
                            head_dim,
                            0,
                            scratch,
                            &mut workspace.int8,
                        );
                    }
                });
            };
            if crate::runtime::threads() > 1 && total >= 32 && attention_jobs.len() > 1 {
                crate::runtime::install(|| {
                    attention_jobs
                        .par_iter()
                        .zip(attention_job_out.par_chunks_mut(block_elems))
                        .for_each(|(job, out)| process_job(job, out));
                });
            } else {
                for (job, out) in attention_jobs
                    .iter()
                    .zip(attention_job_out.chunks_exact_mut(block_elems))
                {
                    process_job(job, out);
                }
            }
            for (job_index, job) in attention_jobs.iter().enumerate() {
                let chunk =
                    &attention_job_out[job_index * block_elems..(job_index + 1) * block_elems];
                for row in 0..job.qcount {
                    let dst_token = job.start + job.qb + row;
                    let dst_start = dst_token * q_dim + job.head * head_dim;
                    let src_start = row * head_dim;
                    attn_out[dst_start..dst_start + head_dim]
                        .copy_from_slice(&chunk[src_start..src_start + head_dim]);
                }
            }

            linear(
                &attn_out[..total * q_dim],
                total,
                q_dim,
                hidden,
                attention.o_weight,
                None,
                &mut proj_out,
            );
            rms_norm_add_into(
                &proj_out,
                total,
                hidden,
                Some(layer.post_attention_layernorm_weight),
                eps,
                &mut x,
            );

            rms_norm(
                &x,
                total,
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
            linear_fused(&normed, total, hidden, &mut mlp_projections);
            gelu_mul_in_place(&mut mlp_gate, &mlp_up);
            linear(
                &mlp_gate,
                total,
                intermediate,
                hidden,
                layer.down_proj_weight,
                None,
                &mut proj_out,
            );
            rms_norm_add_into(
                &proj_out,
                total,
                hidden,
                Some(layer.post_feedforward_layernorm_weight),
                eps,
                &mut x,
            );

            linear(
                &x,
                total,
                hidden,
                per,
                layer.ple_input_gate_weight,
                None,
                &mut ple_gate,
            );
            gelu_mul_in_place(&mut ple_gate, &ple_layer);
            linear(
                &ple_gate,
                total,
                per,
                hidden,
                layer.ple_projection_weight,
                None,
                &mut proj_out,
            );
            rms_norm_add_scaled_into(
                &proj_out,
                total,
                hidden,
                Some(layer.ple_post_norm_weight),
                eps,
                &mut x,
                layer.layer_scalar,
            );
            if let Some((trace_batch, trace_seq)) = trace_layout {
                trace(
                    &format!("text_layer_{layer_index:02}"),
                    &x,
                    &[trace_batch, trace_seq, hidden],
                )?;
            }
        }

        rms_norm(
            &x,
            total,
            hidden,
            Some(self.final_norm_weight),
            eps,
            &mut normed,
        );
        if let Some((trace_batch, trace_seq)) = trace_layout {
            trace(
                "text_final_norm",
                &normed,
                &[trace_batch, trace_seq, hidden],
            )?;
        }
        let mut projected = ScratchVec::zeroed(total * embedding_dim);
        linear(
            &normed,
            total,
            hidden,
            embedding_dim,
            self.embedding_projection,
            None,
            &mut projected,
        );
        if let Some((trace_batch, trace_seq)) = trace_layout {
            trace(
                "text_projected",
                &projected,
                &[trace_batch, trace_seq, embedding_dim],
            )?;
            trace(
                "projected_tokens",
                &projected,
                &[trace_batch, trace_seq, embedding_dim],
            )?;
        }

        let sequences = sequence_ranges.len();
        let mut pooled = vec![0.0f32; sequences * embedding_dim];
        for (sequence_index, &(start, end)) in sequence_ranges.iter().enumerate() {
            let mut count = 0usize;
            for token_index in start..end {
                let valid = key_valid.map_or(true, |mask| mask[token_index] != 0);
                if !valid {
                    continue;
                }
                count += 1;
                let source_start = token_index * embedding_dim;
                let destination_start = sequence_index * embedding_dim;
                for d in 0..embedding_dim {
                    pooled[destination_start + d] += projected[source_start + d];
                }
            }
            if count == 0 {
                return Err(Error::new(format!(
                    "sequence {sequence_index} has no valid tokens"
                )));
            }
            let inv_count = 1.0 / count as f32;
            for d in 0..embedding_dim {
                pooled[sequence_index * embedding_dim + d] *= inv_count;
            }
        }
        if let Some((_trace_batch, _trace_seq)) = trace_layout {
            trace("final_raw", &pooled, &[sequences, embedding_dim])?;
        }
        Ok(pooled)
    }
}
