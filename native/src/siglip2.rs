//! SigLIP2 NaFlex text tower and shared SigLIP2 Transformer encoder block (reused by the vision tower).

use crate::arena::ScratchVec;
use crate::error::{Error, Result};
use crate::model_dir::{LinearSpan, ModelDir, TensorSpan};
use crate::ops::{
    BatchAttentionScratch, LinearPart, add_in_place, bidirectional_batch_attention,
    gelu_tanh_in_place, layer_norm, linear, linear_fused,
};
use crate::simd::validate_model_isa;
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct Siglip2TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub max_position_embeddings: usize,
    pub projection_size: usize,
    pub layer_norm_eps: f32,
    pub hidden_act: String,
}

#[derive(Clone, Copy)]
pub(crate) struct Siglip2EncoderLayer {
    pub ln1_weight: TensorSpan,
    pub ln1_bias: TensorSpan,
    pub q_weight: LinearSpan,
    pub q_bias: TensorSpan,
    pub k_weight: LinearSpan,
    pub k_bias: TensorSpan,
    pub v_weight: LinearSpan,
    pub v_bias: TensorSpan,
    pub out_weight: LinearSpan,
    pub out_bias: TensorSpan,
    pub ln2_weight: TensorSpan,
    pub ln2_bias: TensorSpan,
    pub fc1_weight: LinearSpan,
    pub fc1_bias: TensorSpan,
    pub fc2_weight: LinearSpan,
    pub fc2_bias: TensorSpan,
}

pub(crate) fn load_siglip2_encoder_layers(
    dir: &ModelDir,
    tower_prefix: &str,
    num_layers: usize,
    hidden: usize,
    mlp: usize,
) -> Result<Vec<Siglip2EncoderLayer>> {
    let mut layers = Vec::with_capacity(num_layers);
    for index in 0..num_layers {
        let prefix = format!("{tower_prefix}.encoder.layers.{index}");
        let name = |suffix: &str| format!("{prefix}.{suffix}");
        layers.push(Siglip2EncoderLayer {
            ln1_weight: dir.f32_span(&name("layer_norm1.weight"), &[hidden])?,
            ln1_bias: dir.f32_span(&name("layer_norm1.bias"), &[hidden])?,
            q_weight: dir.linear_span(&name("self_attn.q_proj.weight"), hidden, hidden)?,
            q_bias: dir.f32_span(&name("self_attn.q_proj.bias"), &[hidden])?,
            k_weight: dir.linear_span(&name("self_attn.k_proj.weight"), hidden, hidden)?,
            k_bias: dir.f32_span(&name("self_attn.k_proj.bias"), &[hidden])?,
            v_weight: dir.linear_span(&name("self_attn.v_proj.weight"), hidden, hidden)?,
            v_bias: dir.f32_span(&name("self_attn.v_proj.bias"), &[hidden])?,
            out_weight: dir.linear_span(&name("self_attn.out_proj.weight"), hidden, hidden)?,
            out_bias: dir.f32_span(&name("self_attn.out_proj.bias"), &[hidden])?,
            ln2_weight: dir.f32_span(&name("layer_norm2.weight"), &[hidden])?,
            ln2_bias: dir.f32_span(&name("layer_norm2.bias"), &[hidden])?,
            fc1_weight: dir.linear_span(&name("mlp.fc1.weight"), mlp, hidden)?,
            fc1_bias: dir.f32_span(&name("mlp.fc1.bias"), &[mlp])?,
            fc2_weight: dir.linear_span(&name("mlp.fc2.weight"), hidden, mlp)?,
            fc2_bias: dir.f32_span(&name("mlp.fc2.bias"), &[hidden])?,
        });
    }
    Ok(layers)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_siglip2_encoder_layers<F>(
    dir: &ModelDir,
    layers: &[Siglip2EncoderLayer],
    x: &mut [f32],
    batch: usize,
    seq_len: usize,
    hidden: usize,
    mlp: usize,
    heads: usize,
    eps: f32,
    valid_mask: Option<&[u8]>,
    int8_attention: bool,
    trace_prefix: &str,
    trace: &mut F,
) -> Result<()>
where
    F: FnMut(&str, &[f32], &[usize]) -> Result<()>,
{
    let m = batch * seq_len;
    let head_dim = hidden / heads;
    let attn_scale = 1.0f32 / (head_dim as f32).sqrt();
    let token_shape = [batch, seq_len, hidden];

    let mut normed = ScratchVec::zeroed(m * hidden);
    let mut q = ScratchVec::zeroed(m * hidden);
    let mut k = ScratchVec::zeroed(m * hidden);
    let mut v = ScratchVec::zeroed(m * hidden);
    let mut attn = ScratchVec::zeroed(m * hidden);
    let mut proj = ScratchVec::zeroed(m * hidden);
    let mut mlp_hidden = ScratchVec::zeroed(m * mlp);
    let mut attn_scratch = BatchAttentionScratch::default();

    for (index, layer) in layers.iter().enumerate() {
        crate::runtime::check_aborted()?;
        layer_norm(
            x,
            m,
            hidden,
            dir.f32_slice(layer.ln1_weight),
            dir.f32_slice(layer.ln1_bias),
            eps,
            &mut normed,
        );
        let mut qkv = [
            LinearPart {
                out_dim: hidden,
                weight: dir.linear_weight(layer.q_weight),
                bias: Some(dir.f32_slice(layer.q_bias)),
                out: &mut q,
            },
            LinearPart {
                out_dim: hidden,
                weight: dir.linear_weight(layer.k_weight),
                bias: Some(dir.f32_slice(layer.k_bias)),
                out: &mut k,
            },
            LinearPart {
                out_dim: hidden,
                weight: dir.linear_weight(layer.v_weight),
                bias: Some(dir.f32_slice(layer.v_bias)),
                out: &mut v,
            },
        ];
        linear_fused(&normed, m, hidden, &mut qkv);
        bidirectional_batch_attention(
            &q,
            &k,
            &v,
            batch,
            seq_len,
            heads,
            head_dim,
            attn_scale,
            valid_mask,
            int8_attention,
            &mut attn_scratch,
            &mut attn,
        );
        linear(
            &attn,
            m,
            hidden,
            hidden,
            dir.linear_weight(layer.out_weight),
            Some(dir.f32_slice(layer.out_bias)),
            &mut proj,
        );
        add_in_place(&mut x[..m * hidden], &proj);

        layer_norm(
            x,
            m,
            hidden,
            dir.f32_slice(layer.ln2_weight),
            dir.f32_slice(layer.ln2_bias),
            eps,
            &mut normed,
        );
        linear(
            &normed,
            m,
            hidden,
            mlp,
            dir.linear_weight(layer.fc1_weight),
            Some(dir.f32_slice(layer.fc1_bias)),
            &mut mlp_hidden,
        );
        gelu_tanh_in_place(&mut mlp_hidden);
        linear(
            &mlp_hidden,
            m,
            mlp,
            hidden,
            dir.linear_weight(layer.fc2_weight),
            Some(dir.f32_slice(layer.fc2_bias)),
            &mut proj,
        );
        add_in_place(&mut x[..m * hidden], &proj);
        trace(&format!("{trace_prefix}_{index:02}"), x, &token_shape)?;
    }
    Ok(())
}

/// Pre-validated SigLIP2 NaFlex text tower sharing its backing [`ModelDir`].
#[derive(Clone)]
pub struct Siglip2TextModel {
    dir: ModelDir,
    config: Siglip2TextConfig,
    token_embedding: TensorSpan,
    position_embedding: TensorSpan,
    layers: Vec<Siglip2EncoderLayer>,
    final_norm_weight: TensorSpan,
    final_norm_bias: TensorSpan,
    head_weight: LinearSpan,
    head_bias: TensorSpan,
    logit_scale: f32,
    logit_bias: f32,
    int8_attention: bool,
}

impl Siglip2TextModel {
    pub fn from_dir(dir: &ModelDir) -> Result<Self> {
        validate_model_isa(dir.is_w8a8_quantized())?;
        let metadata = dir.metadata();
        let config_value = match metadata.model.as_str() {
            "siglip2_text" => metadata.config.clone(),
            "siglip2" => metadata
                .config
                .get("text")
                .cloned()
                .ok_or_else(|| Error::new("SigLIP2 full config is missing `text`"))?,
            other => {
                return Err(Error::new(format!(
                    "model {other:?} is not siglip2_text or siglip2"
                )));
            }
        };
        let config: Siglip2TextConfig = serde_json::from_value(config_value)?;
        if config.max_position_embeddings == 0 || config.num_hidden_layers == 0 {
            return Err(Error::new("invalid SigLIP2 text context or layer count"));
        }
        if config.num_attention_heads == 0 || config.hidden_size % config.num_attention_heads != 0 {
            return Err(Error::new(format!(
                "hidden size {} is not divisible by attention heads {}",
                config.hidden_size, config.num_attention_heads
            )));
        }
        if config.hidden_act != "gelu_pytorch_tanh" {
            return Err(Error::new(format!(
                "unsupported SigLIP2 activation {:?}",
                config.hidden_act
            )));
        }

        let hidden = config.hidden_size;
        let mlp = config.intermediate_size;
        let token_embedding = dir.f32_span(
            "text_model.embeddings.token_embedding.weight",
            &[config.vocab_size, hidden],
        )?;
        let position_embedding = dir.f32_span(
            "text_model.embeddings.position_embedding.weight",
            &[config.max_position_embeddings, hidden],
        )?;
        let layers =
            load_siglip2_encoder_layers(dir, "text_model", config.num_hidden_layers, hidden, mlp)?;
        let final_norm_weight = dir.f32_span("text_model.final_layer_norm.weight", &[hidden])?;
        let final_norm_bias = dir.f32_span("text_model.final_layer_norm.bias", &[hidden])?;
        let head_weight =
            dir.linear_span("text_model.head.weight", config.projection_size, hidden)?;
        let head_bias = dir.f32_span("text_model.head.bias", &[config.projection_size])?;

        let logit_scale = metadata
            .extra
            .get("logit_scale")
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| Error::new("model config is missing extra.logit_scale"))?
            as f32;
        let logit_bias = metadata
            .extra
            .get("logit_bias")
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| Error::new("model config is missing extra.logit_bias"))?
            as f32;

        Ok(Self {
            dir: dir.clone(),
            config,
            token_embedding,
            position_embedding,
            layers,
            final_norm_weight,
            final_norm_bias,
            head_weight,
            head_bias,
            logit_scale,
            logit_bias,
            int8_attention: dir.is_w8a8_quantized(),
        })
    }

    pub fn config(&self) -> &Siglip2TextConfig {
        &self.config
    }

    pub fn logit_scale(&self) -> f32 {
        self.logit_scale
    }

    pub fn logit_bias(&self) -> f32 {
        self.logit_bias
    }

    pub fn encode_ids(&self, token_ids: &[u32], batch: usize) -> Result<Vec<f32>> {
        self.encode_ids_with_trace(token_ids, batch, |_, _, _| Ok(()))
    }

    pub fn encode_ids_with_trace<F>(
        &self,
        token_ids: &[u32],
        batch: usize,
        mut trace: F,
    ) -> Result<Vec<f32>>
    where
        F: FnMut(&str, &[f32], &[usize]) -> Result<()>,
    {
        validate_model_isa(self.int8_attention)?;
        let cfg = &self.config;
        let seq = cfg.max_position_embeddings;
        let hidden = cfg.hidden_size;
        if batch == 0 || token_ids.len() != batch * seq {
            return Err(Error::new(format!(
                "expected token IDs length {} (batch {batch} x context {seq}), got {}",
                batch * seq,
                token_ids.len()
            )));
        }

        let m = batch * seq;
        let tok_table = self.dir.f32_slice(self.token_embedding);
        let pos_table = self.dir.f32_slice(self.position_embedding);
        let mut x = ScratchVec::zeroed(m * hidden);
        for b in 0..batch {
            for pos in 0..seq {
                let token = token_ids[b * seq + pos] as usize;
                if token >= cfg.vocab_size {
                    return Err(Error::new(format!(
                        "token id {token} at batch {b} position {pos} is outside vocab {}",
                        cfg.vocab_size
                    )));
                }
                let token_row = &tok_table[token * hidden..(token + 1) * hidden];
                let pos_row = &pos_table[pos * hidden..(pos + 1) * hidden];
                let dst = &mut x[(b * seq + pos) * hidden..(b * seq + pos + 1) * hidden];
                for d in 0..hidden {
                    dst[d] = token_row[d] + pos_row[d];
                }
            }
        }
        let token_shape = [batch, seq, hidden];
        trace("text_initial_embedding", &x, &token_shape)?;

        run_siglip2_encoder_layers(
            &self.dir,
            &self.layers,
            &mut x,
            batch,
            seq,
            hidden,
            cfg.intermediate_size,
            cfg.num_attention_heads,
            cfg.layer_norm_eps,
            None,
            self.int8_attention,
            "text_layer",
            &mut trace,
        )?;

        let mut normed = ScratchVec::zeroed(m * hidden);
        layer_norm(
            &x,
            m,
            hidden,
            self.dir.f32_slice(self.final_norm_weight),
            self.dir.f32_slice(self.final_norm_bias),
            cfg.layer_norm_eps,
            &mut normed,
        );
        trace("text_final_norm", &normed, &token_shape)?;

        let mut last = ScratchVec::zeroed(batch * hidden);
        for b in 0..batch {
            let start = (b * seq + (seq - 1)) * hidden;
            last[b * hidden..(b + 1) * hidden].copy_from_slice(&normed[start..start + hidden]);
        }
        let mut raw = vec![0.0f32; batch * cfg.projection_size];
        linear(
            &last,
            batch,
            hidden,
            cfg.projection_size,
            self.dir.linear_weight(self.head_weight),
            Some(self.dir.f32_slice(self.head_bias)),
            &mut raw,
        );
        trace("final_raw", &raw, &[batch, cfg.projection_size])?;
        Ok(raw)
    }
}
