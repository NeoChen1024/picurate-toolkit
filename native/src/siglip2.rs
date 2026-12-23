use crate::arena::ScratchVec;
use crate::blob::Blob;
use crate::error::{Error, Result};
use crate::ops::{
    LinearPart, LinearWeight, gelu_tanh_in_place, layer_norm, linear, linear_fused, self_attention,
};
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

struct LayerWeights<'a> {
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

/// The SigLIP2 NaFlex text tower, borrowing its FP32 weights from a packed [`Blob`].
pub struct Siglip2TextModel<'a> {
    config: Siglip2TextConfig,
    token_embedding: &'a [f32],
    position_embedding: &'a [f32],
    layers: Vec<LayerWeights<'a>>,
    final_norm_weight: &'a [f32],
    final_norm_bias: &'a [f32],
    head_weight: LinearWeight<'a>,
    head_bias: &'a [f32],
    logit_scale: f32,
    logit_bias: f32,
}

fn shape2(rows: usize, cols: usize) -> [usize; 2] {
    [rows, cols]
}

impl<'a> Siglip2TextModel<'a> {
    pub fn from_blob(blob: &'a Blob) -> Result<Self> {
        let metadata = blob.metadata();
        let config_value = match metadata.model.as_str() {
            "siglip2_text" => metadata.config.clone(),
            "siglip2" => metadata
                .config
                .get("text")
                .cloned()
                .ok_or_else(|| Error::new("SigLIP2 full config is missing `text`"))?,
            _ => {
                return Err(Error::new(format!(
                    "blob model {:?} is not siglip2_text or siglip2",
                    metadata.model
                )));
            }
        };
        let config: Siglip2TextConfig = serde_json::from_value(config_value)?;
        if config.max_position_embeddings == 0 {
            return Err(Error::new("SigLIP2 text context must be positive"));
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
        if config.num_hidden_layers == 0 {
            return Err(Error::new("SigLIP2 text model has no layers"));
        }

        let hidden = config.hidden_size;
        let mlp = config.intermediate_size;
        let token_embedding = blob.tensor_exact(
            "text_model.embeddings.token_embedding.weight",
            &shape2(config.vocab_size, hidden),
        )?;
        let position_embedding = blob.tensor_exact(
            "text_model.embeddings.position_embedding.weight",
            &shape2(config.max_position_embeddings, hidden),
        )?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for index in 0..config.num_hidden_layers {
            let prefix = format!("text_model.encoder.layers.{index}");
            let name = |suffix: &str| format!("{prefix}.{suffix}");
            layers.push(LayerWeights {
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

        let final_norm_weight =
            blob.tensor_exact("text_model.final_layer_norm.weight", &[hidden])?;
        let final_norm_bias = blob.tensor_exact("text_model.final_layer_norm.bias", &[hidden])?;
        let head_weight = blob.linear_exact(
            "text_model.head.weight",
            &shape2(config.projection_size, hidden),
        )?;
        let head_bias = blob.tensor_exact("text_model.head.bias", &[config.projection_size])?;

        let logit_scale = metadata
            .extra
            .get("logit_scale")
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| Error::new("blob metadata is missing extra.logit_scale"))?
            as f32;
        let logit_bias = metadata
            .extra
            .get("logit_bias")
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| Error::new("blob metadata is missing extra.logit_bias"))?
            as f32;

        Ok(Self {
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

    /// Raw (unnormalized) tower output `[batch, projection_size]` matching the stored image embeddings.
    pub fn encode_ids(&self, token_ids: &[u32], batch: usize) -> Result<Vec<f32>> {
        self.encode_ids_with_trace(token_ids, batch, |_, _, _| Ok(()))
    }

    /// Encode token IDs and call `trace` for the initial embedding, each layer output, final norm and raw output.
    /// Trace shapes are `[batch, context, hidden]` for the token tensors and `[batch, projection]` for `final_raw`.
    pub fn encode_ids_with_trace<F>(
        &self,
        token_ids: &[u32],
        batch: usize,
        mut trace: F,
    ) -> Result<Vec<f32>>
    where
        F: FnMut(&str, &[f32], &[usize]) -> Result<()>,
    {
        let cfg = &self.config;
        let seq = cfg.max_position_embeddings;
        let hidden = cfg.hidden_size;
        let mlp = cfg.intermediate_size;
        if batch == 0 || token_ids.len() != batch * seq {
            return Err(Error::new(format!(
                "expected token IDs length {} (batch {batch} x context {seq}), got {}",
                batch * seq,
                token_ids.len()
            )));
        }

        let m = batch * seq;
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
                let token_row = &self.token_embedding[token * hidden..(token + 1) * hidden];
                let pos_row = &self.position_embedding[pos * hidden..(pos + 1) * hidden];
                let dst = &mut x[(b * seq + pos) * hidden..(b * seq + pos + 1) * hidden];
                for d in 0..hidden {
                    dst[d] = token_row[d] + pos_row[d];
                }
            }
        }
        let token_shape = [batch, seq, hidden];
        trace("text_initial_embedding", &x, &token_shape)?;

        let mut normed = ScratchVec::zeroed(m * hidden);
        let mut q = ScratchVec::zeroed(m * hidden);
        let mut k = ScratchVec::zeroed(m * hidden);
        let mut v = ScratchVec::zeroed(m * hidden);
        let mut attn = ScratchVec::zeroed(m * hidden);
        let mut proj = ScratchVec::zeroed(m * hidden);
        let mut mlp_hidden = ScratchVec::zeroed(m * mlp);

        for (index, layer) in self.layers.iter().enumerate() {
            layer_norm(
                &x,
                m,
                hidden,
                layer.layer_norm1_weight,
                layer.layer_norm1_bias,
                cfg.layer_norm_eps,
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
            self_attention(
                &q,
                &k,
                &v,
                batch,
                seq,
                hidden,
                cfg.num_attention_heads,
                &mut attn,
            );
            linear(
                &attn,
                m,
                hidden,
                hidden,
                layer.out_weight,
                Some(layer.out_bias),
                &mut proj,
            );
            crate::ops::add_in_place(&mut x, &proj);

            layer_norm(
                &x,
                m,
                hidden,
                layer.layer_norm2_weight,
                layer.layer_norm2_bias,
                cfg.layer_norm_eps,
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
            crate::ops::add_in_place(&mut x, &proj);
            trace(&format!("text_layer_{index:02}"), &x, &token_shape)?;
        }

        layer_norm(
            &x,
            m,
            hidden,
            self.final_norm_weight,
            self.final_norm_bias,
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
            self.head_weight,
            Some(self.head_bias),
            &mut raw,
        );
        trace("final_raw", &raw, &[batch, cfg.projection_size])?;
        Ok(raw)
    }
}
