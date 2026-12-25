//! EmbeddingGemma 2 (Gemma 4) Universal Speech Model (USM) Conformer audio tower and
//! multimodal audio projector (`embed_audio`).

use crate::arena::ScratchVec;
use crate::audio::{AudioFrontendConfig, GemmaPreprocessedAudio};
use crate::dispatch_float_isa;
use crate::error::{Error, Result};
use crate::model_dir::{LinearSpan, ModelDir, TensorSpan};
use crate::ops::{
    add_in_place, axpy_scaled, clamp_in_place, clamp_into, dot, glu_rows,
    layer_norm_no_bias_relu_in_place, linear, rms_norm, rms_norm_add_into, rms_norm_in_place,
    silu_in_place,
};
use crate::simd::float::FloatIsa;
use crate::simd::validate_model_isa;
use rayon::prelude::*;
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddingGemma2AudioConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub attention_chunk_size: usize,
    pub attention_context_left: usize,
    pub attention_context_right: usize,
    pub attention_logit_cap: f32,
    pub attention_invalid_logits_value: f32,
    pub conv_kernel_size: usize,
    pub gradient_clipping: f32,
    pub hidden_act: String,
    pub output_proj_dims: usize,
    pub residual_weight: f32,
    pub rms_norm_eps: f32,
    pub subsampling_conv_channels: Vec<usize>,
    #[serde(default = "default_true")]
    pub use_clipped_linears: bool,
    #[serde(default = "default_sampling_rate")]
    pub sampling_rate: u32,
    #[serde(default = "default_feature_size")]
    pub feature_size: usize,
    #[serde(default = "default_fft_length")]
    pub fft_length: usize,
    #[serde(default = "default_frame_length")]
    pub frame_length: usize,
    #[serde(default = "default_hop_length")]
    pub hop_length: usize,
    #[serde(default)]
    pub min_frequency: f64,
    #[serde(default = "default_max_frequency")]
    pub max_frequency: f64,
    #[serde(default = "default_mel_floor")]
    pub mel_floor: f64,
}

fn default_true() -> bool {
    true
}
fn default_sampling_rate() -> u32 {
    16_000
}
fn default_feature_size() -> usize {
    128
}
fn default_fft_length() -> usize {
    512
}
fn default_frame_length() -> usize {
    320
}
fn default_hop_length() -> usize {
    160
}
fn default_max_frequency() -> f64 {
    8000.0
}
fn default_mel_floor() -> f64 {
    0.001
}

impl EmbeddingGemma2AudioConfig {
    pub fn frontend_config(&self) -> AudioFrontendConfig {
        AudioFrontendConfig {
            sampling_rate: self.sampling_rate,
            feature_size: self.feature_size,
            fft_length: self.fft_length,
            frame_length: self.frame_length,
            hop_length: self.hop_length,
            min_frequency: self.min_frequency,
            max_frequency: self.max_frequency,
            mel_floor: self.mel_floor,
            pad_to_multiple_of: crate::audio::GEMMA_AUDIO_PAD_MULTIPLE,
        }
    }
}

#[derive(Clone, Copy)]
struct ClippableLinearSpan {
    weight: LinearSpan,
    input_min: f32,
    input_max: f32,
    output_min: f32,
    output_max: f32,
}

#[derive(Clone, Copy)]
struct FeedForwardSpans {
    pre_norm: TensorSpan,
    post_norm: TensorSpan,
    ffw_1: ClippableLinearSpan,
    ffw_2: ClippableLinearSpan,
}

#[derive(Clone)]
struct AudioLayerSpans {
    ffw1: FeedForwardSpans,
    norm_pre_attn: TensorSpan,
    norm_post_attn: TensorSpan,
    q_proj: ClippableLinearSpan,
    k_proj: ClippableLinearSpan,
    v_proj: ClippableLinearSpan,
    post_proj: ClippableLinearSpan,
    relative_k_proj: LinearSpan,
    /// Precomputed `q_scale * softplus(per_dim_scale[d])` of length `head_dim`.
    q_dim_scale: Vec<f32>,
    lconv_pre_norm: TensorSpan,
    lconv_start: ClippableLinearSpan,
    /// Pre-transposed depthwise conv1d weights in `[kernel_size, hidden_size]` layout for SIMD FMA.
    lconv_dw_t: Vec<f32>,
    lconv_conv_norm: TensorSpan,
    lconv_end: ClippableLinearSpan,
    ffw2: FeedForwardSpans,
    norm_out: TensorSpan,
}

/// Pre-validated EmbeddingGemma 2 audio tower sharing its backing [`ModelDir`].
#[derive(Clone)]
pub struct EmbeddingGemma2AudioModel {
    dir: ModelDir,
    config: EmbeddingGemma2AudioConfig,
    /// `layer0.conv.weight` transposed from `[c0, 1, 3, 3]` into `[3, 3, c0]` for contiguous SIMD accumulation.
    sscp_conv0_t: Vec<f32>,
    sscp_norm0: TensorSpan,
    /// `layer1.conv.weight` transposed from `[c1, c0, 3, 3]` into `[3, 3, c1, c0]` for contiguous 128-wide `dot`.
    sscp_conv1_t: Vec<f32>,
    sscp_norm1: TensorSpan,
    sscp_input_proj: LinearSpan,
    /// Input-independent relative sinusoidal table `[pos_len, hidden_size]`.
    rel_pos_embed: Vec<f32>,
    pos_len: usize,
    layers: Vec<AudioLayerSpans>,
    output_proj_weight: LinearSpan,
    output_proj_bias: TensorSpan,
    embed_projection: LinearSpan,
    embed_output_dim: usize,
    is_quantized: bool,
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

fn load_clippable_linear(
    dir: &ModelDir,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    use_clipped: bool,
) -> Result<ClippableLinearSpan> {
    let weight = dir.linear_span(&format!("{prefix}.linear.weight"), out_dim, in_dim)?;
    let (input_min, input_max, output_min, output_max) = if use_clipped {
        (
            dir.f32_scalar(&format!("{prefix}.input_min"))?,
            dir.f32_scalar(&format!("{prefix}.input_max"))?,
            dir.f32_scalar(&format!("{prefix}.output_min"))?,
            dir.f32_scalar(&format!("{prefix}.output_max"))?,
        )
    } else {
        (
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
        )
    };
    Ok(ClippableLinearSpan {
        weight,
        input_min,
        input_max,
        output_min,
        output_max,
    })
}

fn load_feed_forward(
    dir: &ModelDir,
    prefix: &str,
    hidden: usize,
    use_clipped: bool,
) -> Result<FeedForwardSpans> {
    Ok(FeedForwardSpans {
        pre_norm: dir.f32_span(&format!("{prefix}.pre_layer_norm.weight"), &[hidden])?,
        post_norm: dir.f32_span(&format!("{prefix}.post_layer_norm.weight"), &[hidden])?,
        ffw_1: load_clippable_linear(
            dir,
            &format!("{prefix}.ffw_layer_1"),
            hidden * 4,
            hidden,
            use_clipped,
        )?,
        ffw_2: load_clippable_linear(
            dir,
            &format!("{prefix}.ffw_layer_2"),
            hidden,
            hidden * 4,
            use_clipped,
        )?,
    })
}

fn build_rel_pos_embed(context_size: usize, hidden_size: usize) -> (Vec<f32>, usize) {
    let pos_len = context_size / 2 + 1;
    let num_timescales = hidden_size / 2;
    let log_inc = (10000.0_f64).ln() / ((num_timescales.saturating_sub(1)).max(1) as f64);
    let inv_timescales: Vec<f32> = (0..num_timescales)
        .map(|k| ((k as f32) * -(log_inc as f32)).exp())
        .collect();
    let mut table = vec![0.0f32; pos_len * hidden_size];
    for p in 0..pos_len {
        let pos = ((context_size / 2) - p) as f32;
        let row = &mut table[p * hidden_size..(p + 1) * hidden_size];
        for (k, &inv) in inv_timescales.iter().enumerate() {
            let angle = pos * inv;
            row[k] = angle.sin();
            row[num_timescales + k] = angle.cos();
        }
    }
    (table, pos_len)
}

#[allow(clippy::too_many_arguments)]
fn run_clippable_linear(
    dir: &ModelDir,
    span: &ClippableLinearSpan,
    x: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    clamp_buf: &mut [f32],
    out: &mut [f32],
) {
    let in_len = rows * in_dim;
    let out_len = rows * out_dim;
    if span.input_min > f32::NEG_INFINITY || span.input_max < f32::INFINITY {
        let clamped = &mut clamp_buf[..in_len];
        clamp_into(x, span.input_min, span.input_max, clamped);
        linear(
            clamped,
            rows,
            in_dim,
            out_dim,
            dir.linear_weight(span.weight),
            None,
            &mut out[..out_len],
        );
    } else {
        linear(
            x,
            rows,
            in_dim,
            out_dim,
            dir.linear_weight(span.weight),
            None,
            &mut out[..out_len],
        );
    }
    clamp_in_place(&mut out[..out_len], span.output_min, span.output_max);
}

fn run_causal_depthwise_conv1d(
    glu: &[f32],
    seq_len: usize,
    hidden: usize,
    kernel_size: usize,
    dw_t: &[f32],
    out: &mut [f32],
) {
    assert_eq!(glu.len(), seq_len * hidden);
    assert_eq!(out.len(), seq_len * hidden);
    assert_eq!(dw_t.len(), kernel_size * hidden);
    let left_pad = kernel_size - 1;
    let compute_row = |t: usize, dst_row: &mut [f32]| {
        dst_row.fill(0.0);
        dispatch_float_isa!(isa => {
            unsafe {
                let lanes = i_lanes(&isa);
                for k in 0..kernel_size {
                    if t + k < left_pad {
                        continue;
                    }
                    let src_t = t + k - left_pad;
                    let sp = glu.as_ptr().add(src_t * hidden);
                    let wp = dw_t.as_ptr().add(k * hidden);
                    let dp = dst_row.as_mut_ptr();
                    let mut d = 0usize;
                    while d + lanes <= hidden {
                        let acc = isa.fmadd(isa.loadu(sp.add(d)), isa.loadu(wp.add(d)), isa.loadu(dp.add(d)));
                        isa.storeu(dp.add(d), acc);
                        d += lanes;
                    }
                    for i in d..hidden {
                        *dp.add(i) += *sp.add(i) * *wp.add(i);
                    }
                }
            }
        });
    };

    if crate::runtime::threads() > 1 && seq_len >= 16 {
        crate::runtime::install(|| {
            out.par_chunks_mut(hidden)
                .enumerate()
                .with_max_len(crate::runtime::task_rows(seq_len, hidden))
                .for_each(|(t, row)| compute_row(t, row));
        });
    } else {
        for (t, row) in out.chunks_exact_mut(hidden).enumerate() {
            compute_row(t, row);
        }
    }
}

#[inline(always)]
const fn i_lanes<I: FloatIsa>(_: &I) -> usize {
    I::LANES
}

impl EmbeddingGemma2AudioModel {
    pub fn from_dir(dir: &ModelDir, text_hidden_size: usize) -> Result<Self> {
        validate_model_isa(dir.is_w8a8_quantized())?;
        let metadata = dir.metadata();
        if metadata.model != "embeddinggemma2" {
            return Err(Error::new(format!(
                "model {:?} is not a full embeddinggemma2 model",
                metadata.model
            )));
        }
        let audio_value = metadata
            .config
            .get("audio")
            .ok_or_else(|| Error::new("EmbeddingGemma2 full config is missing `audio`"))?;
        let config: EmbeddingGemma2AudioConfig = serde_json::from_value(audio_value.clone())?;
        if config.hidden_act != "silu" {
            return Err(Error::new(format!(
                "unsupported EmbeddingGemma2 audio activation {:?}",
                config.hidden_act
            )));
        }
        if config.subsampling_conv_channels.len() != 2 {
            return Err(Error::new(
                "EmbeddingGemma2 audio subsampling_conv_channels must have 2 stages",
            ));
        }
        let c0 = config.subsampling_conv_channels[0];
        let c1 = config.subsampling_conv_channels[1];
        if c0 == 0 || c1 == 0 || config.feature_size % 4 != 0 {
            return Err(Error::new(
                "invalid EmbeddingGemma2 audio subsampling channels",
            ));
        }
        let f1 = (config.feature_size - 1) / 2 + 1;
        let f2 = (f1 - 1) / 2 + 1;
        let proj_in_dim = f2 * c1;
        let hidden = config.hidden_size;
        let heads = config.num_attention_heads;
        if config.num_hidden_layers == 0
            || hidden == 0
            || heads == 0
            || hidden % heads != 0
            || hidden % 16 != 0
            || config.output_proj_dims % 16 != 0
            || config.attention_chunk_size == 0
            || config.attention_context_left == 0
            || config.conv_kernel_size == 0
        {
            return Err(Error::new("invalid EmbeddingGemma2 audio geometry"));
        }
        let head_dim = hidden / heads;

        let conv0_span = dir.f32_span(
            "audio_tower.subsample_conv_projection.layer0.conv.weight",
            &[c0, 1, 3, 3],
        )?;
        let conv0_raw = dir.f32_slice(conv0_span);
        let mut sscp_conv0_t = vec![0.0f32; 3 * 3 * c0];
        for oc in 0..c0 {
            for kh in 0..3 {
                for kw in 0..3 {
                    sscp_conv0_t[(kh * 3 + kw) * c0 + oc] = conv0_raw[(oc * 3 + kh) * 3 + kw];
                }
            }
        }
        let sscp_norm0 = dir.f32_span(
            "audio_tower.subsample_conv_projection.layer0.norm.weight",
            &[c0],
        )?;

        let conv1_span = dir.f32_span(
            "audio_tower.subsample_conv_projection.layer1.conv.weight",
            &[c1, c0, 3, 3],
        )?;
        let conv1_raw = dir.f32_slice(conv1_span);
        let mut sscp_conv1_t = vec![0.0f32; 3 * 3 * c1 * c0];
        for oc in 0..c1 {
            for ic in 0..c0 {
                for kh in 0..3 {
                    for kw in 0..3 {
                        sscp_conv1_t[((kh * 3 + kw) * c1 + oc) * c0 + ic] =
                            conv1_raw[((oc * c0 + ic) * 3 + kh) * 3 + kw];
                    }
                }
            }
        }
        let sscp_norm1 = dir.f32_span(
            "audio_tower.subsample_conv_projection.layer1.norm.weight",
            &[c1],
        )?;
        let sscp_input_proj = dir.linear_span(
            "audio_tower.subsample_conv_projection.input_proj_linear.weight",
            hidden,
            proj_in_dim,
        )?;

        let context_size = config.attention_chunk_size
            + (config.attention_context_left - 1)
            + config.attention_context_right;
        let (rel_pos_embed, pos_len) = build_rel_pos_embed(context_size, hidden);

        let q_base_scale = (head_dim as f32).powf(-0.5) / 2.0_f32.ln();
        let k_size = config.conv_kernel_size;
        let use_clip = config.use_clipped_linears;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for index in 0..config.num_hidden_layers {
            let prefix = format!("audio_tower.layers.{index}");
            let name = |suffix: &str| format!("{prefix}.{suffix}");

            let ffw1 = load_feed_forward(dir, &name("feed_forward1"), hidden, use_clip)?;
            let ffw2 = load_feed_forward(dir, &name("feed_forward2"), hidden, use_clip)?;
            let norm_pre_attn = dir.f32_span(&name("norm_pre_attn.weight"), &[hidden])?;
            let norm_post_attn = dir.f32_span(&name("norm_post_attn.weight"), &[hidden])?;

            let q_proj =
                load_clippable_linear(dir, &name("self_attn.q_proj"), hidden, hidden, use_clip)?;
            let k_proj =
                load_clippable_linear(dir, &name("self_attn.k_proj"), hidden, hidden, use_clip)?;
            let v_proj =
                load_clippable_linear(dir, &name("self_attn.v_proj"), hidden, hidden, use_clip)?;
            let post_proj =
                load_clippable_linear(dir, &name("self_attn.post"), hidden, hidden, use_clip)?;
            let relative_k_proj =
                dir.linear_span(&name("self_attn.relative_k_proj.weight"), hidden, hidden)?;

            let per_dim_span = dir.f32_span(&name("self_attn.per_dim_scale"), &[head_dim])?;
            let q_dim_scale: Vec<f32> = dir
                .f32_slice(per_dim_span)
                .iter()
                .map(|&s| q_base_scale * softplus_f32(s))
                .collect();

            let lconv_pre_norm = dir.f32_span(&name("lconv1d.pre_layer_norm.weight"), &[hidden])?;
            let lconv_start = load_clippable_linear(
                dir,
                &name("lconv1d.linear_start"),
                hidden * 2,
                hidden,
                use_clip,
            )?;
            let dw_span = dir.f32_span(
                &name("lconv1d.depthwise_conv1d.weight"),
                &[hidden, 1, k_size],
            )?;
            let dw_raw = dir.f32_slice(dw_span);
            let mut lconv_dw_t = vec![0.0f32; k_size * hidden];
            for d in 0..hidden {
                for k in 0..k_size {
                    lconv_dw_t[k * hidden + d] = dw_raw[d * k_size + k];
                }
            }
            let lconv_conv_norm = dir.f32_span(&name("lconv1d.conv_norm.weight"), &[hidden])?;
            let lconv_end =
                load_clippable_linear(dir, &name("lconv1d.linear_end"), hidden, hidden, use_clip)?;
            let norm_out = dir.f32_span(&name("norm_out.weight"), &[hidden])?;

            layers.push(AudioLayerSpans {
                ffw1,
                norm_pre_attn,
                norm_post_attn,
                q_proj,
                k_proj,
                v_proj,
                post_proj,
                relative_k_proj,
                q_dim_scale,
                lconv_pre_norm,
                lconv_start,
                lconv_dw_t,
                lconv_conv_norm,
                lconv_end,
                ffw2,
                norm_out,
            });
        }

        let out_dims = config.output_proj_dims;
        let output_proj_weight =
            dir.linear_span("audio_tower.output_proj.weight", out_dims, hidden)?;
        let output_proj_bias = dir.f32_span("audio_tower.output_proj.bias", &[out_dims])?;
        let embed_projection = dir.linear_span(
            "embed_audio.embedding_projection.weight",
            text_hidden_size,
            out_dims,
        )?;

        Ok(Self {
            dir: dir.clone(),
            config,
            sscp_conv0_t,
            sscp_norm0,
            sscp_conv1_t,
            sscp_norm1,
            sscp_input_proj,
            rel_pos_embed,
            pos_len,
            layers,
            output_proj_weight,
            output_proj_bias,
            embed_projection,
            embed_output_dim: text_hidden_size,
            is_quantized: dir.is_w8a8_quantized(),
        })
    }

    pub fn config(&self) -> &EmbeddingGemma2AudioConfig {
        &self.config
    }

    fn subsample_single(&self, mel: &[f32], mel_mask: &[u8], t_mel: usize) -> (Vec<f32>, Vec<u8>) {
        let cfg = &self.config;
        let f0 = cfg.feature_size;
        let c0 = cfg.subsampling_conv_channels[0];
        let c1 = cfg.subsampling_conv_channels[1];
        let eps = cfg.rms_norm_eps;

        let t1 = (t_mel - 1) / 2 + 1;
        let f1 = (f0 - 1) / 2 + 1;
        let mut buf0 = vec![0.0f32; t1 * f1 * c0];

        let conv0_t = &self.sscp_conv0_t;
        let compute_t1 = |ot: usize, out_slice: &mut [f32]| {
            for ofreq in 0..f1 {
                let dst = &mut out_slice[ofreq * c0..(ofreq + 1) * c0];
                for kh in 0..3usize {
                    let it_signed = (ot * 2 + kh) as isize - 1;
                    if it_signed < 0 || (it_signed as usize) >= t_mel {
                        continue;
                    }
                    let it = it_signed as usize;
                    if mel_mask[it] == 0 {
                        continue;
                    }
                    let mel_row = &mel[it * f0..(it + 1) * f0];
                    for kw in 0..3usize {
                        let if_signed = (ofreq * 2 + kw) as isize - 1;
                        if if_signed < 0 || (if_signed as usize) >= f0 {
                            continue;
                        }
                        let val = mel_row[if_signed as usize];
                        if val == 0.0 {
                            continue;
                        }
                        let w_row = &conv0_t[(kh * 3 + kw) * c0..(kh * 3 + kw + 1) * c0];
                        axpy_scaled(dst, w_row, val);
                    }
                }
            }
        };
        if crate::runtime::threads() > 1 && t1 >= 16 {
            crate::runtime::install(|| {
                buf0.par_chunks_mut(f1 * c0)
                    .enumerate()
                    .with_max_len(crate::runtime::task_rows(t1, f1 * c0))
                    .for_each(|(ot, s)| compute_t1(ot, s));
            });
        } else {
            for (ot, s) in buf0.chunks_exact_mut(f1 * c0).enumerate() {
                compute_t1(ot, s);
            }
        }
        layer_norm_no_bias_relu_in_place(
            &mut buf0,
            t1 * f1,
            c0,
            self.dir.f32_slice(self.sscp_norm0),
            eps,
        );
        let mask1: Vec<u8> = (0..t1).map(|ot| mel_mask[ot * 2]).collect();

        let t2 = (t1 - 1) / 2 + 1;
        let f2 = (f1 - 1) / 2 + 1;
        let mut buf1 = vec![0.0f32; t2 * f2 * c1];
        let conv1_t = &self.sscp_conv1_t;
        let compute_t2 = |ot: usize, out_slice: &mut [f32]| {
            for ofreq in 0..f2 {
                let dst = &mut out_slice[ofreq * c1..(ofreq + 1) * c1];
                for kh in 0..3usize {
                    let it_signed = (ot * 2 + kh) as isize - 1;
                    if it_signed < 0 || (it_signed as usize) >= t1 {
                        continue;
                    }
                    let it = it_signed as usize;
                    if mask1[it] == 0 {
                        continue;
                    }
                    for kw in 0..3usize {
                        let if_signed = (ofreq * 2 + kw) as isize - 1;
                        if if_signed < 0 || (if_signed as usize) >= f1 {
                            continue;
                        }
                        let src_ch = &buf0[(it * f1 + if_signed as usize) * c0..][..c0];
                        let w_block = &conv1_t[(kh * 3 + kw) * c1 * c0..][..c1 * c0];
                        for oc in 0..c1 {
                            dst[oc] += dot(src_ch, &w_block[oc * c0..(oc + 1) * c0]);
                        }
                    }
                }
            }
        };
        if crate::runtime::threads() > 1 && t2 >= 8 {
            crate::runtime::install(|| {
                buf1.par_chunks_mut(f2 * c1)
                    .enumerate()
                    .with_max_len(crate::runtime::task_rows(t2, f2 * c1))
                    .for_each(|(ot, s)| compute_t2(ot, s));
            });
        } else {
            for (ot, s) in buf1.chunks_exact_mut(f2 * c1).enumerate() {
                compute_t2(ot, s);
            }
        }
        layer_norm_no_bias_relu_in_place(
            &mut buf1,
            t2 * f2,
            c1,
            self.dir.f32_slice(self.sscp_norm1),
            eps,
        );
        let mask2: Vec<u8> = (0..t2).map(|ot| mask1[ot * 2]).collect();

        // `buf1` is already `[t2, f2, c1]` (`[B, C1, T2, F2].permute(0, 2, 3, 1)`), flattened to `[t2, f2 * c1]`.
        let hidden = cfg.hidden_size;
        let mut projected = vec![0.0f32; t2 * hidden];
        linear(
            &buf1,
            t2,
            f2 * c1,
            hidden,
            self.dir.linear_weight(self.sscp_input_proj),
            None,
            &mut projected,
        );
        (projected, mask2)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_feed_forward(
        &self,
        ffw: &FeedForwardSpans,
        x: &mut [f32],
        tokens: usize,
        clamped_in: &mut [f32],
        normed: &mut [f32],
        clamp_scratch: &mut [f32],
        ffw_mid: &mut [f32],
        ffw_out: &mut [f32],
    ) {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let ffw_dim = hidden * 4;
        let grad_clip = cfg.gradient_clipping;
        let eps = cfg.rms_norm_eps;

        clamp_into(x, -grad_clip, grad_clip, &mut clamped_in[..tokens * hidden]);
        rms_norm(
            &clamped_in[..tokens * hidden],
            tokens,
            hidden,
            Some(self.dir.f32_slice(ffw.pre_norm)),
            eps,
            &mut normed[..tokens * hidden],
        );
        run_clippable_linear(
            &self.dir,
            &ffw.ffw_1,
            &normed[..tokens * hidden],
            tokens,
            hidden,
            ffw_dim,
            clamp_scratch,
            &mut ffw_mid[..tokens * ffw_dim],
        );
        silu_in_place(&mut ffw_mid[..tokens * ffw_dim]);
        run_clippable_linear(
            &self.dir,
            &ffw.ffw_2,
            &ffw_mid[..tokens * ffw_dim],
            tokens,
            ffw_dim,
            hidden,
            clamp_scratch,
            &mut ffw_out[..tokens * hidden],
        );
        clamp_in_place(&mut ffw_out[..tokens * hidden], -grad_clip, grad_clip);
        rms_norm(
            &ffw_out[..tokens * hidden],
            tokens,
            hidden,
            Some(self.dir.f32_slice(ffw.post_norm)),
            eps,
            &mut normed[..tokens * hidden],
        );
        axpy_scaled(x, &normed[..tokens * hidden], cfg.residual_weight);
    }

    #[allow(clippy::too_many_arguments)]
    fn run_chunked_attention_batch(
        &self,
        layer: &AudioLayerSpans,
        q: &mut [f32],
        k: &mut [f32],
        v: &[f32],
        rel_k: &[f32],
        output_mask: &[u8],
        batch: usize,
        seq_len: usize,
        attn_out: &mut [f32],
    ) {
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let heads = cfg.num_attention_heads;
        let head_dim = hidden / heads;
        let chunk_size = cfg.attention_chunk_size;
        let max_past = cfg.attention_context_left - 1;
        let max_future = cfg.attention_context_right;
        let context_size = chunk_size + max_past + max_future;
        let softcap = cfg.attention_logit_cap;
        let invalid_val = cfg.attention_invalid_logits_value;
        let pos_len = self.pos_len;
        let k_scale = (1.0_f32 + std::f32::consts::E).ln() / 2.0_f32.ln();

        // Scale Q by `q_scale * softplus(per_dim_scale)` and K by `k_scale`.
        let q_scale_vec = &layer.q_dim_scale;
        for row in q.chunks_exact_mut(hidden) {
            for h in 0..heads {
                let h_slice = &mut row[h * head_dim..(h + 1) * head_dim];
                for (qv, &sc) in h_slice.iter_mut().zip(q_scale_vec.iter()) {
                    *qv *= sc;
                }
            }
        }
        for kv in k.iter_mut() {
            *kv *= k_scale;
        }

        let total_tokens = batch * seq_len;
        let compute_token = |tok: usize, out_row: &mut [f32]| {
            let b = tok / seq_len;
            let q_idx = tok % seq_len;
            let blk = q_idx / chunk_size;
            let local_i = q_idx % chunk_size;
            let b_tok_base = b * seq_len;
            let b_mask = &output_mask[b_tok_base..b_tok_base + seq_len];
            let q_tok = &q[tok * hidden..(tok + 1) * hidden];

            let mut bd_row = [0.0f32; 64];
            debug_assert!(pos_len <= bd_row.len());
            let mut logits = [0.0f32; 64];
            debug_assert!(context_size <= logits.len());

            for h in 0..heads {
                let q_h = &q_tok[h * head_dim..(h + 1) * head_dim];
                for p in 0..pos_len {
                    let r_ph = &rel_k[(p * heads + h) * head_dim..][..head_dim];
                    bd_row[p] = dot(q_h, r_ph);
                }

                let mut max_logit = f32::NEG_INFINITY;
                for c in 0..context_size {
                    let kv_signed = (blk * chunk_size + c) as isize - (max_past as isize);
                    let dist = (q_idx as isize) - kv_signed;
                    let is_valid = kv_signed >= 0
                        && (kv_signed as usize) < seq_len
                        && b_mask[kv_signed as usize] != 0
                        && ((dist >= 0 && (dist as usize) < max_past)
                            || (dist < 0 && ((-dist) as usize) < max_future));
                    let val = if is_valid {
                        let kv = kv_signed as usize;
                        let k_h = &k[(b_tok_base + kv) * hidden + h * head_dim..][..head_dim];
                        let ac = dot(q_h, k_h);
                        // `_rel_shift`: for `c >= local_i` and `c - local_i < pos_len`, `sr == local_i` and `sc == c - local_i`.
                        let flat = local_i * context_size + c;
                        let sr = flat / (context_size + 1);
                        let sc = flat % (context_size + 1);
                        let bd = if sc < pos_len && sr == local_i {
                            bd_row[sc]
                        } else {
                            0.0
                        };
                        ((ac + bd) / softcap).tanh() * softcap
                    } else {
                        invalid_val
                    };
                    logits[c] = val;
                    if val > max_logit {
                        max_logit = val;
                    }
                }

                let mut sum_exp = 0.0f32;
                for l in &mut logits[..context_size] {
                    *l = (*l - max_logit).exp();
                    sum_exp += *l;
                }
                let inv_sum = 1.0 / sum_exp;

                let dst_h = &mut out_row[h * head_dim..(h + 1) * head_dim];
                dst_h.fill(0.0);
                for (c, &unnorm_p) in logits[..context_size].iter().enumerate() {
                    let kv_signed = (blk * chunk_size + c) as isize - (max_past as isize);
                    if kv_signed < 0 || (kv_signed as usize) >= seq_len {
                        continue;
                    }
                    let prob = unnorm_p * inv_sum;
                    if prob == 0.0 {
                        continue;
                    }
                    let v_h =
                        &v[(b_tok_base + kv_signed as usize) * hidden + h * head_dim..][..head_dim];
                    axpy_scaled(dst_h, v_h, prob);
                }
            }
        };

        if crate::runtime::threads() > 1 && total_tokens >= 8 {
            crate::runtime::install(|| {
                attn_out
                    .par_chunks_mut(hidden)
                    .enumerate()
                    .with_max_len(1)
                    .for_each(|(tok, row)| compute_token(tok, row));
            });
        } else {
            for (tok, row) in attn_out.chunks_exact_mut(hidden).enumerate() {
                compute_token(tok, row);
            }
        }
    }

    /// Encode a padded batch `[batch, mel_frames, feature_size]` and emit intermediate golden traces.
    pub fn encode_padded_batch_with_trace<F>(
        &self,
        input_features: &[f32],
        input_features_mask: &[u8],
        batch: usize,
        mel_frames: usize,
        mut trace: F,
    ) -> Result<Vec<f32>>
    where
        F: FnMut(&str, &[f32], &[usize]) -> Result<()>,
    {
        validate_model_isa(self.is_quantized)?;
        let cfg = &self.config;
        let feat_dim = cfg.feature_size;
        if batch == 0
            || mel_frames == 0
            || input_features.len() != batch * mel_frames * feat_dim
            || input_features_mask.len() != batch * mel_frames
        {
            return Err(Error::new(format!(
                "invalid audio feature shape: batch {batch}, mel_frames {mel_frames}, feat_dim {feat_dim}, got {} floats / {} mask",
                input_features.len(),
                input_features_mask.len()
            )));
        }

        let hidden = cfg.hidden_size;
        let ffw_dim = hidden * 4;
        let lconv_start_dim = hidden * 2;
        let out_dims = cfg.output_proj_dims;
        let grad_clip = cfg.gradient_clipping;
        let eps = cfg.rms_norm_eps;

        let t1 = (mel_frames - 1) / 2 + 1;
        let t2 = (t1 - 1) / 2 + 1;
        let total = batch * t2;

        let mut x = ScratchVec::zeroed(total * hidden);
        let mut output_mask = Vec::with_capacity(total);
        for b in 0..batch {
            let mel_b = &input_features[b * mel_frames * feat_dim..(b + 1) * mel_frames * feat_dim];
            let mask_b = &input_features_mask[b * mel_frames..(b + 1) * mel_frames];
            let (sub_x, sub_m) = self.subsample_single(mel_b, mask_b, mel_frames);
            debug_assert_eq!(sub_x.len(), t2 * hidden);
            debug_assert_eq!(sub_m.len(), t2);
            x[b * t2 * hidden..(b + 1) * t2 * hidden].copy_from_slice(&sub_x);
            output_mask.extend_from_slice(&sub_m);
        }
        trace("audio_subsample", &x, &[batch, t2, hidden])?;

        let mut clamped = ScratchVec::zeroed(total * hidden);
        let mut normed = ScratchVec::zeroed(total * hidden);
        // Max input width to any ClippableLinear is `4 * hidden` (`ffw_layer_2`).
        let mut clamp_scratch = ScratchVec::zeroed(total * ffw_dim);
        let mut ffw_mid = ScratchVec::zeroed(total * ffw_dim);
        let mut proj_buf = ScratchVec::zeroed(total * hidden);
        let mut q = ScratchVec::zeroed(total * hidden);
        let mut k = ScratchVec::zeroed(total * hidden);
        let mut v = ScratchVec::zeroed(total * hidden);
        let mut attn_out = ScratchVec::zeroed(total * hidden);
        let mut rel_k = vec![0.0f32; self.pos_len * hidden];
        let mut lconv_u = ScratchVec::zeroed(total * lconv_start_dim);
        let mut lconv_glu = ScratchVec::zeroed(total * hidden);
        let mut lconv_dw = ScratchVec::zeroed(total * hidden);

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            crate::runtime::check_aborted()?;
            // 1. Half-step Macaron FFN 1
            self.run_feed_forward(
                &layer.ffw1,
                &mut x,
                total,
                &mut clamped,
                &mut normed,
                &mut clamp_scratch,
                &mut ffw_mid,
                &mut proj_buf,
            );

            // 2. Chunked Local Self-Attention with Relative Position Shift
            clamp_into(&x, -grad_clip, grad_clip, &mut clamped);
            rms_norm(
                &clamped,
                total,
                hidden,
                Some(self.dir.f32_slice(layer.norm_pre_attn)),
                eps,
                &mut normed,
            );
            run_clippable_linear(
                &self.dir,
                &layer.q_proj,
                &normed,
                total,
                hidden,
                hidden,
                &mut clamp_scratch,
                &mut q,
            );
            run_clippable_linear(
                &self.dir,
                &layer.k_proj,
                &normed,
                total,
                hidden,
                hidden,
                &mut clamp_scratch,
                &mut k,
            );
            run_clippable_linear(
                &self.dir,
                &layer.v_proj,
                &normed,
                total,
                hidden,
                hidden,
                &mut clamp_scratch,
                &mut v,
            );
            linear(
                &self.rel_pos_embed,
                self.pos_len,
                hidden,
                hidden,
                self.dir.linear_weight(layer.relative_k_proj),
                None,
                &mut rel_k,
            );
            self.run_chunked_attention_batch(
                layer,
                &mut q,
                &mut k,
                &v,
                &rel_k,
                &output_mask,
                batch,
                t2,
                &mut attn_out,
            );
            run_clippable_linear(
                &self.dir,
                &layer.post_proj,
                &attn_out,
                total,
                hidden,
                hidden,
                &mut clamp_scratch,
                &mut proj_buf,
            );
            clamp_in_place(&mut proj_buf, -grad_clip, grad_clip);
            rms_norm_add_into(
                &proj_buf,
                total,
                hidden,
                Some(self.dir.f32_slice(layer.norm_post_attn)),
                eps,
                &mut x,
            );

            // 3. Causal LightConv1d (`GLU` -> causal depthwise `k=5` per batch item -> `clamp` + `conv_norm` + `silu` + `linear_end`)
            rms_norm(
                &x,
                total,
                hidden,
                Some(self.dir.f32_slice(layer.lconv_pre_norm)),
                eps,
                &mut normed,
            );
            run_clippable_linear(
                &self.dir,
                &layer.lconv_start,
                &normed,
                total,
                hidden,
                lconv_start_dim,
                &mut clamp_scratch,
                &mut lconv_u,
            );
            glu_rows(&lconv_u, total, hidden, &mut lconv_glu);
            for b in 0..batch {
                run_causal_depthwise_conv1d(
                    &lconv_glu[b * t2 * hidden..(b + 1) * t2 * hidden],
                    t2,
                    hidden,
                    cfg.conv_kernel_size,
                    &layer.lconv_dw_t,
                    &mut lconv_dw[b * t2 * hidden..(b + 1) * t2 * hidden],
                );
            }
            clamp_in_place(&mut lconv_dw, -grad_clip, grad_clip);
            rms_norm_in_place(
                &mut lconv_dw,
                total,
                hidden,
                Some(self.dir.f32_slice(layer.lconv_conv_norm)),
                eps,
            );
            silu_in_place(&mut lconv_dw);
            run_clippable_linear(
                &self.dir,
                &layer.lconv_end,
                &lconv_dw,
                total,
                hidden,
                hidden,
                &mut clamp_scratch,
                &mut proj_buf,
            );
            add_in_place(&mut x, &proj_buf);

            // 4. Half-step Macaron FFN 2 + Layer Output RMSNorm
            self.run_feed_forward(
                &layer.ffw2,
                &mut x,
                total,
                &mut clamped,
                &mut normed,
                &mut clamp_scratch,
                &mut ffw_mid,
                &mut proj_buf,
            );
            clamp_in_place(&mut x, -grad_clip, grad_clip);
            rms_norm_in_place(
                &mut x,
                total,
                hidden,
                Some(self.dir.f32_slice(layer.norm_out)),
                eps,
            );
            trace(
                &format!("audio_layer_{layer_idx:02}"),
                &x,
                &[batch, t2, hidden],
            )?;
        }

        let mut tower_out = ScratchVec::zeroed(total * out_dims);
        linear(
            &x,
            total,
            hidden,
            out_dims,
            self.dir.linear_weight(self.output_proj_weight),
            Some(self.dir.f32_slice(self.output_proj_bias)),
            &mut tower_out,
        );
        trace("audio_output_proj", &tower_out, &[batch, t2, out_dims])?;

        let valid_count = output_mask.iter().filter(|&&m| m != 0).count();
        if valid_count == 0 {
            return Err(Error::new("audio tower produced zero valid soft tokens"));
        }
        let mut valid_tower = ScratchVec::zeroed(valid_count * out_dims);
        let mut cursor = 0usize;
        for (tok, &m) in output_mask.iter().enumerate() {
            if m != 0 {
                valid_tower[cursor * out_dims..(cursor + 1) * out_dims]
                    .copy_from_slice(&tower_out[tok * out_dims..(tok + 1) * out_dims]);
                cursor += 1;
            }
        }
        let mut normed_soft = ScratchVec::zeroed(valid_count * out_dims);
        rms_norm(
            &valid_tower,
            valid_count,
            out_dims,
            None,
            eps,
            &mut normed_soft,
        );
        let mut soft_tokens = vec![0.0f32; valid_count * self.embed_output_dim];
        linear(
            &normed_soft,
            valid_count,
            out_dims,
            self.embed_output_dim,
            self.dir.linear_weight(self.embed_projection),
            None,
            &mut soft_tokens,
        );
        trace(
            "audio_soft_tokens",
            &soft_tokens,
            &[valid_count, self.embed_output_dim],
        )?;
        Ok(soft_tokens)
    }

    /// Encode one or more preprocessed audio clips without cross-clip length padding waste.
    pub fn encode_clips_with_trace<F>(
        &self,
        clips: &[GemmaPreprocessedAudio],
        mut trace: F,
    ) -> Result<Vec<f32>>
    where
        F: FnMut(&str, &[f32], &[usize]) -> Result<()>,
    {
        if clips.is_empty() {
            return Ok(Vec::new());
        }
        if clips.len() == 1 {
            let clip = &clips[0];
            return self.encode_padded_batch_with_trace(
                &clip.input_features,
                &clip.input_features_mask,
                1,
                clip.num_mel_frames,
                trace,
            );
        }
        // Causal Conformer right-padding invariance (`<= 8.94e-8` max diff) lets each variable-length
        // clip run at its own `pad_to_multiple_of = 128` length without wasting compute on 30s padding.
        let total_soft: usize = clips.iter().map(|c| c.num_soft_tokens).sum();
        let mut all_soft = Vec::with_capacity(total_soft * self.embed_output_dim);
        for clip in clips {
            let part = self.encode_padded_batch_with_trace(
                &clip.input_features,
                &clip.input_features_mask,
                1,
                clip.num_mel_frames,
                |_, _, _| Ok(()),
            )?;
            if part.len() != clip.num_soft_tokens * self.embed_output_dim {
                return Err(Error::new(format!(
                    "audio clip produced {} floats, expected {}",
                    part.len(),
                    clip.num_soft_tokens * self.embed_output_dim
                )));
            }
            all_soft.extend_from_slice(&part);
        }
        trace(
            "audio_soft_tokens",
            &all_soft,
            &[total_soft, self.embed_output_dim],
        )?;
        Ok(all_soft)
    }
}
