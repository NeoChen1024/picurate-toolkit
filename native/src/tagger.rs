//! Native CPU inference for `pixai-labs/pixai-tagger-v1.0` (`ViTDetTagger`).
//!
//! Architecture:
//! - Stride-`patch_size` RGB patch projection (`Conv2d(3, dim, P, P, bias=False)` as packed GEMM)
//! - Pre-tiled absolute position embedding + `ln_pre` (`LayerNorm`, `eps=1e-5`)
//! - `depth` pre-norm transformer blocks with interleaved 2D axial RoPE, non-overlapping
//!   `window x window` attention (global attention on `global_blocks`), and exact `GELU` MLP
//! - Single-query `AttentionPool` over all `grid * grid` patch tokens (FP32)
//! - FP32 linear classification head (padded offline to a multiple of 16, sliced to `num_classes`)

use crate::arena::ScratchVec;
use crate::error::{Error, Result};
use crate::model_dir::{LinearSpan, ModelDir, TensorSpan};
use crate::ops::{
    BatchAttentionScratch, LinearPart, add_in_place, bidirectional_batch_attention, dot,
    gelu_exact_in_place, layer_norm, linear, linear_fused, sigmoid_in_place,
};
use crate::simd::validate_model_isa;
use rayon::prelude::*;
use serde::Deserialize;

const TAGGER_LN_EPS: f32 = 1e-5;
const TAGGER_ROPE_THETA: f32 = 10_000.0;

#[derive(Debug, Clone, Deserialize)]
pub struct PixaiTaggerConfig {
    pub img_size: usize,
    pub patch_size: usize,
    pub embed_dim: usize,
    pub depth: usize,
    pub num_heads: usize,
    pub mlp_hidden: usize,
    pub window_size: usize,
    pub global_blocks: Vec<usize>,
    pub pretrain_grid: usize,
    pub rope_pt: usize,
    pub num_classes: usize,
    pub head_padded_classes: usize,
}

impl PixaiTaggerConfig {
    pub fn grid(&self) -> usize {
        self.img_size / self.patch_size
    }

    pub fn num_patches(&self) -> usize {
        let g = self.grid();
        g * g
    }

    pub fn patch_dim(&self) -> usize {
        3 * self.patch_size * self.patch_size
    }
}

#[derive(Clone, Copy)]
struct TaggerBlockSpans {
    window: usize,
    norm1_weight: TensorSpan,
    norm1_bias: TensorSpan,
    q_weight: LinearSpan,
    q_bias: TensorSpan,
    k_weight: LinearSpan,
    k_bias: TensorSpan,
    v_weight: LinearSpan,
    v_bias: TensorSpan,
    proj_weight: LinearSpan,
    proj_bias: TensorSpan,
    norm2_weight: TensorSpan,
    norm2_bias: TensorSpan,
    fc1_weight: LinearSpan,
    fc1_bias: TensorSpan,
    fc2_weight: LinearSpan,
    fc2_bias: TensorSpan,
}

/// Pre-validated `ViTDetTagger` model sharing its backing [`ModelDir`].
#[derive(Clone)]
pub struct PixaiTaggerModel {
    dir: ModelDir,
    config: PixaiTaggerConfig,
    patch_weight: LinearSpan,
    pos_embed_tiled: TensorSpan,
    ln_pre_weight: TensorSpan,
    ln_pre_bias: TensorSpan,
    blocks: Vec<TaggerBlockSpans>,
    pool_norm_weight: TensorSpan,
    pool_norm_bias: TensorSpan,
    pool_q: TensorSpan,
    pool_pos_embed: TensorSpan,
    pool_k_weight: LinearSpan,
    pool_k_bias: TensorSpan,
    pool_v_weight: LinearSpan,
    pool_v_bias: TensorSpan,
    pool_proj_weight: LinearSpan,
    pool_proj_bias: TensorSpan,
    head_weight: LinearSpan,
    head_bias: TensorSpan,
    window_rope_cos: Vec<f32>,
    window_rope_sin: Vec<f32>,
    global_rope_cos: Vec<f32>,
    global_rope_sin: Vec<f32>,
    int8_attention: bool,
}

fn build_axial_rope_tables(head_dim: usize, side: usize, scale: f32) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let quarter = head_dim / 4;
    let mut freqs = Vec::with_capacity(quarter);
    for i in 0..quarter {
        let exp = (4 * i) as f32 / (head_dim as f32);
        freqs.push(1.0f32 / TAGGER_ROPE_THETA.powf(exp));
    }
    let seq = side * side;
    let mut cos = vec![0.0f32; seq * half];
    let mut sin = vec![0.0f32; seq * half];
    for t in 0..seq {
        let tx = (t % side) as f32 * scale;
        let ty = (t / side) as f32 * scale;
        let row_c = &mut cos[t * half..(t + 1) * half];
        let row_s = &mut sin[t * half..(t + 1) * half];
        for i in 0..quarter {
            let ax = tx * freqs[i];
            row_c[i] = ax.cos();
            row_s[i] = ax.sin();
            let ay = ty * freqs[i];
            row_c[quarter + i] = ay.cos();
            row_s[quarter + i] = ay.sin();
        }
    }
    (cos, sin)
}

/// Apply interleaved-pair 2D axial RoPE (`(2i, 2i+1)`) in place across `[batch, seq, heads * head_dim]`.
fn apply_axial_rope_interleaved(
    tensor: &mut [f32],
    batch: usize,
    seq: usize,
    heads: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    let _profile = crate::profile::scope(crate::profile::Phase::Rope);
    let hidden = heads * head_dim;
    let half = head_dim / 2;
    let run_row = |row_idx: usize, row: &mut [f32]| {
        let pos = row_idx % seq;
        let c = &cos[pos * half..(pos + 1) * half];
        let s = &sin[pos * half..(pos + 1) * half];
        for h in 0..heads {
            let head = &mut row[h * head_dim..(h + 1) * head_dim];
            for i in 0..half {
                let a = head[2 * i];
                let b = head[2 * i + 1];
                let cv = c[i];
                let sv = s[i];
                head[2 * i] = a * cv - b * sv;
                head[2 * i + 1] = a * sv + b * cv;
            }
        }
    };
    let total_rows = batch * seq;
    if crate::runtime::threads() > 1 && total_rows >= 256 {
        crate::runtime::install(|| {
            tensor
                .par_chunks_exact_mut(hidden)
                .enumerate()
                .with_max_len(crate::runtime::task_rows(total_rows, hidden))
                .for_each(|(idx, row)| run_row(idx, row));
        });
    } else {
        for (idx, row) in tensor.chunks_exact_mut(hidden).enumerate() {
            run_row(idx, row);
        }
    }
}

/// Partition `[batch, grid, grid, hidden]` into `[batch * (grid/w)^2, w*w, hidden]`.
fn window_partition(
    src: &[f32],
    batch: usize,
    grid: usize,
    window: usize,
    hidden: usize,
    dst: &mut [f32],
) {
    let nw = grid / window;
    let win_tokens = window * window;
    let row_elems = window * hidden;
    let img_stride = grid * grid * hidden;
    for b in 0..batch {
        let src_b = &src[b * img_stride..(b + 1) * img_stride];
        for wy in 0..nw {
            for wx in 0..nw {
                let win_idx = (b * nw + wy) * nw + wx;
                let dst_win =
                    &mut dst[win_idx * win_tokens * hidden..(win_idx + 1) * win_tokens * hidden];
                for dy in 0..window {
                    let sy = wy * window + dy;
                    let s_off = (sy * grid + wx * window) * hidden;
                    let d_off = dy * row_elems;
                    dst_win[d_off..d_off + row_elems]
                        .copy_from_slice(&src_b[s_off..s_off + row_elems]);
                }
            }
        }
    }
}

/// Unpartition `[batch * (grid/w)^2, w*w, hidden]` and add into `dst` (`[batch, grid, grid, hidden]`).
fn window_unpartition_add(
    src: &[f32],
    batch: usize,
    grid: usize,
    window: usize,
    hidden: usize,
    dst: &mut [f32],
) {
    let nw = grid / window;
    let win_tokens = window * window;
    let row_elems = window * hidden;
    let img_stride = grid * grid * hidden;
    for b in 0..batch {
        let dst_b = &mut dst[b * img_stride..(b + 1) * img_stride];
        for wy in 0..nw {
            for wx in 0..nw {
                let win_idx = (b * nw + wy) * nw + wx;
                let src_win =
                    &src[win_idx * win_tokens * hidden..(win_idx + 1) * win_tokens * hidden];
                for dy in 0..window {
                    let sy = wy * window + dy;
                    let d_off = (sy * grid + wx * window) * hidden;
                    let s_off = dy * row_elems;
                    add_in_place(
                        &mut dst_b[d_off..d_off + row_elems],
                        &src_win[s_off..s_off + row_elems],
                    );
                }
            }
        }
    }
}

/// Convert `[batch, 3, img_size, img_size]` `u8` CHW letterboxed images into `[batch * grid * grid, 3 * P * P]`
/// normalized `f32` patches (`(u8 / 127.5) - 1.0`) matching `Conv2d(3, dim, P, P)` patch order.
pub fn patchify_tagger_u8_chw(
    chw_batch: &[u8],
    batch: usize,
    img_size: usize,
    patch_size: usize,
    out: &mut [f32],
) -> Result<()> {
    if batch == 0 || img_size == 0 || patch_size == 0 || !img_size.is_multiple_of(patch_size) {
        return Err(Error::new(format!(
            "invalid tagger patchify geometry: batch={batch} img_size={img_size} patch_size={patch_size}"
        )));
    }
    let plane = img_size * img_size;
    let img_bytes = 3 * plane;
    let grid = img_size / patch_size;
    let patch_area = patch_size * patch_size;
    let patch_dim = 3 * patch_area;
    let img_patches = grid * grid;
    if chw_batch.len() < batch * img_bytes {
        return Err(Error::new(format!(
            "tagger CHW batch length {} < expected {}",
            chw_batch.len(),
            batch * img_bytes
        )));
    }
    if out.len() != batch * img_patches * patch_dim {
        return Err(Error::new(format!(
            "tagger patch output length {} != expected {}",
            out.len(),
            batch * img_patches * patch_dim
        )));
    }
    let scale = 1.0f32 / 127.5f32;
    let run_image = |(b, dst_img): (usize, &mut [f32])| {
        let src_img = &chw_batch[b * img_bytes..(b + 1) * img_bytes];
        for py in 0..grid {
            let y0 = py * patch_size;
            for px in 0..grid {
                let x0 = px * patch_size;
                let patch_dst =
                    &mut dst_img[(py * grid + px) * patch_dim..(py * grid + px + 1) * patch_dim];
                for c in 0..3 {
                    let c_plane = &src_img[c * plane..(c + 1) * plane];
                    let c_dst = &mut patch_dst[c * patch_area..(c + 1) * patch_area];
                    for dy in 0..patch_size {
                        let s_row = &c_plane[(y0 + dy) * img_size + x0..][..patch_size];
                        let d_row = &mut c_dst[dy * patch_size..(dy + 1) * patch_size];
                        for dx in 0..patch_size {
                            d_row[dx] = (s_row[dx] as f32) * scale - 1.0;
                        }
                    }
                }
            }
        }
    };
    if batch > 1 && crate::runtime::threads() > 1 {
        crate::runtime::install(|| {
            out.par_chunks_exact_mut(img_patches * patch_dim)
                .enumerate()
                .with_max_len(1)
                .for_each(run_image);
        });
    } else {
        for item in out.chunks_exact_mut(img_patches * patch_dim).enumerate() {
            run_image(item);
        }
    }
    Ok(())
}

impl PixaiTaggerModel {
    pub fn from_dir(dir: &ModelDir) -> Result<Self> {
        let int8_attention = dir.is_w8a8_quantized();
        validate_model_isa(int8_attention)?;
        let metadata = dir.metadata();
        if metadata.model != "pixai_tagger" {
            return Err(Error::new(format!(
                "model {:?} is not a pixai_tagger model",
                metadata.model
            )));
        }
        let config: PixaiTaggerConfig = serde_json::from_value(metadata.config.clone())?;
        if config.img_size == 0
            || config.patch_size == 0
            || !config.img_size.is_multiple_of(config.patch_size)
            || config.embed_dim == 0
            || config.num_heads == 0
            || !config.embed_dim.is_multiple_of(config.num_heads)
            || config.depth == 0
            || config.window_size == 0
            || !config.grid().is_multiple_of(config.window_size)
            || config.num_classes == 0
            || config.head_padded_classes < config.num_classes
            || !config.head_padded_classes.is_multiple_of(16)
        {
            return Err(Error::new("invalid pixai_tagger geometry in config.json"));
        }
        let dim = config.embed_dim;
        let mlp = config.mlp_hidden;
        let head_dim = dim / config.num_heads;
        if !head_dim.is_multiple_of(4) {
            return Err(Error::new(format!(
                "pixai_tagger head_dim {head_dim} must be divisible by 4 for 2D axial RoPE"
            )));
        }
        let num_patches = config.num_patches();
        let patch_dim = config.patch_dim();

        let patch_weight = dir.linear_span("patch_embed.proj.weight", dim, patch_dim)?;
        let pos_embed_tiled = dir.f32_span("pos_embed_tiled", &[num_patches, dim])?;
        let ln_pre_weight = dir.f32_span("ln_pre.weight", &[dim])?;
        let ln_pre_bias = dir.f32_span("ln_pre.bias", &[dim])?;

        let mut blocks = Vec::with_capacity(config.depth);
        for i in 0..config.depth {
            let p = format!("blocks.{i}");
            let is_global = config.global_blocks.contains(&i);
            let window = if is_global { 0 } else { config.window_size };
            blocks.push(TaggerBlockSpans {
                window,
                norm1_weight: dir.f32_span(&format!("{p}.norm1.weight"), &[dim])?,
                norm1_bias: dir.f32_span(&format!("{p}.norm1.bias"), &[dim])?,
                q_weight: dir.linear_span(&format!("{p}.attn.q_proj.weight"), dim, dim)?,
                q_bias: dir.f32_span(&format!("{p}.attn.q_proj.bias"), &[dim])?,
                k_weight: dir.linear_span(&format!("{p}.attn.k_proj.weight"), dim, dim)?,
                k_bias: dir.f32_span(&format!("{p}.attn.k_proj.bias"), &[dim])?,
                v_weight: dir.linear_span(&format!("{p}.attn.v_proj.weight"), dim, dim)?,
                v_bias: dir.f32_span(&format!("{p}.attn.v_proj.bias"), &[dim])?,
                proj_weight: dir.linear_span(&format!("{p}.attn.proj.weight"), dim, dim)?,
                proj_bias: dir.f32_span(&format!("{p}.attn.proj.bias"), &[dim])?,
                norm2_weight: dir.f32_span(&format!("{p}.norm2.weight"), &[dim])?,
                norm2_bias: dir.f32_span(&format!("{p}.norm2.bias"), &[dim])?,
                fc1_weight: dir.linear_span(&format!("{p}.mlp.fc1.weight"), mlp, dim)?,
                fc1_bias: dir.f32_span(&format!("{p}.mlp.fc1.bias"), &[mlp])?,
                fc2_weight: dir.linear_span(&format!("{p}.mlp.fc2.weight"), dim, mlp)?,
                fc2_bias: dir.f32_span(&format!("{p}.mlp.fc2.bias"), &[dim])?,
            });
        }

        let pool_norm_weight = dir.f32_span("head_pool.norm.weight", &[dim])?;
        let pool_norm_bias = dir.f32_span("head_pool.norm.bias", &[dim])?;
        let pool_q = dir.f32_span("head_pool.q", &[dim])?;
        let pool_pos_embed = dir.f32_span("head_pool.pos_embed", &[num_patches, dim])?;
        let pool_k_weight = dir.linear_span("head_pool.k_proj.weight", dim, dim)?;
        let pool_k_bias = dir.f32_span("head_pool.k_proj.bias", &[dim])?;
        let pool_v_weight = dir.linear_span("head_pool.v_proj.weight", dim, dim)?;
        let pool_v_bias = dir.f32_span("head_pool.v_proj.bias", &[dim])?;
        let pool_proj_weight = dir.linear_span("head_pool.proj.weight", dim, dim)?;
        let pool_proj_bias = dir.f32_span("head_pool.proj.bias", &[dim])?;

        let padded_classes = config.head_padded_classes;
        let head_weight = dir.linear_span("head.weight", padded_classes, dim)?;
        let head_bias = dir.f32_span("head.bias", &[padded_classes])?;

        let (window_rope_cos, window_rope_sin) = build_axial_rope_tables(
            head_dim,
            config.window_size,
            config.rope_pt as f32 / config.window_size as f32,
        );
        let grid = config.grid();
        let (global_rope_cos, global_rope_sin) =
            build_axial_rope_tables(head_dim, grid, config.rope_pt as f32 / grid as f32);

        Ok(Self {
            dir: dir.clone(),
            config,
            patch_weight,
            pos_embed_tiled,
            ln_pre_weight,
            ln_pre_bias,
            blocks,
            pool_norm_weight,
            pool_norm_bias,
            pool_q,
            pool_pos_embed,
            pool_k_weight,
            pool_k_bias,
            pool_v_weight,
            pool_v_bias,
            pool_proj_weight,
            pool_proj_bias,
            head_weight,
            head_bias,
            window_rope_cos,
            window_rope_sin,
            global_rope_cos,
            global_rope_sin,
            int8_attention,
        })
    }

    pub fn dir(&self) -> &ModelDir {
        &self.dir
    }

    pub fn config(&self) -> &PixaiTaggerConfig {
        &self.config
    }

    /// Encode pre-normalized `[batch * grid * grid, 3 * P * P]` patches to raw `[batch, num_classes]` logits.
    pub fn encode_patches_with_trace<F>(
        &self,
        patches: &[f32],
        batch: usize,
        mut trace: F,
    ) -> Result<Vec<f32>>
    where
        F: FnMut(&str, &[f32], &[usize]) -> Result<()>,
    {
        validate_model_isa(self.int8_attention)?;
        let cfg = &self.config;
        let dim = cfg.embed_dim;
        let mlp = cfg.mlp_hidden;
        let heads = cfg.num_heads;
        let head_dim = dim / heads;
        let grid = cfg.grid();
        let num_patches = cfg.num_patches();
        let patch_dim = cfg.patch_dim();
        let m = batch * num_patches;
        if batch == 0 || patches.len() != m * patch_dim {
            return Err(Error::new(format!(
                "pixai_tagger patches shape mismatch: got {} for batch={batch}",
                patches.len()
            )));
        }

        let mut x = ScratchVec::zeroed(m * dim);
        linear(
            patches,
            m,
            patch_dim,
            dim,
            self.dir.linear_weight(self.patch_weight),
            None,
            &mut x,
        );
        let pos_tiled = self.dir.f32_slice(self.pos_embed_tiled);
        for b in 0..batch {
            add_in_place(
                &mut x[b * num_patches * dim..(b + 1) * num_patches * dim],
                pos_tiled,
            );
        }
        let mut normed = ScratchVec::zeroed(m * dim);
        layer_norm(
            &x,
            m,
            dim,
            self.dir.f32_slice(self.ln_pre_weight),
            self.dir.f32_slice(self.ln_pre_bias),
            TAGGER_LN_EPS,
            &mut normed,
        );
        x.copy_from_slice(&normed);
        let token_shape = [batch, num_patches, dim];
        trace("tagger_ln_pre", &x, &token_shape)?;

        let mut win_buf = ScratchVec::zeroed(m * dim);
        let mut q = ScratchVec::zeroed(m * dim);
        let mut k = ScratchVec::zeroed(m * dim);
        let mut v = ScratchVec::zeroed(m * dim);
        let mut attn = ScratchVec::zeroed(m * dim);
        let mut proj = ScratchVec::zeroed(m * dim);
        let mut mlp_hidden = ScratchVec::zeroed(m * mlp);
        let mut attn_scratch = BatchAttentionScratch::default();
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();

        for (index, blk) in self.blocks.iter().enumerate() {
            crate::runtime::check_aborted()?;
            layer_norm(
                &x,
                m,
                dim,
                self.dir.f32_slice(blk.norm1_weight),
                self.dir.f32_slice(blk.norm1_bias),
                TAGGER_LN_EPS,
                &mut normed,
            );

            let (attn_in, attn_batch, attn_seq, rope_cos, rope_sin): (
                &[f32],
                usize,
                usize,
                &[f32],
                &[f32],
            ) = if blk.window > 0 {
                window_partition(&normed, batch, grid, blk.window, dim, &mut win_buf);
                let nw = grid / blk.window;
                (
                    &win_buf,
                    batch * nw * nw,
                    blk.window * blk.window,
                    &self.window_rope_cos,
                    &self.window_rope_sin,
                )
            } else {
                (
                    &normed,
                    batch,
                    num_patches,
                    &self.global_rope_cos,
                    &self.global_rope_sin,
                )
            };

            let mut qkv = [
                LinearPart {
                    out_dim: dim,
                    weight: self.dir.linear_weight(blk.q_weight),
                    bias: Some(self.dir.f32_slice(blk.q_bias)),
                    out: &mut q,
                },
                LinearPart {
                    out_dim: dim,
                    weight: self.dir.linear_weight(blk.k_weight),
                    bias: Some(self.dir.f32_slice(blk.k_bias)),
                    out: &mut k,
                },
                LinearPart {
                    out_dim: dim,
                    weight: self.dir.linear_weight(blk.v_weight),
                    bias: Some(self.dir.f32_slice(blk.v_bias)),
                    out: &mut v,
                },
            ];
            linear_fused(attn_in, m, dim, &mut qkv);

            apply_axial_rope_interleaved(
                &mut q, attn_batch, attn_seq, heads, head_dim, rope_cos, rope_sin,
            );
            apply_axial_rope_interleaved(
                &mut k, attn_batch, attn_seq, heads, head_dim, rope_cos, rope_sin,
            );

            bidirectional_batch_attention(
                &q,
                &k,
                &v,
                attn_batch,
                attn_seq,
                heads,
                head_dim,
                attn_scale,
                None,
                self.int8_attention,
                &mut attn_scratch,
                &mut attn,
            );

            linear(
                &attn,
                m,
                dim,
                dim,
                self.dir.linear_weight(blk.proj_weight),
                Some(self.dir.f32_slice(blk.proj_bias)),
                &mut proj,
            );

            if blk.window > 0 {
                window_unpartition_add(&proj, batch, grid, blk.window, dim, &mut x);
            } else {
                add_in_place(&mut x, &proj);
            }

            layer_norm(
                &x,
                m,
                dim,
                self.dir.f32_slice(blk.norm2_weight),
                self.dir.f32_slice(blk.norm2_bias),
                TAGGER_LN_EPS,
                &mut normed,
            );
            linear(
                &normed,
                m,
                dim,
                mlp,
                self.dir.linear_weight(blk.fc1_weight),
                Some(self.dir.f32_slice(blk.fc1_bias)),
                &mut mlp_hidden,
            );
            gelu_exact_in_place(&mut mlp_hidden);
            linear(
                &mlp_hidden,
                m,
                mlp,
                dim,
                self.dir.linear_weight(blk.fc2_weight),
                Some(self.dir.f32_slice(blk.fc2_bias)),
                &mut proj,
            );
            add_in_place(&mut x, &proj);
            trace(&format!("tagger_block_{index}"), &x, &token_shape)?;
        }

        // Single-query AttentionPool over all `num_patches` tokens (always FP32).
        layer_norm(
            &x,
            m,
            dim,
            self.dir.f32_slice(self.pool_norm_weight),
            self.dir.f32_slice(self.pool_norm_bias),
            TAGGER_LN_EPS,
            &mut normed,
        );
        let pool_pos = self.dir.f32_slice(self.pool_pos_embed);
        for b in 0..batch {
            add_in_place(
                &mut normed[b * num_patches * dim..(b + 1) * num_patches * dim],
                pool_pos,
            );
        }
        let mut pool_kv = [
            LinearPart {
                out_dim: dim,
                weight: self.dir.linear_weight(self.pool_k_weight),
                bias: Some(self.dir.f32_slice(self.pool_k_bias)),
                out: &mut k,
            },
            LinearPart {
                out_dim: dim,
                weight: self.dir.linear_weight(self.pool_v_weight),
                bias: Some(self.dir.f32_slice(self.pool_v_bias)),
                out: &mut v,
            },
        ];
        linear_fused(&normed, m, dim, &mut pool_kv);

        let pool_q = self.dir.f32_slice(self.pool_q);
        let mut pooled = ScratchVec::zeroed(batch * dim);
        let k_ref: &[f32] = &k;
        let v_ref: &[f32] = &v;
        let run_pool_head = |(idx, out_head): (usize, &mut [f32])| {
            let b = idx / heads;
            let h = idx % heads;
            let q_h = &pool_q[h * head_dim..(h + 1) * head_dim];
            let base = b * num_patches * dim;
            let mut scores = vec![0.0f32; num_patches];
            let mut max_s = f32::NEG_INFINITY;
            for t in 0..num_patches {
                let k_h = &k_ref[base + t * dim + h * head_dim..][..head_dim];
                let s = dot(q_h, k_h) * attn_scale;
                scores[t] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum = 0.0f32;
            for s in &mut scores {
                let e = crate::simd::float::fast_exp_scalar(*s - max_s);
                *s = e;
                sum += e;
            }
            let inv_sum = 1.0 / sum;
            out_head.fill(0.0);
            for t in 0..num_patches {
                let w = scores[t] * inv_sum;
                let v_h = &v_ref[base + t * dim + h * head_dim..][..head_dim];
                for d in 0..head_dim {
                    out_head[d] += w * v_h[d];
                }
            }
        };
        if crate::runtime::threads() > 1 {
            crate::runtime::install(|| {
                pooled
                    .par_chunks_exact_mut(head_dim)
                    .enumerate()
                    .with_max_len(1)
                    .for_each(run_pool_head);
            });
        } else {
            for item in pooled.chunks_exact_mut(head_dim).enumerate() {
                run_pool_head(item);
            }
        }

        let mut pool_proj = ScratchVec::zeroed(batch * dim);
        linear(
            &pooled,
            batch,
            dim,
            dim,
            self.dir.linear_weight(self.pool_proj_weight),
            Some(self.dir.f32_slice(self.pool_proj_bias)),
            &mut pool_proj,
        );
        trace("tagger_pool", &pool_proj, &[batch, dim])?;

        let padded_classes = cfg.head_padded_classes;
        let mut padded_logits = ScratchVec::zeroed(batch * padded_classes);
        linear(
            &pool_proj,
            batch,
            dim,
            padded_classes,
            self.dir.linear_weight(self.head_weight),
            Some(self.dir.f32_slice(self.head_bias)),
            &mut padded_logits,
        );

        let num_classes = cfg.num_classes;
        let mut logits = vec![0.0f32; batch * num_classes];
        for b in 0..batch {
            logits[b * num_classes..(b + 1) * num_classes].copy_from_slice(
                &padded_logits[b * padded_classes..b * padded_classes + num_classes],
            );
        }
        trace("tagger_logits", &logits, &[batch, num_classes])?;
        Ok(logits)
    }

    /// Encode a batch of `[batch, 3, img_size, img_size]` `u8` CHW letterboxed images into raw logits.
    pub fn encode_u8_chw_logits(&self, chw_batch: &[u8], batch: usize) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let mut patches = ScratchVec::zeroed(batch * cfg.num_patches() * cfg.patch_dim());
        patchify_tagger_u8_chw(chw_batch, batch, cfg.img_size, cfg.patch_size, &mut patches)?;
        self.encode_patches_with_trace(&patches, batch, |_, _, _| Ok(()))
    }

    /// Encode a batch of `[batch, 3, img_size, img_size]` `u8` CHW letterboxed images into sigmoid probabilities.
    pub fn encode_u8_chw_probs(&self, chw_batch: &[u8], batch: usize) -> Result<Vec<f32>> {
        let mut out = self.encode_u8_chw_logits(chw_batch, batch)?;
        sigmoid_in_place(&mut out);
        Ok(out)
    }
}
