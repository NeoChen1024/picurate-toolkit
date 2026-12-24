//! Blocked online-softmax attention and shared parallel schedulers (FP32 & INT8 across AVX2 & AVX512).

mod bidirectional;
mod core;
#[cfg(test)]
mod tests;
mod varlen;

pub use bidirectional::{BatchAttentionScratch, bidirectional_batch_attention};
pub use core::{
    attention_online, attention_online_packed, attention_online_stripe, reduce_split_kv_stripes,
};
pub use varlen::{VarlenAttentionScratch, varlen_gqa_attention};

use crate::arena::{ArenaPool, active_or_fallback_pool};
use crate::dispatch_int8_isa;
use crate::simd::int8::Int8Isa;
use std::sync::{Arc, Mutex};

pub(super) const QUERY_BLOCK: usize = 32;
pub(super) const KEY_BLOCK: usize = 32;

/// Choose a deterministic `Split-KV` factor for one item's `(head, q_block)` job from its own
/// `per_item_base_jobs` and `k_blocks` (`32`-key blocks), independent of thread count and batch shape (`RC-02`).
#[inline]
pub fn deterministic_kv_splits(per_item_base_jobs: usize, k_blocks: usize) -> usize {
    if per_item_base_jobs >= 64 || k_blocks < 4 {
        1
    } else {
        64usize
            .div_ceil(per_item_base_jobs.max(1))
            .clamp(2, (k_blocks / 2).min(8))
    }
}

/// Per-worker scratch for INT8 QK and PV attention.
#[derive(Default)]
pub struct Int8AttentionScratch {
    pub(super) q_i8: Vec<i8>,
    pub(super) q_abs: Vec<u8>,
    pub(super) q_scales: Vec<f32>,
    pub(super) q_sums: Vec<i32>,
    pub(super) k_packed: Vec<u8>,
    pub(super) k_scales: Vec<f32>,
    pub(super) k_mean: Vec<f32>,
    pub(super) p_buf: Vec<u8>,
    pub(super) p_abs: Vec<u8>,
    pub(super) p_scales: Vec<f32>,
}

/// Per-worker scratch for online-softmax attention.
#[derive(Default)]
pub struct AttentionWorkspace {
    pub scratch: Vec<f32>,
    pub int8: Int8AttentionScratch,
    pub gqa_q: Vec<f32>,
}

pub fn with_attention_workspace<R>(f: impl FnOnce(&mut AttentionWorkspace) -> R) -> R {
    struct Guard {
        ws: AttentionWorkspace,
        owner: Arc<Mutex<ArenaPool>>,
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            let ws = std::mem::take(&mut self.ws);
            if ws.scratch.capacity() > 0 {
                self.owner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .put_attn_workspace(ws);
            }
        }
    }
    let owner = active_or_fallback_pool();
    let ws = owner
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take_attn_workspace();
    let mut guard = Guard { ws, owner };
    f(&mut guard.ws)
}

#[derive(Clone, Copy)]
pub struct Int8PackedKeys<'a> {
    pub data: &'a [u8],
    pub scales: &'a [f32],
    pub panels: usize,
}

#[derive(Clone, Copy)]
pub struct Int8PackedValues<'a> {
    pub data: &'a [i8],
    pub scales: &'a [f32],
    pub colsums_128: &'a [f32],
    pub padded_head_dim: usize,
    pub blocks: usize,
}

#[derive(Clone, Copy)]
pub enum PrepackedKeys<'a> {
    Fp32 { data: &'a [f32], stride: usize },
    Int8(Int8PackedKeys<'a>),
}

#[derive(Clone, Copy)]
pub struct AttentionMask<'a> {
    pub valid: Option<&'a [u8]>,
    pub q_positions: Option<&'a [usize]>,
    pub k_positions: Option<&'a [usize]>,
    pub window: Option<usize>,
    pub int8_qk: bool,
}

impl AttentionMask<'_> {
    #[inline]
    pub(super) fn allows(&self, query_row: usize, key_row: usize) -> bool {
        if let Some(valid) = self.valid {
            if valid[key_row] == 0 {
                return false;
            }
        }
        if let Some(window) = self.window {
            let q_pos = self.q_positions.expect("sliding mask q positions")[query_row];
            let k_pos = self.k_positions.expect("sliding mask k positions")[key_row];
            if q_pos.abs_diff(k_pos) > window {
                return false;
            }
        }
        true
    }
}

#[inline]
pub fn attention_scratch_len(queries: usize, head_dim: usize) -> usize {
    queries * KEY_BLOCK + head_dim * (KEY_BLOCK + 16)
}

#[inline]
pub(super) fn padded_fp32_keys(keys: usize) -> usize {
    keys.next_multiple_of(16) + 16
}

#[inline]
pub(super) fn key_panels(keys: usize) -> usize {
    keys.div_ceil(16)
}

#[inline]
pub(super) fn value_blocks(keys: usize) -> usize {
    keys.div_ceil(32)
}

pub(super) fn pack_fp32_keys(
    k: &[f32],
    k_stride: usize,
    k_head_offset: usize,
    head_dim: usize,
    keys: usize,
    padded_keys: usize,
    out: &mut [f32],
) {
    out[..head_dim * padded_keys].fill(0.0);
    for kj in 0..keys {
        let src = &k[kj * k_stride + k_head_offset..kj * k_stride + k_head_offset + head_dim];
        for (d, &v) in src.iter().enumerate() {
            out[d * padded_keys + kj] = v;
        }
    }
}

pub(super) fn pack_fp32_values(
    v: &[f32],
    v_stride: usize,
    v_head_offset: usize,
    head_dim: usize,
    keys: usize,
    out: &mut [f32],
) {
    for kj in 0..keys {
        let src = &v[kj * v_stride + v_head_offset..kj * v_stride + v_head_offset + head_dim];
        out[kj * head_dim..(kj + 1) * head_dim].copy_from_slice(src);
    }
}

pub(super) fn compute_key_mean(
    k: &[f32],
    k_stride: usize,
    k_head_offset: usize,
    head_dim: usize,
    keys: usize,
    valid: Option<&[u8]>,
    mean: &mut [f32],
) -> bool {
    let mean = &mut mean[..head_dim];
    mean.fill(0.0);
    let mut count = 0usize;
    for j in 0..keys {
        if valid.is_some_and(|m| m[j] == 0) {
            continue;
        }
        let row = &k[j * k_stride + k_head_offset..j * k_stride + k_head_offset + head_dim];
        for (dst, &val) in mean.iter_mut().zip(row) {
            *dst += val;
        }
        count += 1;
    }
    if count == 0 {
        return false;
    }
    let inv = 1.0 / count as f32;
    for val in mean.iter_mut() {
        *val *= inv;
    }
    true
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pack_int8_keys_head(
    k: &[f32],
    k_stride: usize,
    k_head_offset: usize,
    head_dim: usize,
    keys: usize,
    valid: Option<&[u8]>,
    panels: usize,
    out: &mut [u8],
    scales: &mut [f32],
) {
    let _profile = crate::profile::scope(crate::profile::Phase::AttentionQuant);
    let panel_bytes = head_dim * 16;
    let mut stack_mean = [0.0f32; 512];
    let mut heap_mean = Vec::new();
    let mean_buf: &mut [f32] = if head_dim <= stack_mean.len() {
        &mut stack_mean[..head_dim]
    } else {
        heap_mean.resize(head_dim, 0.0);
        &mut heap_mean
    };
    dispatch_int8_isa!(isa => {
        if !compute_key_mean(k, k_stride, k_head_offset, head_dim, keys, valid, mean_buf) {
            out[..panels * panel_bytes].fill(zero_byte(&isa));
            scales[..panels].fill(1e-12);
            return;
        }
        for panel in 0..panels {
            unsafe {
                isa.pack_key_panel(
                    k,
                    k_stride,
                    k_head_offset,
                    head_dim,
                    keys,
                    valid,
                    mean_buf,
                    panel,
                    &mut out[panel * panel_bytes..(panel + 1) * panel_bytes],
                    &mut scales[panel],
                );
            }
        }
    });
}

#[inline(always)]
const fn zero_byte<I: Int8Isa>(_: &I) -> u8 {
    I::K_ZERO_BYTE
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pack_int8_values_head(
    v: &[f32],
    v_stride: usize,
    v_head_offset: usize,
    head_dim: usize,
    keys: usize,
    valid: Option<&[u8]>,
    blocks: usize,
    padded_head_dim: usize,
    out: &mut [i8],
    scales: &mut [f32],
    colsums_128: &mut [f32],
) {
    let _profile = crate::profile::scope(crate::profile::Phase::AttentionQuant);
    let block_bytes = 32 * padded_head_dim;
    dispatch_int8_isa!(isa => {
        for block in 0..blocks {
            unsafe {
                isa.pack_value_block(
                    v,
                    v_stride,
                    v_head_offset,
                    head_dim,
                    keys,
                    valid,
                    block,
                    padded_head_dim,
                    &mut out[block * block_bytes..(block + 1) * block_bytes],
                    &mut scales[block * padded_head_dim..(block + 1) * padded_head_dim],
                    &mut colsums_128[block * padded_head_dim..(block + 1) * padded_head_dim],
                );
            }
        }
    });
}

#[derive(Clone, Copy)]
pub(super) struct KvStripeJob {
    pub(super) job_idx: usize,
    pub(super) key_begin: usize,
    pub(super) key_end: usize,
}
