//! Blocked online-softmax attention and shared parallel schedulers (FP32 & INT8 across AVX2 & AVX512).

use crate::arena::{ArenaPool, active_or_fallback_pool};
use crate::ops::elementwise::{exp_rows_in_place, row_maxes, scatter_heads_row_major};
use crate::simd::float::FloatIsa;
use crate::simd::int8::Int8Isa;
use crate::{dispatch_float_isa, dispatch_int8_isa};
use rayon::prelude::*;
use std::sync::{Arc, Mutex};

const QUERY_BLOCK: usize = 32;
const KEY_BLOCK: usize = 32;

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
    q_i8: Vec<i8>,
    q_abs: Vec<u8>,
    q_scales: Vec<f32>,
    q_sums: Vec<i32>,
    k_packed: Vec<u8>,
    k_scales: Vec<f32>,
    k_mean: Vec<f32>,
    p_buf: Vec<u8>,
    p_abs: Vec<u8>,
    p_scales: Vec<f32>,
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
    fn allows(&self, query_row: usize, key_row: usize) -> bool {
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
fn padded_fp32_keys(keys: usize) -> usize {
    keys.next_multiple_of(16) + 16
}

#[inline]
fn key_panels(keys: usize) -> usize {
    keys.div_ceil(16)
}

#[inline]
fn value_blocks(keys: usize) -> usize {
    keys.div_ceil(32)
}

fn pack_fp32_keys(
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

fn pack_fp32_values(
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

fn compute_key_mean(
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
fn pack_int8_keys_head(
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
fn pack_int8_values_head(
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

/// Single-pass online-softmax attention over one query block (`queries <= 32`) without prepacked K/V.
#[allow(clippy::too_many_arguments)]
pub fn attention_online(
    q: &[f32],
    q_stride: usize,
    q_head_offset: usize,
    k: &[f32],
    k_stride: usize,
    k_head_offset: usize,
    v: &[f32],
    v_stride: usize,
    v_head_offset: usize,
    head_dim: usize,
    queries: usize,
    keys: usize,
    scale: f32,
    mask: AttentionMask<'_>,
    out: &mut [f32],
    out_stride: usize,
    out_head_offset: usize,
    scratch: &mut [f32],
    int8_scratch: &mut Int8AttentionScratch,
) {
    attention_online_internal(
        q,
        q_stride,
        q_head_offset,
        k,
        k_stride,
        k_head_offset,
        None,
        None,
        v,
        v_stride,
        v_head_offset,
        head_dim,
        queries,
        keys,
        0,
        keys,
        true,
        scale,
        mask,
        out,
        out_stride,
        out_head_offset,
        scratch,
        int8_scratch,
    );
}

/// Unnormalized online-softmax stripe `[key_begin..key_end)` (`key_begin % 32 == 0`) for Split-KV.
#[allow(clippy::too_many_arguments)]
pub fn attention_online_stripe(
    q: &[f32],
    q_stride: usize,
    q_head_offset: usize,
    k: &[f32],
    k_stride: usize,
    k_head_offset: usize,
    prepacked_keys: Option<PrepackedKeys<'_>>,
    prepacked_values: Option<Int8PackedValues<'_>>,
    v: &[f32],
    v_stride: usize,
    v_head_offset: usize,
    head_dim: usize,
    queries: usize,
    keys: usize,
    key_begin: usize,
    key_end: usize,
    scale: f32,
    mask: AttentionMask<'_>,
    out: &mut [f32],
    out_stride: usize,
    out_head_offset: usize,
    scratch: &mut [f32],
    int8_scratch: &mut Int8AttentionScratch,
) -> ([f32; QUERY_BLOCK], [f32; QUERY_BLOCK]) {
    attention_online_internal(
        q,
        q_stride,
        q_head_offset,
        k,
        k_stride,
        k_head_offset,
        prepacked_keys,
        prepacked_values,
        v,
        v_stride,
        v_head_offset,
        head_dim,
        queries,
        keys,
        key_begin,
        key_end,
        false,
        scale,
        mask,
        out,
        out_stride,
        out_head_offset,
        scratch,
        int8_scratch,
    )
}

/// Deterministically combine `splits` partial online-softmax stripes in fixed `0..splits` order.
#[allow(clippy::too_many_arguments)]
pub fn reduce_split_kv_stripes(
    partial_outs: &[f32],
    stripe_stride: usize,
    partial_maxes: &[[f32; QUERY_BLOCK]],
    partial_sums: &[[f32; QUERY_BLOCK]],
    queries: usize,
    head_dim: usize,
    dst: &mut [f32],
    dst_stride: usize,
) {
    let splits = partial_maxes.len();
    debug_assert_eq!(splits, partial_sums.len());
    for qi in 0..queries {
        let dst_row = &mut dst[qi * dst_stride..qi * dst_stride + head_dim];
        let mut m_global = f32::NEG_INFINITY;
        for s in 0..splits {
            if partial_sums[s][qi] > 0.0 && partial_maxes[s][qi] > m_global {
                m_global = partial_maxes[s][qi];
            }
        }
        if !m_global.is_finite() {
            dst_row.fill(0.0);
            continue;
        }
        dst_row.fill(0.0);
        let mut l_global = 0.0f32;
        for s in 0..splits {
            let l_s = partial_sums[s][qi];
            if l_s <= 0.0 || !partial_maxes[s][qi].is_finite() {
                continue;
            }
            let w = (partial_maxes[s][qi] - m_global).exp();
            l_global += l_s * w;
            let base = s * stripe_stride + qi * head_dim;
            let src = &partial_outs[base..base + head_dim];
            for d in 0..head_dim {
                dst_row[d] += w * src[d];
            }
        }
        if l_global > 0.0 && l_global.is_finite() {
            let inv = 1.0 / l_global;
            for val in dst_row.iter_mut() {
                *val *= inv;
            }
        } else {
            dst_row.fill(0.0);
        }
    }
}

/// Online-softmax attention reading from prepacked FP32 or INT8 K/V buffers.
#[allow(clippy::too_many_arguments)]
pub fn attention_online_packed(
    q: &[f32],
    q_stride: usize,
    q_head_offset: usize,
    k: &[f32],
    k_stride: usize,
    k_head_offset: usize,
    prepacked_keys: PrepackedKeys<'_>,
    prepacked_values: Option<Int8PackedValues<'_>>,
    v: &[f32],
    v_stride: usize,
    v_head_offset: usize,
    head_dim: usize,
    queries: usize,
    keys: usize,
    scale: f32,
    mask: AttentionMask<'_>,
    out: &mut [f32],
    out_stride: usize,
    out_head_offset: usize,
    scratch: &mut [f32],
    int8_scratch: &mut Int8AttentionScratch,
) {
    attention_online_internal(
        q,
        q_stride,
        q_head_offset,
        k,
        k_stride,
        k_head_offset,
        Some(prepacked_keys),
        prepacked_values,
        v,
        v_stride,
        v_head_offset,
        head_dim,
        queries,
        keys,
        0,
        keys,
        true,
        scale,
        mask,
        out,
        out_stride,
        out_head_offset,
        scratch,
        int8_scratch,
    );
}

#[allow(clippy::too_many_arguments)]
fn attention_online_internal(
    q: &[f32],
    q_stride: usize,
    q_head_offset: usize,
    k: &[f32],
    k_stride: usize,
    k_head_offset: usize,
    prepacked_keys: Option<PrepackedKeys<'_>>,
    prepacked_values: Option<Int8PackedValues<'_>>,
    v: &[f32],
    v_stride: usize,
    v_head_offset: usize,
    head_dim: usize,
    queries: usize,
    keys: usize,
    key_begin: usize,
    key_end: usize,
    finalize_norm: bool,
    scale: f32,
    mask: AttentionMask<'_>,
    out: &mut [f32],
    out_stride: usize,
    out_head_offset: usize,
    scratch: &mut [f32],
    int8_scratch: &mut Int8AttentionScratch,
) -> ([f32; QUERY_BLOCK], [f32; QUERY_BLOCK]) {
    assert!(head_dim > 0 && queries <= QUERY_BLOCK);
    debug_assert_eq!(key_begin % KEY_BLOCK, 0);
    let stripe_end = key_end.min(keys);
    if queries == 0 || keys == 0 || key_begin >= stripe_end {
        for qi in 0..queries {
            out[qi * out_stride + out_head_offset..qi * out_stride + out_head_offset + head_dim]
                .fill(0.0);
        }
        return ([f32::NEG_INFINITY; QUERY_BLOCK], [0.0f32; QUERY_BLOCK]);
    }
    let score_scratch_len = queries * KEY_BLOCK;
    assert!(scratch.len() >= score_scratch_len + head_dim * (KEY_BLOCK + 16));

    let use_int8 = mask.int8_qk && head_dim % 4 == 0;
    let prepacked_fp32 = match prepacked_keys {
        Some(PrepackedKeys::Fp32 { data, stride }) => Some((data, stride)),
        _ => None,
    };
    let prepacked_int8 = match prepacked_keys {
        Some(PrepackedKeys::Int8(k8)) if use_int8 => Some(k8),
        _ => None,
    };
    let prepacked_values = prepacked_values.filter(|_| use_int8);
    let use_int8_pv = prepacked_values.is_some();

    if use_int8 {
        let _p = crate::profile::scope(crate::profile::Phase::AttentionQuant);
        #[inline]
        fn qk_mr_of<I: crate::simd::int8::Int8Isa>(_: I) -> usize {
            I::QK_MR
        }
        #[inline]
        fn pv_mr_of<I: crate::simd::int8::Int8Isa>(_: I) -> usize {
            I::PV_MR
        }
        let qk_mr = dispatch_int8_isa!(isa => { qk_mr_of(isa) });
        let padded_q = queries.next_multiple_of(qk_mr);
        int8_scratch.q_i8.resize(padded_q * head_dim, 0);
        int8_scratch.q_abs.resize(padded_q * head_dim, 0);
        int8_scratch.q_scales.resize(padded_q, 0.0);
        int8_scratch.q_sums.resize(padded_q, 0);
        let Int8AttentionScratch {
            q_i8,
            q_abs,
            q_scales,
            q_sums,
            ..
        } = &mut *int8_scratch;
        dispatch_int8_isa!(isa => {
            unsafe {
                isa.quantize_queries(
                    q,
                    q_stride,
                    q_head_offset,
                    head_dim,
                    queries,
                    q_i8,
                    q_abs,
                    q_scales,
                    q_sums,
                );
            }
        });
        int8_scratch.q_i8[queries * head_dim..padded_q * head_dim].fill(0);
        int8_scratch.q_abs[queries * head_dim..padded_q * head_dim].fill(0);
        int8_scratch.q_scales[queries..padded_q].fill(0.0);
        int8_scratch.q_sums[queries..padded_q].fill(0);

        if use_int8_pv {
            let pv_mr = dispatch_int8_isa!(isa => { pv_mr_of(isa) });
            let padded_pv_q = queries.next_multiple_of(pv_mr);
            int8_scratch.p_buf.resize(padded_pv_q * 32, 0);
            int8_scratch.p_abs.resize(padded_pv_q * 32, 0);
            int8_scratch.p_scales.resize(padded_pv_q, 0.0);
            int8_scratch.p_buf[queries * 32..padded_pv_q * 32].fill(0);
            int8_scratch.p_abs[queries * 32..padded_pv_q * 32].fill(0);
            int8_scratch.p_scales[queries..padded_pv_q].fill(0.0);
        }

        if prepacked_int8.is_none() {
            int8_scratch.k_mean.resize(head_dim, 0.0);
            compute_key_mean(
                k,
                k_stride,
                k_head_offset,
                head_dim,
                keys,
                mask.valid,
                &mut int8_scratch.k_mean[..head_dim],
            );
        }
    }

    for qi in 0..queries {
        out[qi * out_stride + out_head_offset..qi * out_stride + out_head_offset + head_dim]
            .fill(0.0);
    }

    let mut row_max = [f32::NEG_INFINITY; QUERY_BLOCK];
    let mut row_sum = [0.0f32; QUERY_BLOCK];
    let mut row_alpha = [1.0f32; QUERY_BLOCK];
    let mut exp_shifts = [0.0f32; QUERY_BLOCK];
    let mut exp_active = [false; QUERY_BLOCK];
    let mut block_sums = [0.0f32; QUERY_BLOCK];
    let mut block_maxes = [f32::NEG_INFINITY; QUERY_BLOCK];

    let (q_min_pos, q_max_pos) = if mask.window.is_some() {
        let qp = mask.q_positions.expect("sliding mask q positions");
        let mut lo = qp[0];
        let mut hi = qp[0];
        for &pos in &qp[1..queries] {
            lo = lo.min(pos);
            hi = hi.max(pos);
        }
        (lo, hi)
    } else {
        (0, 0)
    };

    let mut key_start = key_begin;
    while key_start < stripe_end {
        let key_count = (stripe_end - key_start).min(KEY_BLOCK);
        let valid_keys = mask.valid.map(|v| &v[key_start..key_start + key_count]);
        if !valid_keys.is_none_or(|v| v.iter().any(|&b| b != 0)) {
            key_start += key_count;
            continue;
        }
        let valid_all = valid_keys.is_none_or(|v| v.iter().all(|&b| b != 0));
        let mut window_all = true;
        if let Some(window) = mask.window {
            let kp = mask.k_positions.expect("sliding mask k positions");
            let mut k_min = kp[key_start];
            let mut k_max = k_min;
            for &pos in &kp[key_start + 1..key_start + key_count] {
                k_min = k_min.min(pos);
                k_max = k_max.max(pos);
            }
            let max_dist = q_max_pos
                .saturating_sub(k_min)
                .max(k_max.saturating_sub(q_min_pos));
            if max_dist > window {
                let min_dist = if q_max_pos < k_min {
                    k_min - q_max_pos
                } else if k_max < q_min_pos {
                    q_min_pos - k_max
                } else {
                    0
                };
                if min_dist > window {
                    key_start += key_count;
                    continue;
                }
                window_all = false;
            }
        }
        let need_mask = !valid_all || !window_all;

        if use_int8 && prepacked_int8.is_none() {
            let _p = crate::profile::scope(crate::profile::Phase::AttentionQuant);
            let panels = key_panels(key_count);
            let bytes = panels * head_dim * 16;
            int8_scratch.k_packed.resize(bytes, 0);
            int8_scratch.k_scales.resize(panels, 0.0);
            let Int8AttentionScratch {
                k_packed,
                k_scales,
                k_mean,
                ..
            } = &mut *int8_scratch;
            dispatch_int8_isa!(isa => {
                for p in 0..panels {
                    unsafe {
                        isa.pack_key_panel(
                            &k[key_start * k_stride..],
                            k_stride,
                            k_head_offset,
                            head_dim,
                            key_count,
                            valid_keys,
                            &k_mean[..head_dim],
                            p,
                            &mut k_packed[p * head_dim * 16..(p + 1) * head_dim * 16],
                            &mut k_scales[p],
                        );
                    }
                }
            });
        }

        let (score_scratch, k_scratch) = scratch.split_at_mut(score_scratch_len);
        let score_block = &mut score_scratch[..queries * key_count];
        {
            let _p = crate::profile::scope(crate::profile::Phase::AttentionScores);
            if use_int8 {
                let (k_data, k_scales) = if let Some(k8) = prepacked_int8 {
                    let p_off = key_start / 16;
                    let p_cnt = key_panels(key_count);
                    let pb = head_dim * 16;
                    (
                        &k8.data[p_off * pb..(p_off + p_cnt) * pb],
                        &k8.scales[p_off..p_off + p_cnt],
                    )
                } else {
                    (&int8_scratch.k_packed[..], &int8_scratch.k_scales[..])
                };
                dispatch_int8_isa!(isa => {
                    unsafe {
                        isa.qk_panels(
                            &int8_scratch.q_i8,
                            &int8_scratch.q_abs,
                            head_dim,
                            &int8_scratch.q_scales,
                            &int8_scratch.q_sums,
                            k_data,
                            k_scales,
                            head_dim,
                            queries,
                            key_count,
                            score_block,
                            key_count,
                        );
                    }
                });
            } else if let Some((pk, pk_stride)) = prepacked_fp32 {
                dispatch_float_isa!(isa => {
                    unsafe {
                        isa.qk_prepacked(
                            q.as_ptr().add(q_head_offset),
                            q_stride,
                            pk.as_ptr().add(key_start),
                            pk_stride,
                            head_dim,
                            queries,
                            key_count,
                            score_block.as_mut_ptr(),
                            key_count,
                        );
                    }
                });
            } else {
                let padded = padded_fp32_keys(key_count);
                pack_fp32_keys(
                    &k[key_start * k_stride..],
                    k_stride,
                    k_head_offset,
                    head_dim,
                    key_count,
                    padded,
                    k_scratch,
                );
                dispatch_float_isa!(isa => {
                    unsafe {
                        isa.qk_prepacked(
                            q.as_ptr().add(q_head_offset),
                            q_stride,
                            k_scratch.as_ptr(),
                            padded,
                            head_dim,
                            queries,
                            key_count,
                            score_block.as_mut_ptr(),
                            key_count,
                        );
                    }
                });
            }
        }

        if !need_mask {
            if scale != 1.0 {
                for s in score_block.iter_mut() {
                    *s *= scale;
                }
            }
            row_maxes(score_block, queries, key_count, &mut block_maxes[..queries]);
        }
        for qi in 0..queries {
            let mut bmax = block_maxes[qi];
            if need_mask {
                let row = &mut score_block[qi * key_count..(qi + 1) * key_count];
                bmax = f32::NEG_INFINITY;
                for (kj, s) in row.iter_mut().enumerate() {
                    if mask.allows(qi, key_start + kj) {
                        if scale != 1.0 {
                            *s *= scale;
                        }
                        bmax = bmax.max(*s);
                    } else {
                        *s = f32::NEG_INFINITY;
                    }
                }
            }
            block_maxes[qi] = bmax;
            exp_active[qi] = bmax != f32::NEG_INFINITY;
            if !exp_active[qi] {
                row_alpha[qi] = 1.0;
                continue;
            }
            let old = row_max[qi];
            let new_max = if old == f32::NEG_INFINITY {
                bmax
            } else {
                old.max(bmax)
            };
            row_alpha[qi] = if old == f32::NEG_INFINITY {
                0.0
            } else if old == new_max {
                1.0
            } else {
                (old - new_max).exp()
            };
            row_max[qi] = new_max;
            exp_shifts[qi] = new_max;
        }

        {
            let _p = crate::profile::scope(crate::profile::Phase::AttentionSoftmax);
            if use_int8_pv {
                let Int8AttentionScratch {
                    p_buf,
                    p_abs,
                    p_scales,
                    ..
                } = &mut *int8_scratch;
                dispatch_int8_isa!(isa => {
                    unsafe {
                        isa.exp_rows_quant_p(
                            score_block,
                            queries,
                            key_count,
                            &exp_shifts[..queries],
                            &block_maxes[..queries],
                            &exp_active[..queries],
                            need_mask,
                            p_buf,
                            p_abs,
                            p_scales,
                            &mut block_sums[..queries],
                        );
                    }
                });
                for qi in 0..queries {
                    if exp_active[qi] {
                        row_sum[qi] = row_sum[qi] * row_alpha[qi] + block_sums[qi];
                    }
                }
            } else {
                exp_rows_in_place(
                    score_block,
                    queries,
                    key_count,
                    &exp_shifts[..queries],
                    &exp_active[..queries],
                    &mut block_sums[..queries],
                );
                for qi in 0..queries {
                    if exp_active[qi] {
                        row_sum[qi] = row_sum[qi] * row_alpha[qi] + block_sums[qi];
                    }
                    let alpha = row_alpha[qi];
                    if alpha != 1.0 && alpha != 0.0 {
                        let row = &mut out[qi * out_stride + out_head_offset
                            ..qi * out_stride + out_head_offset + head_dim];
                        for val in row.iter_mut() {
                            *val *= alpha;
                        }
                    }
                }
            }
        }

        {
            let _p = crate::profile::scope(crate::profile::Phase::AttentionValues);
            if use_int8_pv {
                let pv = prepacked_values.expect("checked use_int8_pv");
                let blk = key_start / 32;
                let block_bytes = 32 * pv.padded_head_dim;
                let scale_off = blk * pv.padded_head_dim;
                dispatch_int8_isa!(isa => {
                    unsafe {
                        isa.pv_block(
                            &int8_scratch.p_buf,
                            &int8_scratch.p_abs,
                            &int8_scratch.p_scales,
                            &row_alpha[..queries],
                            pv.data.as_ptr().add(blk * block_bytes),
                            pv.scales.as_ptr().add(scale_off),
                            pv.colsums_128.as_ptr().add(scale_off),
                            pv.padded_head_dim,
                            head_dim,
                            queries,
                            key_count,
                            out,
                            out_stride,
                            out_head_offset,
                        );
                    }
                });
            } else {
                dispatch_float_isa!(isa => {
                    unsafe {
                        isa.pv_block(
                            score_block.as_ptr(),
                            key_count,
                            v.as_ptr().add(key_start * v_stride + v_head_offset),
                            v_stride,
                            head_dim,
                            queries,
                            key_count,
                            out.as_mut_ptr().add(out_head_offset),
                            out_stride,
                            true,
                        );
                    }
                });
            }
        }
        key_start += key_count;
    }

    if finalize_norm {
        for qi in 0..queries {
            let row = &mut out
                [qi * out_stride + out_head_offset..qi * out_stride + out_head_offset + head_dim];
            let sum = row_sum[qi];
            if sum > 0.0 && sum.is_finite() {
                let inv = 1.0 / sum;
                for val in row.iter_mut() {
                    *val *= inv;
                }
            } else {
                row.fill(0.0);
            }
        }
    }
    (row_max, row_sum)
}

// ============================================================================
// High-level shared multi-head attention schedulers (deduplicating all 4 towers)
// ============================================================================

#[derive(Clone, Copy)]
struct BatchAttnJob {
    batch_index: usize,
    head: usize,
    qb: usize,
    qcount: usize,
}

/// Reusable cross-layer buffer set for uniform-length `[batch, seq_len, hidden]` MHA towers
/// (SigLIP2 text, SigLIP2 vision, EmbeddingGemma 2 vision).
#[derive(Default)]
pub struct BatchAttentionScratch {
    head_out: Vec<f32>,
    stripe_out: Vec<f32>,
    stripe_max: Vec<[f32; QUERY_BLOCK]>,
    stripe_sum: Vec<[f32; QUERY_BLOCK]>,
    stripes: Vec<KvStripeJob>,
    fp32_k: Vec<f32>,
    fp32_v: Vec<f32>,
    int8_k: Vec<u8>,
    int8_k_scales: Vec<f32>,
    int8_v: Vec<i8>,
    int8_v_scales: Vec<f32>,
    int8_v_colsums128: Vec<f32>,
    jobs: Vec<BatchAttnJob>,
}

/// Execute multi-head bidirectional attention over `[batch, seq_len, hidden]` (`hidden = heads * head_dim`),
/// flattening `(batch, head, 32-query block)` jobs across the worker pool in both FP32 and INT8 modes.
#[allow(clippy::too_many_arguments)]
pub fn bidirectional_batch_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch: usize,
    seq_len: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
    valid_mask: Option<&[u8]>,
    int8_mode: bool,
    scratch: &mut BatchAttentionScratch,
    out: &mut [f32],
) {
    let hidden = heads * head_dim;
    let total_tokens = batch * seq_len;
    assert_eq!(q.len(), total_tokens * hidden);
    assert_eq!(k.len(), total_tokens * hidden);
    assert_eq!(v.len(), total_tokens * hidden);
    assert_eq!(out.len(), total_tokens * hidden);
    if let Some(mask) = valid_mask {
        assert_eq!(mask.len(), total_tokens);
    }
    if total_tokens == 0 || hidden == 0 {
        return;
    }

    let instances = batch * heads;
    let use_int8 = int8_mode && head_dim % 4 == 0;
    scratch
        .head_out
        .resize(heads * total_tokens * head_dim, 0.0);

    let fp32_key_cols = padded_fp32_keys(seq_len);
    let fp32_k_per_head = head_dim * fp32_key_cols;
    let fp32_v_per_head = seq_len * head_dim;

    let k_panels = key_panels(seq_len);
    let k_bytes_per_head = k_panels * head_dim * 16;
    let padded_hd = head_dim.next_multiple_of(16);
    let v_blocks = value_blocks(seq_len);
    let v_bytes_per_head = v_blocks * 32 * padded_hd;
    let v_meta_per_head = v_blocks * padded_hd;

    if use_int8 {
        scratch.int8_k.resize(instances * k_bytes_per_head, 0);
        scratch.int8_k_scales.resize(instances * k_panels, 0.0);
        scratch.int8_v.resize(instances * v_bytes_per_head, 0);
        scratch
            .int8_v_scales
            .resize(instances * v_meta_per_head, 0.0);
        scratch
            .int8_v_colsums128
            .resize(instances * v_meta_per_head, 0.0);

        let pack_one = |inst: usize,
                        kd: &mut [u8],
                        ks: &mut [f32],
                        vd: &mut [i8],
                        vs: &mut [f32],
                        vcs: &mut [f32]| {
            let b = inst / heads;
            let head = inst % heads;
            let base = b * seq_len * hidden;
            let valid = valid_mask.map(|m| &m[b * seq_len..(b + 1) * seq_len]);
            pack_int8_keys_head(
                &k[base..base + seq_len * hidden],
                hidden,
                head * head_dim,
                head_dim,
                seq_len,
                valid,
                k_panels,
                kd,
                ks,
            );
            pack_int8_values_head(
                &v[base..base + seq_len * hidden],
                hidden,
                head * head_dim,
                head_dim,
                seq_len,
                valid,
                v_blocks,
                padded_hd,
                vd,
                vs,
                vcs,
            );
        };

        if crate::runtime::threads() > 1 && instances > 1 {
            crate::runtime::install(|| {
                scratch
                    .int8_k
                    .par_chunks_mut(k_bytes_per_head)
                    .zip(scratch.int8_k_scales.par_chunks_mut(k_panels))
                    .zip(scratch.int8_v.par_chunks_mut(v_bytes_per_head))
                    .zip(scratch.int8_v_scales.par_chunks_mut(v_meta_per_head))
                    .zip(scratch.int8_v_colsums128.par_chunks_mut(v_meta_per_head))
                    .enumerate()
                    .for_each(|(inst, ((((kd, ks), vd), vs), vcs))| {
                        pack_one(inst, kd, ks, vd, vs, vcs);
                    });
            });
        } else {
            for inst in 0..instances {
                pack_one(
                    inst,
                    &mut scratch.int8_k[inst * k_bytes_per_head..(inst + 1) * k_bytes_per_head],
                    &mut scratch.int8_k_scales[inst * k_panels..(inst + 1) * k_panels],
                    &mut scratch.int8_v[inst * v_bytes_per_head..(inst + 1) * v_bytes_per_head],
                    &mut scratch.int8_v_scales
                        [inst * v_meta_per_head..(inst + 1) * v_meta_per_head],
                    &mut scratch.int8_v_colsums128
                        [inst * v_meta_per_head..(inst + 1) * v_meta_per_head],
                );
            }
        }
    } else {
        scratch.fp32_k.resize(instances * fp32_k_per_head, 0.0);
        scratch.fp32_v.resize(instances * fp32_v_per_head, 0.0);
        let pack_one = |inst: usize, kd: &mut [f32], vd: &mut [f32]| {
            let b = inst / heads;
            let head = inst % heads;
            let base = b * seq_len * hidden;
            pack_fp32_keys(
                &k[base..base + seq_len * hidden],
                hidden,
                head * head_dim,
                head_dim,
                seq_len,
                fp32_key_cols,
                kd,
            );
            pack_fp32_values(
                &v[base..base + seq_len * hidden],
                hidden,
                head * head_dim,
                head_dim,
                seq_len,
                vd,
            );
        };
        if crate::runtime::threads() > 1 && instances > 1 && total_tokens >= 32 {
            crate::runtime::install(|| {
                scratch
                    .fp32_k
                    .par_chunks_mut(fp32_k_per_head)
                    .zip(scratch.fp32_v.par_chunks_mut(fp32_v_per_head))
                    .enumerate()
                    .for_each(|(inst, (kd, vd))| pack_one(inst, kd, vd));
            });
        } else {
            for inst in 0..instances {
                pack_one(
                    inst,
                    &mut scratch.fp32_k[inst * fp32_k_per_head..(inst + 1) * fp32_k_per_head],
                    &mut scratch.fp32_v[inst * fp32_v_per_head..(inst + 1) * fp32_v_per_head],
                );
            }
        }
    }

    scratch.jobs.clear();
    for b in 0..batch {
        for head in 0..heads {
            let mut qb = 0usize;
            while qb < seq_len {
                let qcount = (seq_len - qb).min(QUERY_BLOCK);
                scratch.jobs.push(BatchAttnJob {
                    batch_index: b,
                    head,
                    qb,
                    qcount,
                });
                qb += qcount;
            }
        }
    }

    let head_out_ptr = scratch.head_out.as_mut_ptr() as usize;
    let fp32_k = &scratch.fp32_k;
    let fp32_v = &scratch.fp32_v;
    let int8_k = &scratch.int8_k;
    let int8_ks = &scratch.int8_k_scales;
    let int8_v = &scratch.int8_v;
    let int8_vs = &scratch.int8_v_scales;
    let int8_vcs = &scratch.int8_v_colsums128;

    let run_job_range = |job: &BatchAttnJob,
                         key_begin: usize,
                         key_end: usize,
                         finalize: bool,
                         out_slice: &mut [f32]|
     -> ([f32; QUERY_BLOCK], [f32; QUERY_BLOCK]) {
        let inst = job.batch_index * heads + job.head;
        let b = job.batch_index;
        let head = job.head;
        let token_base = b * seq_len;
        let q_batch = &q[token_base * hidden..(token_base + seq_len) * hidden];
        let k_batch = &k[token_base * hidden..(token_base + seq_len) * hidden];
        let v_batch = &v[token_base * hidden..(token_base + seq_len) * hidden];
        let valid = valid_mask.map(|m| &m[token_base..token_base + seq_len]);
        with_attention_workspace(|ws| {
            let need = attention_scratch_len(QUERY_BLOCK, head_dim);
            if ws.scratch.len() < need {
                ws.scratch.resize(need, 0.0);
            }
            let mask = AttentionMask {
                valid,
                q_positions: None,
                k_positions: None,
                window: None,
                int8_qk: use_int8,
            };
            if use_int8 {
                attention_online_internal(
                    &q_batch[job.qb * hidden..],
                    hidden,
                    head * head_dim,
                    k_batch,
                    hidden,
                    head * head_dim,
                    Some(PrepackedKeys::Int8(Int8PackedKeys {
                        data: &int8_k[inst * k_bytes_per_head..(inst + 1) * k_bytes_per_head],
                        scales: &int8_ks[inst * k_panels..(inst + 1) * k_panels],
                        panels: k_panels,
                    })),
                    Some(Int8PackedValues {
                        data: &int8_v[inst * v_bytes_per_head..(inst + 1) * v_bytes_per_head],
                        scales: &int8_vs[inst * v_meta_per_head..(inst + 1) * v_meta_per_head],
                        colsums_128: &int8_vcs
                            [inst * v_meta_per_head..(inst + 1) * v_meta_per_head],
                        padded_head_dim: padded_hd,
                        blocks: v_blocks,
                    }),
                    v_batch,
                    hidden,
                    head * head_dim,
                    head_dim,
                    job.qcount,
                    seq_len,
                    key_begin,
                    key_end,
                    finalize,
                    scale,
                    mask,
                    out_slice,
                    head_dim,
                    0,
                    &mut ws.scratch[..need],
                    &mut ws.int8,
                )
            } else {
                attention_online_internal(
                    &q_batch[job.qb * hidden..],
                    hidden,
                    head * head_dim,
                    k_batch,
                    hidden,
                    head * head_dim,
                    Some(PrepackedKeys::Fp32 {
                        data: &fp32_k[inst * fp32_k_per_head..(inst + 1) * fp32_k_per_head],
                        stride: fp32_key_cols,
                    }),
                    None,
                    &fp32_v[inst * fp32_v_per_head..(inst + 1) * fp32_v_per_head],
                    head_dim,
                    0,
                    head_dim,
                    job.qcount,
                    seq_len,
                    key_begin,
                    key_end,
                    finalize,
                    scale,
                    mask,
                    out_slice,
                    head_dim,
                    0,
                    &mut ws.scratch[..need],
                    &mut ws.int8,
                )
            }
        })
    };

    let threads = crate::runtime::threads();
    let k_blocks = seq_len.div_ceil(KEY_BLOCK);
    let per_item_jobs = heads.saturating_mul(seq_len.div_ceil(QUERY_BLOCK));
    let splits = deterministic_kv_splits(per_item_jobs, k_blocks);
    if splits > 1 && !scratch.jobs.is_empty() {
        let block_elems = QUERY_BLOCK * head_dim;
        scratch.stripes.clear();
        for job_idx in 0..scratch.jobs.len() {
            for s in 0..splits {
                let b0 = s * k_blocks / splits;
                let b1 = (s + 1) * k_blocks / splits;
                scratch.stripes.push(KvStripeJob {
                    job_idx,
                    key_begin: b0 * KEY_BLOCK,
                    key_end: (b1 * KEY_BLOCK).min(seq_len),
                });
            }
        }
        let n_stripes = scratch.stripes.len();
        scratch.stripe_out.resize(n_stripes * block_elems, 0.0);
        scratch
            .stripe_max
            .resize(n_stripes, [f32::NEG_INFINITY; QUERY_BLOCK]);
        scratch.stripe_sum.resize(n_stripes, [0.0f32; QUERY_BLOCK]);

        let jobs_ref = &scratch.jobs;
        let stripes_ref = &scratch.stripes;
        let stripe_out_slice = &mut scratch.stripe_out;
        let stripe_max_slice = &mut scratch.stripe_max;
        let stripe_sum_slice = &mut scratch.stripe_sum;
        if threads > 1 && n_stripes > 1 {
            crate::runtime::install(|| {
                stripes_ref
                    .par_iter()
                    .zip(stripe_out_slice.par_chunks_mut(block_elems))
                    .zip(stripe_max_slice.par_iter_mut())
                    .zip(stripe_sum_slice.par_iter_mut())
                    .for_each(|(((stripe, dst), smax), ssum)| {
                        let job = &jobs_ref[stripe.job_idx];
                        let (m, l) =
                            run_job_range(job, stripe.key_begin, stripe.key_end, false, dst);
                        *smax = m;
                        *ssum = l;
                    });
            });
        } else {
            for (((stripe, dst), smax), ssum) in stripes_ref
                .iter()
                .zip(stripe_out_slice.chunks_exact_mut(block_elems))
                .zip(stripe_max_slice.iter_mut())
                .zip(stripe_sum_slice.iter_mut())
            {
                let job = &jobs_ref[stripe.job_idx];
                let (m, l) = run_job_range(job, stripe.key_begin, stripe.key_end, false, dst);
                *smax = m;
                *ssum = l;
            }
        }

        for (job_idx, job) in scratch.jobs.iter().enumerate() {
            let s0 = job_idx * splits;
            let s1 = s0 + splits;
            let out_start =
                (job.head * total_tokens + job.batch_index * seq_len + job.qb) * head_dim;
            let dst = &mut scratch.head_out[out_start..out_start + job.qcount * head_dim];
            reduce_split_kv_stripes(
                &scratch.stripe_out[s0 * block_elems..s1 * block_elems],
                block_elems,
                &scratch.stripe_max[s0..s1],
                &scratch.stripe_sum[s0..s1],
                job.qcount,
                head_dim,
                dst,
                head_dim,
            );
        }
    } else if threads > 1 && scratch.jobs.len() > 1 && total_tokens >= 16 {
        let run_full = |job: &BatchAttnJob| {
            let out_start =
                (job.head * total_tokens + job.batch_index * seq_len + job.qb) * head_dim;
            // SAFETY: every `(head, batch_index, qb..qb+qcount)` job covers a mutually disjoint slice
            // of `head_out` (`[heads, batch * seq_len, head_dim]`).
            let out_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    (head_out_ptr as *mut f32).add(out_start),
                    job.qcount * head_dim,
                )
            };
            let _ = run_job_range(job, 0, seq_len, true, out_slice);
        };
        crate::runtime::install(|| {
            scratch.jobs.par_iter().for_each(run_full);
        });
    } else {
        for job in &scratch.jobs {
            let out_start =
                (job.head * total_tokens + job.batch_index * seq_len + job.qb) * head_dim;
            let out_slice = &mut scratch.head_out[out_start..out_start + job.qcount * head_dim];
            let _ = run_job_range(job, 0, seq_len, true, out_slice);
        }
    }

    scatter_heads_row_major(&scratch.head_out, heads, total_tokens, head_dim, out);
}

#[derive(Clone, Copy)]
struct VarlenJob {
    kv_head: usize,
    start: usize,
    end: usize,
    seq_index: usize,
    qb: usize,
    qcount: usize,
    key_lo: usize,
    key_hi: usize,
}

#[derive(Clone, Copy)]
struct KvPackTask {
    seq_index: usize,
    kv_head: usize,
    start: usize,
    end: usize,
    k_panel_offset: usize,
    k_panels: usize,
    v_block_offset: usize,
    v_blocks: usize,
}

#[derive(Clone, Copy)]
struct KvStripeJob {
    job_idx: usize,
    key_begin: usize,
    key_end: usize,
}

/// Reusable cross-layer scratch for varlen GQA / sliding-window attention (EmbeddingGemma 2 text).
#[derive(Default)]
pub struct VarlenAttentionScratch {
    job_out: Vec<f32>,
    stripe_out: Vec<f32>,
    stripe_max: Vec<[f32; QUERY_BLOCK]>,
    stripe_sum: Vec<[f32; QUERY_BLOCK]>,
    stripes: Vec<KvStripeJob>,
    job_stripe_ranges: Vec<(usize, usize)>,
    int8_k: Vec<u8>,
    int8_k_scales: Vec<f32>,
    int8_v: Vec<i8>,
    int8_v_scales: Vec<f32>,
    int8_v_colsums128: Vec<f32>,
    seq_base_panels: Vec<usize>,
    seq_base_v_blocks: Vec<usize>,
    pack_tasks: Vec<KvPackTask>,
    jobs: Vec<VarlenJob>,
}

#[allow(clippy::too_many_arguments)]
pub fn varlen_gqa_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    positions: &[usize],
    sequence_ranges: &[(usize, usize)],
    key_valid: Option<&[u8]>,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    window: Option<usize>,
    scale: f32,
    int8_mode: bool,
    scratch: &mut VarlenAttentionScratch,
    out: &mut [f32],
) {
    let total = positions.len();
    let q_dim = q_heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let group_size = q_heads / kv_heads;
    assert_eq!(q.len(), total * q_dim);
    assert_eq!(k.len(), total * kv_dim);
    assert_eq!(v.len(), total * kv_dim);
    assert_eq!(out.len(), total * q_dim);

    let use_int8 = int8_mode && head_dim % 4 == 0;
    let panel_bytes = head_dim * 16;
    let padded_hd = head_dim.next_multiple_of(16);
    let v_block_bytes = 32 * padded_hd;

    if use_int8 {
        scratch.seq_base_panels.clear();
        scratch.seq_base_v_blocks.clear();
        scratch.pack_tasks.clear();
        let mut total_panels = 0usize;
        let mut total_v_blocks = 0usize;
        for (seq_index, &(start, end)) in sequence_ranges.iter().enumerate() {
            scratch.seq_base_panels.push(total_panels);
            scratch.seq_base_v_blocks.push(total_v_blocks);
            let row_len = end - start;
            let panels = key_panels(row_len);
            let blocks = value_blocks(row_len);
            for kv_head in 0..kv_heads {
                scratch.pack_tasks.push(KvPackTask {
                    seq_index,
                    kv_head,
                    start,
                    end,
                    k_panel_offset: total_panels,
                    k_panels: panels,
                    v_block_offset: total_v_blocks,
                    v_blocks: blocks,
                });
                total_panels += panels;
                total_v_blocks += blocks;
            }
        }
        scratch.int8_k.resize(total_panels * panel_bytes, 0);
        scratch.int8_k_scales.resize(total_panels, 0.0);
        scratch.int8_v.resize(total_v_blocks * v_block_bytes, 0);
        scratch
            .int8_v_scales
            .resize(total_v_blocks * padded_hd, 0.0);
        scratch
            .int8_v_colsums128
            .resize(total_v_blocks * padded_hd, 0.0);

        let kd_ptr = scratch.int8_k.as_mut_ptr() as usize;
        let ks_ptr = scratch.int8_k_scales.as_mut_ptr() as usize;
        let vd_ptr = scratch.int8_v.as_mut_ptr() as usize;
        let vs_ptr = scratch.int8_v_scales.as_mut_ptr() as usize;
        let vcs_ptr = scratch.int8_v_colsums128.as_mut_ptr() as usize;

        let run_pack = |task: &KvPackTask| {
            let _ = task.seq_index;
            let row_len = task.end - task.start;
            let seq_k = &k[task.start * kv_dim..task.end * kv_dim];
            let seq_v = &v[task.start * kv_dim..task.end * kv_dim];
            let valid = key_valid.map(|m| &m[task.start..task.end]);
            // SAFETY: each `KvPackTask` owns disjoint `[k_panel_offset..+k_panels]` and `[v_block_offset..+v_blocks]`.
            unsafe {
                let kd = std::slice::from_raw_parts_mut(
                    (kd_ptr as *mut u8).add(task.k_panel_offset * panel_bytes),
                    task.k_panels * panel_bytes,
                );
                let ks = std::slice::from_raw_parts_mut(
                    (ks_ptr as *mut f32).add(task.k_panel_offset),
                    task.k_panels,
                );
                let vd = std::slice::from_raw_parts_mut(
                    (vd_ptr as *mut i8).add(task.v_block_offset * v_block_bytes),
                    task.v_blocks * v_block_bytes,
                );
                let vs = std::slice::from_raw_parts_mut(
                    (vs_ptr as *mut f32).add(task.v_block_offset * padded_hd),
                    task.v_blocks * padded_hd,
                );
                let vcs = std::slice::from_raw_parts_mut(
                    (vcs_ptr as *mut f32).add(task.v_block_offset * padded_hd),
                    task.v_blocks * padded_hd,
                );
                pack_int8_keys_head(
                    seq_k,
                    kv_dim,
                    task.kv_head * head_dim,
                    head_dim,
                    row_len,
                    valid,
                    task.k_panels,
                    kd,
                    ks,
                );
                pack_int8_values_head(
                    seq_v,
                    kv_dim,
                    task.kv_head * head_dim,
                    head_dim,
                    row_len,
                    valid,
                    task.v_blocks,
                    padded_hd,
                    vd,
                    vs,
                    vcs,
                );
            }
        };

        if crate::runtime::threads() > 1 && scratch.pack_tasks.len() > 1 && total >= 32 {
            crate::runtime::install(|| {
                scratch.pack_tasks.par_iter().for_each(run_pack);
            });
        } else {
            for task in &scratch.pack_tasks {
                run_pack(task);
            }
        }
    }

    let group_width = group_size * head_dim;
    let token_block = (QUERY_BLOCK / group_size).max(1);
    let max_stacked_queries = token_block * group_size;

    scratch.jobs.clear();
    for (seq_index, &(start, end)) in sequence_ranges.iter().enumerate() {
        let row_len = end - start;
        let seq_pos = &positions[start..end];
        let mut qb = 0usize;
        while qb < row_len {
            let qcount = (row_len - qb).min(token_block);
            let (mut key_lo, key_hi) = match window {
                None => (0usize, row_len),
                Some(win) => {
                    let lower = seq_pos[qb].saturating_sub(win);
                    let upper = seq_pos[qb + qcount - 1].saturating_add(win);
                    let lo = seq_pos.partition_point(|&pos| pos < lower);
                    let hi = seq_pos.partition_point(|&pos| pos <= upper);
                    (lo, hi.max(lo))
                }
            };
            if use_int8 {
                key_lo = (key_lo / 32) * 32;
            }
            for kv_head in 0..kv_heads {
                scratch.jobs.push(VarlenJob {
                    kv_head,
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

    let block_elems = max_stacked_queries * head_dim;
    scratch
        .job_out
        .resize(scratch.jobs.len() * block_elems, 0.0);

    let int8_k = &scratch.int8_k;
    let int8_ks = &scratch.int8_k_scales;
    let int8_v = &scratch.int8_v;
    let int8_vs = &scratch.int8_v_scales;
    let int8_vcs = &scratch.int8_v_colsums128;
    let seq_base_panels = &scratch.seq_base_panels;
    let seq_base_v_blocks = &scratch.seq_base_v_blocks;

    let process_job_range = |job: &VarlenJob,
                             rel_key_begin: usize,
                             rel_key_end: usize,
                             finalize: bool,
                             job_dst: &mut [f32]|
     -> ([f32; QUERY_BLOCK], [f32; QUERY_BLOCK]) {
        let stacked_queries = job.qcount * group_size;
        if job.key_hi == job.key_lo || rel_key_begin >= rel_key_end {
            job_dst[..stacked_queries * head_dim].fill(0.0);
            return ([f32::NEG_INFINITY; QUERY_BLOCK], [0.0f32; QUERY_BLOCK]);
        }
        let kv_head = job.kv_head;
        let kv_head_offset = kv_head * head_dim;
        let q_head_base = kv_head * group_width;
        with_attention_workspace(|ws| {
            let need = attention_scratch_len(max_stacked_queries, head_dim);
            if ws.scratch.len() < need {
                ws.scratch.resize(need, 0.0);
            }
            let k_start = (job.start + job.key_lo) * kv_dim;
            let v_start = (job.start + job.key_lo) * kv_dim;
            let seq_pos = &positions[job.start..job.end];

            let mut stacked_q_pos_buf = [0usize; QUERY_BLOCK];
            let q_pos_slice: Option<&[usize]> = if window.is_some() && group_size <= QUERY_BLOCK {
                for t in 0..job.qcount {
                    let pos = seq_pos[job.qb + t];
                    for g in 0..group_size {
                        stacked_q_pos_buf[t * group_size + g] = pos;
                    }
                }
                Some(&stacked_q_pos_buf[..stacked_queries])
            } else {
                None
            };

            let (q_slice, q_row_stride, q_offset) = if kv_heads == 1 {
                // Full-attention GQA (`kv_heads == 1`): all `q_heads` per token are already
                // contiguous rows of width `head_dim` in `q` — zero gather copy needed!
                let start_off = (job.start + job.qb) * q_dim;
                let end_off = (job.start + job.qb + job.qcount) * q_dim;
                (&q[start_off..end_off], head_dim, 0usize)
            } else if group_size == 1 {
                let start_off = (job.start + job.qb) * q_dim;
                (&q[start_off..job.end * q_dim], q_dim, q_head_base)
            } else {
                let gqa_elems = stacked_queries * head_dim;
                if ws.gqa_q.len() < gqa_elems {
                    ws.gqa_q.resize(gqa_elems, 0.0);
                }
                for t in 0..job.qcount {
                    let src_off = (job.start + job.qb + t) * q_dim + q_head_base;
                    ws.gqa_q[t * group_width..(t + 1) * group_width]
                        .copy_from_slice(&q[src_off..src_off + group_width]);
                }
                (&ws.gqa_q[..gqa_elems], head_dim, 0usize)
            };

            let mask = AttentionMask {
                valid: key_valid.map(|m| &m[job.start + job.key_lo..job.start + job.key_hi]),
                q_positions: q_pos_slice,
                k_positions: window.is_some().then_some(&seq_pos[job.key_lo..job.key_hi]),
                window,
                int8_qk: use_int8,
            };
            let keys_len = job.key_hi - job.key_lo;
            if use_int8 {
                let seq_panels = key_panels(job.end - job.start);
                let p_start =
                    seq_base_panels[job.seq_index] + kv_head * seq_panels + job.key_lo / 16;
                let p_need = key_panels(keys_len);
                let seq_vb = value_blocks(job.end - job.start);
                let vb_start =
                    seq_base_v_blocks[job.seq_index] + kv_head * seq_vb + job.key_lo / 32;
                let vb_need = value_blocks(keys_len);
                attention_online_internal(
                    q_slice,
                    q_row_stride,
                    q_offset,
                    &k[k_start..(job.start + job.key_hi) * kv_dim],
                    kv_dim,
                    kv_head_offset,
                    Some(PrepackedKeys::Int8(Int8PackedKeys {
                        data: &int8_k[p_start * panel_bytes..(p_start + p_need) * panel_bytes],
                        scales: &int8_ks[p_start..p_start + p_need],
                        panels: p_need,
                    })),
                    Some(Int8PackedValues {
                        data: &int8_v
                            [vb_start * v_block_bytes..(vb_start + vb_need) * v_block_bytes],
                        scales: &int8_vs[vb_start * padded_hd..(vb_start + vb_need) * padded_hd],
                        colsums_128: &int8_vcs
                            [vb_start * padded_hd..(vb_start + vb_need) * padded_hd],
                        padded_head_dim: padded_hd,
                        blocks: vb_need,
                    }),
                    &v[v_start..(job.start + job.key_hi) * kv_dim],
                    kv_dim,
                    kv_head_offset,
                    head_dim,
                    stacked_queries,
                    keys_len,
                    rel_key_begin,
                    rel_key_end,
                    finalize,
                    scale,
                    mask,
                    job_dst,
                    head_dim,
                    0,
                    &mut ws.scratch[..need],
                    &mut ws.int8,
                )
            } else {
                attention_online_internal(
                    q_slice,
                    q_row_stride,
                    q_offset,
                    &k[k_start..(job.start + job.key_hi) * kv_dim],
                    kv_dim,
                    kv_head_offset,
                    None,
                    None,
                    &v[v_start..(job.start + job.key_hi) * kv_dim],
                    kv_dim,
                    kv_head_offset,
                    head_dim,
                    stacked_queries,
                    keys_len,
                    rel_key_begin,
                    rel_key_end,
                    finalize,
                    scale,
                    mask,
                    job_dst,
                    head_dim,
                    0,
                    &mut ws.scratch[..need],
                    &mut ws.int8,
                )
            }
        })
    };

    let threads = crate::runtime::threads();
    // Deterministic Split-KV (`RC-02`): stripe count per job is derived solely from that sequence's
    // own `seq_base_jobs` and `k_blocks`, making outputs bitwise identical across all thread counts
    // and across solo vs coalesced micro-batch execution.
    scratch.stripes.clear();
    scratch.job_stripe_ranges.clear();
    let mut any_split = false;
    for (job_idx, job) in scratch.jobs.iter().enumerate() {
        let row_len = job.end - job.start;
        let seq_base_jobs = row_len.div_ceil(token_block).saturating_mul(kv_heads);
        let keys_len = job.key_hi - job.key_lo;
        let k_blocks = keys_len.div_ceil(KEY_BLOCK);
        let splits = deterministic_kv_splits(seq_base_jobs, k_blocks);
        if splits > 1 {
            any_split = true;
        }
        let s0 = scratch.stripes.len();
        for s in 0..splits {
            let b0 = s * k_blocks / splits;
            let b1 = (s + 1) * k_blocks / splits;
            scratch.stripes.push(KvStripeJob {
                job_idx,
                key_begin: b0 * KEY_BLOCK,
                key_end: (b1 * KEY_BLOCK).min(keys_len),
            });
        }
        scratch.job_stripe_ranges.push((s0, scratch.stripes.len()));
    }

    if any_split {
        let n_stripes = scratch.stripes.len();
        scratch.stripe_out.resize(n_stripes * block_elems, 0.0);
        scratch
            .stripe_max
            .resize(n_stripes, [f32::NEG_INFINITY; QUERY_BLOCK]);
        scratch.stripe_sum.resize(n_stripes, [0.0f32; QUERY_BLOCK]);

        let jobs_ref = &scratch.jobs;
        let job_ranges_ref = &scratch.job_stripe_ranges;
        let stripes_ref = &scratch.stripes;
        let stripe_out_slice = &mut scratch.stripe_out;
        let stripe_max_slice = &mut scratch.stripe_max;
        let stripe_sum_slice = &mut scratch.stripe_sum;
        if threads > 1 && n_stripes > 1 {
            crate::runtime::install(|| {
                stripes_ref
                    .par_iter()
                    .zip(stripe_out_slice.par_chunks_mut(block_elems))
                    .zip(stripe_max_slice.par_iter_mut())
                    .zip(stripe_sum_slice.par_iter_mut())
                    .for_each(|(((stripe, dst), smax), ssum)| {
                        let job = &jobs_ref[stripe.job_idx];
                        let (s0, s1) = job_ranges_ref[stripe.job_idx];
                        let finalize = s1 - s0 == 1;
                        let (m, l) =
                            process_job_range(job, stripe.key_begin, stripe.key_end, finalize, dst);
                        *smax = m;
                        *ssum = l;
                    });
            });
        } else {
            for (((stripe, dst), smax), ssum) in stripes_ref
                .iter()
                .zip(stripe_out_slice.chunks_exact_mut(block_elems))
                .zip(stripe_max_slice.iter_mut())
                .zip(stripe_sum_slice.iter_mut())
            {
                let job = &jobs_ref[stripe.job_idx];
                let (s0, s1) = job_ranges_ref[stripe.job_idx];
                let finalize = s1 - s0 == 1;
                let (m, l) =
                    process_job_range(job, stripe.key_begin, stripe.key_end, finalize, dst);
                *smax = m;
                *ssum = l;
            }
        }

        for (job_idx, job) in scratch.jobs.iter().enumerate() {
            let (s0, s1) = scratch.job_stripe_ranges[job_idx];
            let stacked_queries = job.qcount * group_size;
            let dst = &mut scratch.job_out[job_idx * block_elems..(job_idx + 1) * block_elems];
            if s1 - s0 == 1 {
                let len = stacked_queries * head_dim;
                dst[..len]
                    .copy_from_slice(&scratch.stripe_out[s0 * block_elems..s0 * block_elems + len]);
            } else {
                reduce_split_kv_stripes(
                    &scratch.stripe_out[s0 * block_elems..s1 * block_elems],
                    block_elems,
                    &scratch.stripe_max[s0..s1],
                    &scratch.stripe_sum[s0..s1],
                    stacked_queries,
                    head_dim,
                    dst,
                    head_dim,
                );
            }
        }
    } else if threads > 1 && total >= 16 && scratch.jobs.len() > 1 {
        let jobs_ref = &scratch.jobs;
        let job_out_slice = &mut scratch.job_out;
        crate::runtime::install(|| {
            jobs_ref
                .par_iter()
                .zip(job_out_slice.par_chunks_mut(block_elems))
                .for_each(|(job, dst)| {
                    let _ = process_job_range(job, 0, job.key_hi - job.key_lo, true, dst);
                });
        });
    } else {
        for (job, dst) in scratch
            .jobs
            .iter()
            .zip(scratch.job_out.chunks_exact_mut(block_elems))
        {
            let _ = process_job_range(job, 0, job.key_hi - job.key_lo, true, dst);
        }
    }

    for (job_idx, job) in scratch.jobs.iter().enumerate() {
        let chunk = &scratch.job_out[job_idx * block_elems..(job_idx + 1) * block_elems];
        let q_head_base = job.kv_head * group_width;
        if kv_heads == 1 {
            let dst_start = (job.start + job.qb) * q_dim;
            let len = job.qcount * q_dim;
            out[dst_start..dst_start + len].copy_from_slice(&chunk[..len]);
        } else {
            for t in 0..job.qcount {
                let dst_token = job.start + job.qb + t;
                let dst_start = dst_token * q_dim + q_head_base;
                let src_start = t * group_width;
                out[dst_start..dst_start + group_width]
                    .copy_from_slice(&chunk[src_start..src_start + group_width]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::build_worker_groups;

    fn make_pseudo_random(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        (0..len)
            .map(|i| {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
                let unit = ((v >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                // Add an asymmetric non-zero key bias per channel so `CORE-01` key-mean subtraction
                // errors on non-32-aligned tail tiles surface immediately (`rel_l2 > 1.0` when broken).
                unit * scale + ((i % 17) as f32 - 4.0) * 0.35
            })
            .collect()
    }

    fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = f64::from(x) - f64::from(y);
            num += d * d;
            den += f64::from(y) * f64::from(y);
        }
        (num.sqrt() / den.sqrt().max(1e-12)) as f32
    }

    #[test]
    fn windowed_int8_varlen_gqa_matches_fp32_across_tail_lengths() {
        // Guards `CORE-01` / `RC-01`: non-multiple-of-32 sequence lengths with `window < seq_len`
        // so `job.key_lo > 0` slices into `int8_k` / `int8_v` with unaligned tail KV panels.
        for &(q_heads, kv_heads, head_dim) in &[(4usize, 2usize, 64usize), (4, 2, 256), (4, 1, 128)]
        {
            for &window in &[8usize, 19, 32, 45] {
                let lengths = [19usize, 33, 47, 65, 95, 113, 145];
                let mut ranges = Vec::new();
                let mut positions = Vec::new();
                let mut cur = 0usize;
                for &len in &lengths {
                    ranges.push((cur, cur + len));
                    positions.extend(0..len);
                    cur += len;
                }
                let total = cur;
                let q_dim = q_heads * head_dim;
                let kv_dim = kv_heads * head_dim;
                let scale = 1.0 / (head_dim as f32).sqrt();
                let q = make_pseudo_random(total * q_dim, 101 + window as u64, 1.2);
                let k = make_pseudo_random(total * kv_dim, 202 + head_dim as u64, 1.5);
                let v = make_pseudo_random(total * kv_dim, 303 + kv_heads as u64, 1.1);

                let mut scratch_fp32 = VarlenAttentionScratch::default();
                let mut scratch_int8 = VarlenAttentionScratch::default();
                let mut out_fp32 = vec![0.0f32; total * q_dim];
                let mut out_int8 = vec![0.0f32; total * q_dim];

                varlen_gqa_attention(
                    &q,
                    &k,
                    &v,
                    &positions,
                    &ranges,
                    None,
                    q_heads,
                    kv_heads,
                    head_dim,
                    Some(window),
                    scale,
                    false,
                    &mut scratch_fp32,
                    &mut out_fp32,
                );
                varlen_gqa_attention(
                    &q,
                    &k,
                    &v,
                    &positions,
                    &ranges,
                    None,
                    q_heads,
                    kv_heads,
                    head_dim,
                    Some(window),
                    scale,
                    true,
                    &mut scratch_int8,
                    &mut out_int8,
                );

                for &(s, e) in &ranges {
                    let err = rel_l2(
                        &out_int8[s * q_dim..e * q_dim],
                        &out_fp32[s * q_dim..e * q_dim],
                    );
                    assert!(
                        err <= 1.2e-2,
                        "window={window} head_dim={head_dim} kv_heads={kv_heads} len={} rel_l2={err:.4e} > 1.2e-2",
                        e - s
                    );
                }
            }
        }
    }

    #[test]
    fn split_kv_is_bitwise_identical_across_thread_counts_and_batch_shapes() {
        // Guards `RC-02`: 1 thread vs 8 threads vs 16 threads AND solo vs mixed-batch execution.
        let (q_heads, kv_heads, head_dim) = (4usize, 2usize, 64usize);
        let q_dim = q_heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let len_a = 199usize; // Triggers Split-KV (`seq_base_jobs = 26 < 64`, `k_blocks = 7 >= 4`)
        let len_b = 611usize; // Does not split (`seq_base_jobs = 78 >= 64`)
        let total = len_a + len_b;
        let q = make_pseudo_random(total * q_dim, 777, 1.0);
        let k = make_pseudo_random(total * kv_dim, 888, 1.0);
        let v = make_pseudo_random(total * kv_dim, 999, 1.0);
        let mut pos_both = (0..len_a).collect::<Vec<_>>();
        pos_both.extend(0..len_b);
        let ranges_both = [(0usize, len_a), (len_a, total)];

        let run_on_threads = |n_threads: usize,
                              q_in: &[f32],
                              k_in: &[f32],
                              v_in: &[f32],
                              pos_in: &[usize],
                              ranges_in: &[(usize, usize)]|
         -> Vec<f32> {
            let wg = build_worker_groups(n_threads, 1).unwrap();
            wg[0].install(|| {
                let mut scratch = VarlenAttentionScratch::default();
                let mut out = vec![0.0f32; pos_in.len() * q_dim];
                varlen_gqa_attention(
                    q_in,
                    k_in,
                    v_in,
                    pos_in,
                    ranges_in,
                    None,
                    q_heads,
                    kv_heads,
                    head_dim,
                    None,
                    1.0 / (head_dim as f32).sqrt(),
                    true,
                    &mut scratch,
                    &mut out,
                );
                out
            })
        };

        let out_t1 = run_on_threads(1, &q, &k, &v, &pos_both, &ranges_both);
        let out_t4 = run_on_threads(4, &q, &k, &v, &pos_both, &ranges_both);
        let out_t16 = run_on_threads(16, &q, &k, &v, &pos_both, &ranges_both);
        assert_eq!(out_t1, out_t4);
        assert_eq!(out_t1, out_t16);

        let solo_a = run_on_threads(
            8,
            &q[..len_a * q_dim],
            &k[..len_a * kv_dim],
            &v[..len_a * kv_dim],
            &pos_both[..len_a],
            &[(0, len_a)],
        );
        let solo_b = run_on_threads(
            8,
            &q[len_a * q_dim..],
            &k[len_a * kv_dim..],
            &v[len_a * kv_dim..],
            &pos_both[len_a..],
            &[(0, len_b)],
        );
        assert_eq!(&out_t1[..len_a * q_dim], solo_a.as_slice());
        assert_eq!(&out_t1[len_a * q_dim..], solo_b.as_slice());
    }
}
