//! Blocked online-softmax single-head attention kernels (FP32 & INT8).

use super::{
    AttentionMask, Int8AttentionScratch, Int8PackedValues, KEY_BLOCK, PrepackedKeys, QUERY_BLOCK,
    compute_key_mean, key_panels, pack_fp32_keys, padded_fp32_keys,
};
use crate::ops::elementwise::{exp_rows_in_place, row_maxes};
use crate::simd::float::FloatIsa;
use crate::simd::int8::Int8Isa;
use crate::{dispatch_float_isa, dispatch_int8_isa};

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
            let w = crate::simd::float::fast_exp_scalar(partial_maxes[s][qi] - m_global);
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
pub(super) fn attention_online_internal(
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
                crate::simd::float::fast_exp_scalar(old - new_max)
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
