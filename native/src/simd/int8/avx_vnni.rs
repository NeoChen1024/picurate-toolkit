//! AVX-VNNI 256-bit INT8 implementation (_mm256_dpbusd_avx_epi32, 6x16 GEMM/QK/PV).

use super::{AvxVnniInt8, Int8Isa, pack_i32x16_to_i8x16_avx2, pack_i32x16_to_u8x16_avx2};
use crate::simd::float::{Avx2F32, FloatIsa};
use std::arch::x86_64::*;

/// 6-row x 16-col 256-bit VEX AVX-VNNI GEMM microkernel (12 `ymm` accumulators + 2 weights +
/// 1 broadcast activation = 15 `ymm` registers <= 16 architectural VEX registers, zero spills).
#[target_feature(enable = "avx2,fma,avxvnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_6x16_avx_vnni(
    qx: *const u8,
    x_stride: usize,
    weight: *const i8,
    k_len: usize,
    out: *mut f32,
    out_stride: usize,
    valid_rows: usize,
    scale_w: *const f32,
    colsum: *const f32,
    scale_a: *const f32,
    bias: *const f32,
    bias_present: bool,
) {
    unsafe {
        let mut c0_lo = _mm256_setzero_si256();
        let mut c0_hi = _mm256_setzero_si256();
        let mut c1_lo = _mm256_setzero_si256();
        let mut c1_hi = _mm256_setzero_si256();
        let mut c2_lo = _mm256_setzero_si256();
        let mut c2_hi = _mm256_setzero_si256();
        let mut c3_lo = _mm256_setzero_si256();
        let mut c3_hi = _mm256_setzero_si256();
        let mut c4_lo = _mm256_setzero_si256();
        let mut c4_hi = _mm256_setzero_si256();
        let mut c5_lo = _mm256_setzero_si256();
        let mut c5_hi = _mm256_setzero_si256();

        let r0 = qx;
        let r1 = r0.add(x_stride);
        let r2 = r1.add(x_stride);
        let r3 = r2.add(x_stride);
        let r4 = r3.add(x_stride);
        let r5 = r4.add(x_stride);

        let mut bp = weight;
        let mut kk = 0usize;
        macro_rules! step_k {
            ($k_off:expr) => {{
                let w_lo = _mm256_loadu_si256(bp as *const __m256i);
                let w_hi = _mm256_loadu_si256(bp.add(32) as *const __m256i);
                bp = bp.add(64);

                let a0 = _mm256_set1_epi32(
                    std::ptr::read_unaligned(r0.add($k_off) as *const u32) as i32
                );
                c0_lo = _mm256_dpbusd_avx_epi32(c0_lo, a0, w_lo);
                c0_hi = _mm256_dpbusd_avx_epi32(c0_hi, a0, w_hi);

                let a1 = _mm256_set1_epi32(
                    std::ptr::read_unaligned(r1.add($k_off) as *const u32) as i32
                );
                c1_lo = _mm256_dpbusd_avx_epi32(c1_lo, a1, w_lo);
                c1_hi = _mm256_dpbusd_avx_epi32(c1_hi, a1, w_hi);

                let a2 = _mm256_set1_epi32(
                    std::ptr::read_unaligned(r2.add($k_off) as *const u32) as i32
                );
                c2_lo = _mm256_dpbusd_avx_epi32(c2_lo, a2, w_lo);
                c2_hi = _mm256_dpbusd_avx_epi32(c2_hi, a2, w_hi);

                let a3 = _mm256_set1_epi32(
                    std::ptr::read_unaligned(r3.add($k_off) as *const u32) as i32
                );
                c3_lo = _mm256_dpbusd_avx_epi32(c3_lo, a3, w_lo);
                c3_hi = _mm256_dpbusd_avx_epi32(c3_hi, a3, w_hi);

                let a4 = _mm256_set1_epi32(
                    std::ptr::read_unaligned(r4.add($k_off) as *const u32) as i32
                );
                c4_lo = _mm256_dpbusd_avx_epi32(c4_lo, a4, w_lo);
                c4_hi = _mm256_dpbusd_avx_epi32(c4_hi, a4, w_hi);

                let a5 = _mm256_set1_epi32(
                    std::ptr::read_unaligned(r5.add($k_off) as *const u32) as i32
                );
                c5_lo = _mm256_dpbusd_avx_epi32(c5_lo, a5, w_lo);
                c5_hi = _mm256_dpbusd_avx_epi32(c5_hi, a5, w_hi);
            }};
        }

        while kk + 8 <= k_len {
            _mm_prefetch(bp.add(128) as *const i8, _MM_HINT_T0);
            step_k!(kk);
            step_k!(kk + 4);
            kk += 8;
        }
        while kk < k_len {
            step_k!(kk);
            kk += 4;
        }

        let sw_lo = _mm256_loadu_ps(scale_w);
        let sw_hi = _mm256_loadu_ps(scale_w.add(8));
        let corr_lo = _mm256_slli_epi32::<7>(_mm256_cvtps_epi32(_mm256_loadu_ps(colsum)));
        let corr_hi = _mm256_slli_epi32::<7>(_mm256_cvtps_epi32(_mm256_loadu_ps(colsum.add(8))));
        let (b_lo, b_hi) = if bias_present {
            (_mm256_loadu_ps(bias), _mm256_loadu_ps(bias.add(8)))
        } else {
            (_mm256_setzero_ps(), _mm256_setzero_ps())
        };
        let accs = [
            (c0_lo, c0_hi),
            (c1_lo, c1_hi),
            (c2_lo, c2_hi),
            (c3_lo, c3_hi),
            (c4_lo, c4_hi),
            (c5_lo, c5_hi),
        ];
        for (row, (lo, hi)) in accs.into_iter().enumerate().take(valid_rows) {
            let sa = _mm256_set1_ps(*scale_a.add(row));
            let mut v_lo = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_sub_epi32(lo, corr_lo)),
                _mm256_mul_ps(sw_lo, sa),
            );
            let mut v_hi = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_sub_epi32(hi, corr_hi)),
                _mm256_mul_ps(sw_hi, sa),
            );
            if bias_present {
                v_lo = _mm256_add_ps(v_lo, b_lo);
                v_hi = _mm256_add_ps(v_hi, b_hi);
            }
            let dst = out.add(row * out_stride);
            _mm256_storeu_ps(dst, v_lo);
            _mm256_storeu_ps(dst.add(8), v_hi);
        }
    }
}

#[target_feature(enable = "avx2,fma,avxvnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn quantize_activation_rows_avx_vnni(
    x: *const f32,
    start_row: usize,
    end_row: usize,
    in_dim: usize,
    smooth_inv: *const f32,
    q_x: *mut u8,
    scale_a: *mut f32,
) {
    let f = Avx2F32;
    unsafe {
        let min_q = _mm256_set1_ps(-127.0);
        let max_q = _mm256_set1_ps(127.0);
        let offset128 = _mm256_set1_epi32(128);
        for row in start_row..end_row {
            let x_row = x.add(row * in_dim);
            let dst = q_x.add(row * in_dim);
            if smooth_inv.is_null() {
                let mut max_vec = f.zero();
                let mut j = 0usize;
                while j + 8 <= in_dim {
                    max_vec = _mm256_max_ps(max_vec, f.abs(_mm256_loadu_ps(x_row.add(j))));
                    j += 8;
                }
                let mut max_abs = f.hmax(max_vec);
                while j < in_dim {
                    max_abs = max_abs.max((*x_row.add(j)).abs());
                    j += 1;
                }
                let scale = (max_abs / 127.0).max(1e-12);
                *scale_a.add(row) = scale;
                let inv = 1.0 / scale;
                let inv_vec = _mm256_set1_ps(inv);
                let mut j = 0usize;
                while j + 16 <= in_dim {
                    let c0 = _mm256_min_ps(
                        _mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(x_row.add(j)), inv_vec), min_q),
                        max_q,
                    );
                    let c1 = _mm256_min_ps(
                        _mm256_max_ps(
                            _mm256_mul_ps(_mm256_loadu_ps(x_row.add(j + 8)), inv_vec),
                            min_q,
                        ),
                        max_q,
                    );
                    let q0 = _mm256_add_epi32(_mm256_cvtps_epi32(c0), offset128);
                    let q1 = _mm256_add_epi32(_mm256_cvtps_epi32(c1), offset128);
                    _mm_storeu_si128(
                        dst.add(j) as *mut __m128i,
                        pack_i32x16_to_u8x16_avx2(q0, q1),
                    );
                    j += 16;
                }
                while j < in_dim {
                    let q = (*x_row.add(j) * inv).round_ties_even().clamp(-127.0, 127.0) as i32;
                    *dst.add(j) = (q + 128) as u8;
                    j += 1;
                }
                continue;
            }
            let mut max_vec = f.zero();
            let mut j = 0usize;
            while j + 8 <= in_dim {
                let v = _mm256_mul_ps(
                    _mm256_loadu_ps(x_row.add(j)),
                    _mm256_loadu_ps(smooth_inv.add(j)),
                );
                max_vec = _mm256_max_ps(max_vec, f.abs(v));
                j += 8;
            }
            let mut max_abs = f.hmax(max_vec);
            while j < in_dim {
                max_abs = max_abs.max((*x_row.add(j) * *smooth_inv.add(j)).abs());
                j += 1;
            }
            let scale = (max_abs / 127.0).max(1e-12);
            *scale_a.add(row) = scale;
            let inv = 1.0 / scale;
            let inv_vec = _mm256_set1_ps(inv);
            let mut j = 0usize;
            while j + 16 <= in_dim {
                let v0 = _mm256_mul_ps(
                    _mm256_mul_ps(
                        _mm256_loadu_ps(x_row.add(j)),
                        _mm256_loadu_ps(smooth_inv.add(j)),
                    ),
                    inv_vec,
                );
                let v1 = _mm256_mul_ps(
                    _mm256_mul_ps(
                        _mm256_loadu_ps(x_row.add(j + 8)),
                        _mm256_loadu_ps(smooth_inv.add(j + 8)),
                    ),
                    inv_vec,
                );
                let c0 = _mm256_min_ps(_mm256_max_ps(v0, min_q), max_q);
                let c1 = _mm256_min_ps(_mm256_max_ps(v1, min_q), max_q);
                let q0 = _mm256_add_epi32(_mm256_cvtps_epi32(c0), offset128);
                let q1 = _mm256_add_epi32(_mm256_cvtps_epi32(c1), offset128);
                _mm_storeu_si128(
                    dst.add(j) as *mut __m128i,
                    pack_i32x16_to_u8x16_avx2(q0, q1),
                );
                j += 16;
            }
            while j < in_dim {
                let q = (*x_row.add(j) * *smooth_inv.add(j) * inv)
                    .round_ties_even()
                    .clamp(-127.0, 127.0) as i32;
                *dst.add(j) = (q + 128) as u8;
                j += 1;
            }
        }
    }
}

#[target_feature(enable = "avx2,fma,avxvnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_key_panel_avx_vnni(
    k: &[f32],
    k_stride: usize,
    k_head_offset: usize,
    head_dim: usize,
    keys: usize,
    valid: Option<&[u8]>,
    mean: &[f32],
    panel: usize,
    dst: &mut [u8],
    scale_out: &mut f32,
) {
    let f = Avx2F32;
    unsafe {
        dst.fill(128);
        let start = panel * 16;
        let end = (start + 16).min(keys);
        let chunks8 = head_dim / 8;
        let mut max_vec = f.zero();
        for j in start..end {
            if valid.is_some_and(|mask| mask[j] == 0) {
                continue;
            }
            let row = k.as_ptr().add(j * k_stride + k_head_offset);
            for c in 0..chunks8 {
                let v = _mm256_sub_ps(
                    _mm256_loadu_ps(row.add(c * 8)),
                    _mm256_loadu_ps(mean.as_ptr().add(c * 8)),
                );
                max_vec = _mm256_max_ps(max_vec, f.abs(v));
            }
        }
        let mut max_abs = f.hmax(max_vec);
        for j in start..end {
            if valid.is_some_and(|mask| mask[j] == 0) {
                continue;
            }
            let row = &k[j * k_stride + k_head_offset..j * k_stride + k_head_offset + head_dim];
            for d in chunks8 * 8..head_dim {
                max_abs = max_abs.max((row[d] - mean[d]).abs());
            }
        }
        let scale = (max_abs / 127.0).max(1e-12);
        *scale_out = scale;
        let inv = 1.0 / scale;
        let inv_vec = _mm256_set1_ps(inv);
        let min_q = _mm256_set1_ps(-127.0);
        let max_q = _mm256_set1_ps(127.0);
        let offset128 = _mm256_set1_epi32(128);
        let mut tmp = [0u8; 16];
        for j in start..end {
            if valid.is_some_and(|mask| mask[j] == 0) {
                continue;
            }
            let lane = j - start;
            let row = k.as_ptr().add(j * k_stride + k_head_offset);
            let mut d = 0usize;
            while d + 16 <= head_dim {
                let v0 = _mm256_mul_ps(
                    _mm256_sub_ps(
                        _mm256_loadu_ps(row.add(d)),
                        _mm256_loadu_ps(mean.as_ptr().add(d)),
                    ),
                    inv_vec,
                );
                let v1 = _mm256_mul_ps(
                    _mm256_sub_ps(
                        _mm256_loadu_ps(row.add(d + 8)),
                        _mm256_loadu_ps(mean.as_ptr().add(d + 8)),
                    ),
                    inv_vec,
                );
                let c0 = _mm256_min_ps(_mm256_max_ps(v0, min_q), max_q);
                let c1 = _mm256_min_ps(_mm256_max_ps(v1, min_q), max_q);
                let q0 = _mm256_add_epi32(_mm256_cvtps_epi32(c0), offset128);
                let q1 = _mm256_add_epi32(_mm256_cvtps_epi32(c1), offset128);
                _mm_storeu_si128(
                    tmp.as_mut_ptr() as *mut __m128i,
                    pack_i32x16_to_u8x16_avx2(q0, q1),
                );
                for g in 0..4 {
                    std::ptr::copy_nonoverlapping(
                        tmp.as_ptr().add(g * 4),
                        dst.as_mut_ptr().add(((d / 4) + g) * 64 + lane * 4),
                        4,
                    );
                }
                d += 16;
            }
            while d < head_dim {
                let q = ((*row.add(d) - mean[d]) * inv)
                    .round_ties_even()
                    .clamp(-127.0, 127.0) as i32;
                dst[(d / 4) * 64 + lane * 4 + (d % 4)] = (q + 128) as u8;
                d += 1;
            }
        }
    }
}

#[target_feature(enable = "avx2,fma,avxvnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn quantize_queries_avx_vnni(
    q: &[f32],
    q_stride: usize,
    q_head_offset: usize,
    head_dim: usize,
    queries: usize,
    q_i8: &mut [i8],
    q_scales: &mut [f32],
    q_sums: &mut [i32],
) {
    let f = Avx2F32;
    unsafe {
        let min_q = _mm256_set1_ps(-127.0);
        let max_q = _mm256_set1_ps(127.0);
        for qi in 0..queries {
            let row = q.as_ptr().add(qi * q_stride + q_head_offset);
            let mut max_vec = f.zero();
            let mut d = 0usize;
            while d + 8 <= head_dim {
                max_vec = _mm256_max_ps(max_vec, f.abs(_mm256_loadu_ps(row.add(d))));
                d += 8;
            }
            let mut max_abs = f.hmax(max_vec);
            while d < head_dim {
                max_abs = max_abs.max((*row.add(d)).abs());
                d += 1;
            }
            let scale = (max_abs / 127.0).max(1e-12);
            q_scales[qi] = scale;
            let inv = 1.0 / scale;
            let inv_vec = _mm256_set1_ps(inv);
            let dst_q = q_i8.as_mut_ptr().add(qi * head_dim);
            let mut sum_vec = _mm256_setzero_si256();
            let mut d = 0usize;
            while d + 16 <= head_dim {
                let c0 = _mm256_min_ps(
                    _mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(row.add(d)), inv_vec), min_q),
                    max_q,
                );
                let c1 = _mm256_min_ps(
                    _mm256_max_ps(
                        _mm256_mul_ps(_mm256_loadu_ps(row.add(d + 8)), inv_vec),
                        min_q,
                    ),
                    max_q,
                );
                let qi0 = _mm256_cvtps_epi32(c0);
                let qi1 = _mm256_cvtps_epi32(c1);
                sum_vec = _mm256_add_epi32(sum_vec, _mm256_add_epi32(qi0, qi1));
                _mm_storeu_si128(
                    dst_q.add(d) as *mut __m128i,
                    pack_i32x16_to_i8x16_avx2(qi0, qi1),
                );
                d += 16;
            }
            let sum128 = _mm_add_epi32(
                _mm256_castsi256_si128(sum_vec),
                _mm256_extracti128_si256::<1>(sum_vec),
            );
            let sum64 = _mm_add_epi32(sum128, _mm_srli_si128::<8>(sum128));
            let sum32 = _mm_add_epi32(sum64, _mm_srli_si128::<4>(sum64));
            let mut sum = _mm_cvtsi128_si32(sum32);
            while d < head_dim {
                let qv = (*row.add(d) * inv).round_ties_even().clamp(-127.0, 127.0) as i32;
                *dst_q.add(d) = qv as i8;
                sum += qv;
                d += 1;
            }
            q_sums[qi] = sum;
        }
    }
}

#[target_feature(enable = "avx2,fma,avxvnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn qk_panels_avx_vnni(
    q_i8: &[i8],
    q_stride: usize,
    q_scales: &[f32],
    q_sums: &[i32],
    k_panels: &[u8],
    k_scales: &[f32],
    head_dim: usize,
    queries: usize,
    keys: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    unsafe {
        let panels = keys.div_ceil(16);
        let panel_bytes = head_dim * 16;
        let d4 = head_dim / 4;
        let q_ptr = q_i8.as_ptr();
        let k_ptr = k_panels.as_ptr();
        for panel in 0..panels {
            let panel_ptr = k_ptr.add(panel * panel_bytes);
            let k_scale = *k_scales.get_unchecked(panel);
            let cols = (keys - panel * 16).min(16);
            let mut qi = 0usize;
            while qi < queries {
                let rows = (queries - qi).min(6);
                let q0 = q_ptr.add(qi * q_stride);
                let q1 = q0.add(q_stride);
                let q2 = q1.add(q_stride);
                let q3 = q2.add(q_stride);
                let q4 = q3.add(q_stride);
                let q5 = q4.add(q_stride);

                let mut c0_lo = _mm256_setzero_si256();
                let mut c0_hi = _mm256_setzero_si256();
                let mut c1_lo = _mm256_setzero_si256();
                let mut c1_hi = _mm256_setzero_si256();
                let mut c2_lo = _mm256_setzero_si256();
                let mut c2_hi = _mm256_setzero_si256();
                let mut c3_lo = _mm256_setzero_si256();
                let mut c3_hi = _mm256_setzero_si256();
                let mut c4_lo = _mm256_setzero_si256();
                let mut c4_hi = _mm256_setzero_si256();
                let mut c5_lo = _mm256_setzero_si256();
                let mut c5_hi = _mm256_setzero_si256();

                for dg in 0..d4 {
                    let k_lo = _mm256_loadu_si256(panel_ptr.add(dg * 64) as *const __m256i);
                    let k_hi = _mm256_loadu_si256(panel_ptr.add(dg * 64 + 32) as *const __m256i);

                    let b0 =
                        _mm256_set1_epi32(std::ptr::read_unaligned(q0.add(dg * 4) as *const i32));
                    c0_lo = _mm256_dpbusd_avx_epi32(c0_lo, k_lo, b0);
                    c0_hi = _mm256_dpbusd_avx_epi32(c0_hi, k_hi, b0);

                    let b1 =
                        _mm256_set1_epi32(std::ptr::read_unaligned(q1.add(dg * 4) as *const i32));
                    c1_lo = _mm256_dpbusd_avx_epi32(c1_lo, k_lo, b1);
                    c1_hi = _mm256_dpbusd_avx_epi32(c1_hi, k_hi, b1);

                    let b2 =
                        _mm256_set1_epi32(std::ptr::read_unaligned(q2.add(dg * 4) as *const i32));
                    c2_lo = _mm256_dpbusd_avx_epi32(c2_lo, k_lo, b2);
                    c2_hi = _mm256_dpbusd_avx_epi32(c2_hi, k_hi, b2);

                    let b3 =
                        _mm256_set1_epi32(std::ptr::read_unaligned(q3.add(dg * 4) as *const i32));
                    c3_lo = _mm256_dpbusd_avx_epi32(c3_lo, k_lo, b3);
                    c3_hi = _mm256_dpbusd_avx_epi32(c3_hi, k_hi, b3);

                    let b4 =
                        _mm256_set1_epi32(std::ptr::read_unaligned(q4.add(dg * 4) as *const i32));
                    c4_lo = _mm256_dpbusd_avx_epi32(c4_lo, k_lo, b4);
                    c4_hi = _mm256_dpbusd_avx_epi32(c4_hi, k_hi, b4);

                    let b5 =
                        _mm256_set1_epi32(std::ptr::read_unaligned(q5.add(dg * 4) as *const i32));
                    c5_lo = _mm256_dpbusd_avx_epi32(c5_lo, k_lo, b5);
                    c5_hi = _mm256_dpbusd_avx_epi32(c5_hi, k_hi, b5);
                }

                let accs = [
                    (c0_lo, c0_hi),
                    (c1_lo, c1_hi),
                    (c2_lo, c2_hi),
                    (c3_lo, c3_hi),
                    (c4_lo, c4_hi),
                    (c5_lo, c5_hi),
                ];
                let mut tmp = [0.0f32; 16];
                for (r, (lo, hi)) in accs.into_iter().enumerate().take(rows) {
                    let row_idx = qi + r;
                    let corr = _mm256_set1_epi32(*q_sums.get_unchecked(row_idx) << 7);
                    let scale = _mm256_set1_ps(*q_scales.get_unchecked(row_idx) * k_scale);
                    let v_lo = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(lo, corr)), scale);
                    let v_hi = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(hi, corr)), scale);
                    let dst = out.as_mut_ptr().add(row_idx * out_stride + panel * 16);
                    if cols == 16 {
                        _mm256_storeu_ps(dst, v_lo);
                        _mm256_storeu_ps(dst.add(8), v_hi);
                    } else {
                        _mm256_storeu_ps(tmp.as_mut_ptr(), v_lo);
                        _mm256_storeu_ps(tmp.as_mut_ptr().add(8), v_hi);
                        std::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, cols);
                    }
                }
                qi += 6;
            }
        }
    }
}

#[target_feature(enable = "avx2,fma,avxvnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_value_block_avx_vnni(
    v: &[f32],
    v_stride: usize,
    v_head_offset: usize,
    head_dim: usize,
    keys: usize,
    valid: Option<&[u8]>,
    block: usize,
    padded_head_dim: usize,
    out: &mut [i8],
    scales: &mut [f32],
    colsums_128: &mut [f32],
) {
    let f = Avx2F32;
    unsafe {
        let block_start = block * 32;
        let count = keys.saturating_sub(block_start).min(32);
        let panels = padded_head_dim / 16;
        let valid_key = |local: usize| {
            local < count && !valid.is_some_and(|mask| mask[block_start + local] == 0)
        };
        let min_q = _mm256_set1_ps(-127.0);
        let max_q = _mm256_set1_ps(127.0);
        for panel in 0..panels {
            let dim_start = panel * 16;
            let cols = head_dim.saturating_sub(dim_start).min(16);
            let mut max0 = f.zero();
            let mut max1 = f.zero();
            for local in 0..count {
                if !valid_key(local) {
                    continue;
                }
                let row = v
                    .as_ptr()
                    .add((block_start + local) * v_stride + v_head_offset + dim_start);
                if cols == 16 {
                    max0 = _mm256_max_ps(max0, f.abs(_mm256_loadu_ps(row)));
                    max1 = _mm256_max_ps(max1, f.abs(_mm256_loadu_ps(row.add(8))));
                } else if cols == 8 {
                    max0 = _mm256_max_ps(max0, f.abs(_mm256_loadu_ps(row)));
                } else {
                    let mut buf = [0.0f32; 16];
                    std::ptr::copy_nonoverlapping(row, buf.as_mut_ptr(), cols);
                    max0 = _mm256_max_ps(max0, f.abs(_mm256_loadu_ps(buf.as_ptr())));
                    max1 = _mm256_max_ps(max1, f.abs(_mm256_loadu_ps(buf.as_ptr().add(8))));
                }
            }
            let eps_v = _mm256_set1_ps(1e-12);
            let inv127 = _mm256_set1_ps(1.0 / 127.0);
            let sc0 = _mm256_max_ps(_mm256_mul_ps(max0, inv127), eps_v);
            let sc1 = _mm256_max_ps(_mm256_mul_ps(max1, inv127), eps_v);
            _mm256_storeu_ps(scales.as_mut_ptr().add(panel * 16), sc0);
            _mm256_storeu_ps(scales.as_mut_ptr().add(panel * 16 + 8), sc1);
            _mm256_storeu_ps(
                colsums_128.as_mut_ptr().add(panel * 16),
                _mm256_setzero_ps(),
            );
            _mm256_storeu_ps(
                colsums_128.as_mut_ptr().add(panel * 16 + 8),
                _mm256_setzero_ps(),
            );
            let inv0 = _mm256_div_ps(_mm256_set1_ps(1.0), sc0);
            let inv1 = _mm256_div_ps(_mm256_set1_ps(1.0), sc1);
            for group in 0..8 {
                let mut rows_b = [_mm_setzero_si128(); 4];
                for (lane_key, row_bytes) in rows_b.iter_mut().enumerate() {
                    let local = group * 4 + lane_key;
                    if !valid_key(local) {
                        continue;
                    }
                    let row = v
                        .as_ptr()
                        .add((block_start + local) * v_stride + v_head_offset + dim_start);
                    let (x0, x1) = if cols == 16 {
                        (_mm256_loadu_ps(row), _mm256_loadu_ps(row.add(8)))
                    } else if cols == 8 {
                        (_mm256_loadu_ps(row), _mm256_setzero_ps())
                    } else {
                        let mut buf = [0.0f32; 16];
                        std::ptr::copy_nonoverlapping(row, buf.as_mut_ptr(), cols);
                        (
                            _mm256_loadu_ps(buf.as_ptr()),
                            _mm256_loadu_ps(buf.as_ptr().add(8)),
                        )
                    };
                    let c0 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x0, inv0), min_q), max_q);
                    let c1 = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x1, inv1), min_q), max_q);
                    *row_bytes =
                        pack_i32x16_to_i8x16_avx2(_mm256_cvtps_epi32(c0), _mm256_cvtps_epi32(c1));
                }
                let lo01 = _mm_unpacklo_epi8(rows_b[0], rows_b[1]);
                let hi01 = _mm_unpackhi_epi8(rows_b[0], rows_b[1]);
                let lo23 = _mm_unpacklo_epi8(rows_b[2], rows_b[3]);
                let hi23 = _mm_unpackhi_epi8(rows_b[2], rows_b[3]);
                let dst = out.as_mut_ptr().add(panel * 512 + group * 64);
                _mm_storeu_si128(dst as *mut __m128i, _mm_unpacklo_epi16(lo01, lo23));
                _mm_storeu_si128(dst.add(16) as *mut __m128i, _mm_unpackhi_epi16(lo01, lo23));
                _mm_storeu_si128(dst.add(32) as *mut __m128i, _mm_unpacklo_epi16(hi01, hi23));
                _mm_storeu_si128(dst.add(48) as *mut __m128i, _mm_unpackhi_epi16(hi01, hi23));
            }
        }
    }
}

#[target_feature(enable = "avx2,fma,avxvnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn exp_rows_quant_p_avx_vnni(
    values: &[f32],
    rows: usize,
    cols: usize,
    shifts: &[f32],
    block_maxes: &[f32],
    active: &[bool],
    has_neg_inf: bool,
    p_buf: &mut [u8],
    p_scales: &mut [f32],
    sums: &mut [f32],
) {
    let f = Avx2F32;
    unsafe {
        debug_assert!(rows <= 32);
        let mut bm_pad = [0.0f32; 32];
        let mut sh_pad = [0.0f32; 32];
        let mut sc_pad = [0.0f32; 32];
        let mut inv_scales = [0.0f32; 32];
        std::ptr::copy_nonoverlapping(block_maxes.as_ptr(), bm_pad.as_mut_ptr(), rows);
        std::ptr::copy_nonoverlapping(shifts.as_ptr(), sh_pad.as_mut_ptr(), rows);
        let inv255 = _mm256_set1_ps(1.0 / 255.0);
        let min_scale = _mm256_set1_ps(1e-12);
        let one = _mm256_set1_ps(1.0);
        let mut r = 0usize;
        while r < rows {
            let bmax = _mm256_loadu_ps(bm_pad.as_ptr().add(r));
            let sh = _mm256_loadu_ps(sh_pad.as_ptr().add(r));
            let sc = _mm256_max_ps(
                _mm256_mul_ps(f.fast_exp(_mm256_sub_ps(bmax, sh)), inv255),
                min_scale,
            );
            let inv_v = _mm256_div_ps(one, sc);
            _mm256_storeu_ps(sc_pad.as_mut_ptr().add(r), sc);
            _mm256_storeu_ps(inv_scales.as_mut_ptr().add(r), inv_v);
            r += 8;
        }
        std::ptr::copy_nonoverlapping(sc_pad.as_ptr(), p_scales.as_mut_ptr(), rows);

        let min_q = _mm256_set1_ps(0.0);
        let max_q = _mm256_set1_ps(255.0);

        if cols == 32 && !has_neg_inf {
            for qi in 0..rows {
                let dst = p_buf.as_mut_ptr().add(qi * 32);
                if !active[qi] {
                    std::ptr::write_bytes(dst, 0, 32);
                    p_scales[qi] = 0.0;
                    sums[qi] = 0.0;
                    continue;
                }
                let inv_vec = _mm256_set1_ps(inv_scales[qi]);
                let shift_vec = _mm256_set1_ps(shifts[qi]);
                let row_ptr = values.as_ptr().add(qi * 32);

                let e0 = f.fast_exp(_mm256_sub_ps(_mm256_loadu_ps(row_ptr), shift_vec));
                let e1 = f.fast_exp(_mm256_sub_ps(_mm256_loadu_ps(row_ptr.add(8)), shift_vec));
                let e2 = f.fast_exp(_mm256_sub_ps(_mm256_loadu_ps(row_ptr.add(16)), shift_vec));
                let e3 = f.fast_exp(_mm256_sub_ps(_mm256_loadu_ps(row_ptr.add(24)), shift_vec));

                sums[qi] = f.hsum(_mm256_add_ps(_mm256_add_ps(e0, e2), _mm256_add_ps(e1, e3)));

                let q0 = _mm256_cvtps_epi32(_mm256_min_ps(
                    _mm256_max_ps(_mm256_mul_ps(e0, inv_vec), min_q),
                    max_q,
                ));
                let q1 = _mm256_cvtps_epi32(_mm256_min_ps(
                    _mm256_max_ps(_mm256_mul_ps(e1, inv_vec), min_q),
                    max_q,
                ));
                _mm_storeu_si128(dst as *mut __m128i, pack_i32x16_to_u8x16_avx2(q0, q1));

                let q2 = _mm256_cvtps_epi32(_mm256_min_ps(
                    _mm256_max_ps(_mm256_mul_ps(e2, inv_vec), min_q),
                    max_q,
                ));
                let q3 = _mm256_cvtps_epi32(_mm256_min_ps(
                    _mm256_max_ps(_mm256_mul_ps(e3, inv_vec), min_q),
                    max_q,
                ));
                _mm_storeu_si128(
                    dst.add(16) as *mut __m128i,
                    pack_i32x16_to_u8x16_avx2(q2, q3),
                );
            }
            return;
        }

        let neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
        let sentinel = _mm256_set1_ps(-1.0e30);
        let zero = _mm256_setzero_ps();
        let pairs16 = cols / 16;
        for qi in 0..rows {
            let dst = &mut p_buf[qi * 32..(qi + 1) * 32];
            if !active[qi] {
                dst.fill(0);
                p_scales[qi] = 0.0;
                sums[qi] = 0.0;
                continue;
            }
            if cols < 32 {
                dst[cols..32].fill(0);
            }
            let shift = shifts[qi];
            let inv = inv_scales[qi];
            let inv_vec = _mm256_set1_ps(inv);
            let shift_vec = _mm256_set1_ps(shift);
            let row_ptr = values.as_ptr().add(qi * cols);
            // Two accumulators: the low and the high half of the 16-lane sum of the AVX-512 kernel.
            let mut sum_lo = zero;
            let mut sum_hi = zero;
            for chunk in 0..pairs16 {
                let off = chunk * 16;
                let raw0 = _mm256_loadu_ps(row_ptr.add(off));
                let raw1 = _mm256_loadu_ps(row_ptr.add(off + 8));
                let (e0, e1) = if has_neg_inf {
                    let m0 = _mm256_cmp_ps(raw0, neg_inf, _CMP_EQ_OQ);
                    let e0 = _mm256_blendv_ps(
                        f.fast_exp(_mm256_sub_ps(
                            _mm256_blendv_ps(raw0, sentinel, m0),
                            shift_vec,
                        )),
                        zero,
                        m0,
                    );
                    let m1 = _mm256_cmp_ps(raw1, neg_inf, _CMP_EQ_OQ);
                    let e1 = _mm256_blendv_ps(
                        f.fast_exp(_mm256_sub_ps(
                            _mm256_blendv_ps(raw1, sentinel, m1),
                            shift_vec,
                        )),
                        zero,
                        m1,
                    );
                    (e0, e1)
                } else {
                    (
                        f.fast_exp(_mm256_sub_ps(raw0, shift_vec)),
                        f.fast_exp(_mm256_sub_ps(raw1, shift_vec)),
                    )
                };
                sum_lo = _mm256_add_ps(sum_lo, e0);
                sum_hi = _mm256_add_ps(sum_hi, e1);
                let q0 = _mm256_cvtps_epi32(_mm256_min_ps(
                    _mm256_max_ps(_mm256_mul_ps(e0, inv_vec), min_q),
                    max_q,
                ));
                let q1 = _mm256_cvtps_epi32(_mm256_min_ps(
                    _mm256_max_ps(_mm256_mul_ps(e1, inv_vec), min_q),
                    max_q,
                ));
                _mm_storeu_si128(
                    dst.as_mut_ptr().add(off) as *mut __m128i,
                    pack_i32x16_to_u8x16_avx2(q0, q1),
                );
            }
            let mut sum = f.hsum(_mm256_add_ps(sum_lo, sum_hi));
            for j in pairs16 * 16..cols {
                let raw = *row_ptr.add(j);
                let e = if raw == f32::NEG_INFINITY {
                    0.0
                } else {
                    crate::simd::float::fast_exp_scalar(raw - shift)
                };
                sum += e;
                dst[j] = (e * inv).round_ties_even().clamp(0.0, 255.0) as u8;
            }
            sums[qi] = sum;
        }
    }
}

#[target_feature(enable = "avx2,fma,avxvnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn pv_block_avx_vnni(
    p_buf: &[u8],
    p_scales: &[f32],
    row_alphas: &[f32],
    v_block_ptr: *const i8,
    v_scale_ptr: *const f32,
    padded_head_dim: usize,
    head_dim: usize,
    queries: usize,
    key_count: usize,
    out: &mut [f32],
    out_stride: usize,
    out_head_offset: usize,
) {
    unsafe {
        let panels = padded_head_dim / 16;
        let key_groups = key_count.div_ceil(4);
        let mut q_start = 0usize;
        while q_start < queries {
            let rows = (queries - q_start).min(6);
            let p_base = p_buf.as_ptr().add(q_start * 32);
            let ps_ptr = p_scales.as_ptr().add(q_start);
            let alpha_ptr = row_alphas.as_ptr().add(q_start);
            let out_base = out.as_mut_ptr().add(q_start * out_stride + out_head_offset);
            for panel in 0..panels {
                let cols = (head_dim - panel * 16).min(16);
                let vp_base = v_block_ptr.add(panel * 512);
                let mut c0_lo = _mm256_setzero_si256();
                let mut c0_hi = _mm256_setzero_si256();
                let mut c1_lo = _mm256_setzero_si256();
                let mut c1_hi = _mm256_setzero_si256();
                let mut c2_lo = _mm256_setzero_si256();
                let mut c2_hi = _mm256_setzero_si256();
                let mut c3_lo = _mm256_setzero_si256();
                let mut c3_hi = _mm256_setzero_si256();
                let mut c4_lo = _mm256_setzero_si256();
                let mut c4_hi = _mm256_setzero_si256();
                let mut c5_lo = _mm256_setzero_si256();
                let mut c5_hi = _mm256_setzero_si256();
                for kg in 0..key_groups {
                    let v_lo = _mm256_loadu_si256(vp_base.add(kg * 64) as *const __m256i);
                    let v_hi = _mm256_loadu_si256(vp_base.add(kg * 64 + 32) as *const __m256i);

                    let q0 = _mm256_set1_epi32(std::ptr::read_unaligned(
                        p_base.add(kg * 4) as *const u32
                    ) as i32);
                    c0_lo = _mm256_dpbusd_avx_epi32(c0_lo, q0, v_lo);
                    c0_hi = _mm256_dpbusd_avx_epi32(c0_hi, q0, v_hi);

                    let q1 = _mm256_set1_epi32(std::ptr::read_unaligned(
                        p_base.add(32 + kg * 4) as *const u32
                    ) as i32);
                    c1_lo = _mm256_dpbusd_avx_epi32(c1_lo, q1, v_lo);
                    c1_hi = _mm256_dpbusd_avx_epi32(c1_hi, q1, v_hi);

                    let q2 = _mm256_set1_epi32(std::ptr::read_unaligned(
                        p_base.add(64 + kg * 4) as *const u32
                    ) as i32);
                    c2_lo = _mm256_dpbusd_avx_epi32(c2_lo, q2, v_lo);
                    c2_hi = _mm256_dpbusd_avx_epi32(c2_hi, q2, v_hi);

                    let q3 = _mm256_set1_epi32(std::ptr::read_unaligned(
                        p_base.add(96 + kg * 4) as *const u32
                    ) as i32);
                    c3_lo = _mm256_dpbusd_avx_epi32(c3_lo, q3, v_lo);
                    c3_hi = _mm256_dpbusd_avx_epi32(c3_hi, q3, v_hi);

                    let q4 = _mm256_set1_epi32(std::ptr::read_unaligned(
                        p_base.add(128 + kg * 4) as *const u32
                    ) as i32);
                    c4_lo = _mm256_dpbusd_avx_epi32(c4_lo, q4, v_lo);
                    c4_hi = _mm256_dpbusd_avx_epi32(c4_hi, q4, v_hi);

                    let q5 = _mm256_set1_epi32(std::ptr::read_unaligned(
                        p_base.add(160 + kg * 4) as *const u32
                    ) as i32);
                    c5_lo = _mm256_dpbusd_avx_epi32(c5_lo, q5, v_lo);
                    c5_hi = _mm256_dpbusd_avx_epi32(c5_hi, q5, v_hi);
                }
                let sv_lo = _mm256_loadu_ps(v_scale_ptr.add(panel * 16));
                let sv_hi = _mm256_loadu_ps(v_scale_ptr.add(panel * 16 + 8));
                let accs = [
                    (c0_lo, c0_hi),
                    (c1_lo, c1_hi),
                    (c2_lo, c2_hi),
                    (c3_lo, c3_hi),
                    (c4_lo, c4_hi),
                    (c5_lo, c5_hi),
                ];
                let mut tmp = [0.0f32; 16];
                for (r, (lo, hi)) in accs.into_iter().enumerate().take(rows) {
                    let sp = _mm256_set1_ps(*ps_ptr.add(r));
                    let alpha = _mm256_set1_ps(*alpha_ptr.add(r));
                    let val_lo = _mm256_mul_ps(_mm256_cvtepi32_ps(lo), _mm256_mul_ps(sv_lo, sp));
                    let dst = out_base.add(r * out_stride + panel * 16);
                    if cols == 16 {
                        let val_hi =
                            _mm256_mul_ps(_mm256_cvtepi32_ps(hi), _mm256_mul_ps(sv_hi, sp));
                        _mm256_storeu_ps(dst, _mm256_fmadd_ps(_mm256_loadu_ps(dst), alpha, val_lo));
                        _mm256_storeu_ps(
                            dst.add(8),
                            _mm256_fmadd_ps(_mm256_loadu_ps(dst.add(8)), alpha, val_hi),
                        );
                    } else if cols == 8 {
                        _mm256_storeu_ps(dst, _mm256_fmadd_ps(_mm256_loadu_ps(dst), alpha, val_lo));
                    } else {
                        let val_hi =
                            _mm256_mul_ps(_mm256_cvtepi32_ps(hi), _mm256_mul_ps(sv_hi, sp));
                        std::ptr::copy_nonoverlapping(dst, tmp.as_mut_ptr(), cols);
                        let res_lo = _mm256_fmadd_ps(_mm256_loadu_ps(tmp.as_ptr()), alpha, val_lo);
                        let res_hi =
                            _mm256_fmadd_ps(_mm256_loadu_ps(tmp.as_ptr().add(8)), alpha, val_hi);
                        _mm256_storeu_ps(tmp.as_mut_ptr(), res_lo);
                        _mm256_storeu_ps(tmp.as_mut_ptr().add(8), res_hi);
                        std::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, cols);
                    }
                }
            }
            q_start += 6;
        }
    }
}

impl Int8Isa for AvxVnniInt8 {
    const GEMM_MR: usize = 6;
    const QK_MR: usize = 6;
    const PV_MR: usize = 6;
    const K_ZERO_BYTE: u8 = 128;

    #[inline(always)]
    unsafe fn quantize_activation_rows(
        self,
        x: *const f32,
        start_row: usize,
        end_row: usize,
        in_dim: usize,
        smooth_inv: *const f32,
        q_x: *mut u8,
        _abs_x: *mut u8,
        scale_a: *mut f32,
    ) {
        unsafe {
            quantize_activation_rows_avx_vnni(
                x, start_row, end_row, in_dim, smooth_inv, q_x, scale_a,
            );
        }
    }

    #[inline(always)]
    unsafe fn gemm_panels(
        self,
        q_x: *const u8,
        _abs_x: *const u8,
        scale_a: *const f32,
        in_dim: usize,
        start_row: usize,
        end_row: usize,
        packed_base: *const i8,
        scale_w_base: *const f32,
        colsum_w_base: *const f32,
        bias_base: *const f32,
        bias_present: bool,
        panel_start: usize,
        panel_end: usize,
        out_base: *mut f32,
        out_stride: usize,
    ) {
        unsafe {
            let panel_bytes = in_dim * 16;
            for p in panel_start..panel_end {
                let n = p * 16;
                let panel_ptr = packed_base.add(p * panel_bytes);
                let sw_ptr = scale_w_base.add(n);
                let cs_ptr = colsum_w_base.add(n);
                let bias_ptr = if bias_present {
                    bias_base.add(n)
                } else {
                    std::ptr::null()
                };
                let mut row = start_row;
                while row < end_row {
                    let valid_rows = (end_row - row).min(6);
                    micro_6x16_avx_vnni(
                        q_x.add(row * in_dim),
                        in_dim,
                        panel_ptr,
                        in_dim,
                        out_base.add(row * out_stride + n),
                        out_stride,
                        valid_rows,
                        sw_ptr,
                        cs_ptr,
                        scale_a.add(row),
                        bias_ptr,
                        bias_present,
                    );
                    row += 6;
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn pack_key_panel(
        self,
        k: &[f32],
        k_stride: usize,
        k_head_offset: usize,
        head_dim: usize,
        keys: usize,
        valid: Option<&[u8]>,
        mean: &[f32],
        panel: usize,
        dst: &mut [u8],
        scale_out: &mut f32,
    ) {
        unsafe {
            pack_key_panel_avx_vnni(
                k,
                k_stride,
                k_head_offset,
                head_dim,
                keys,
                valid,
                mean,
                panel,
                dst,
                scale_out,
            );
        }
    }

    #[inline(always)]
    unsafe fn quantize_queries(
        self,
        q: &[f32],
        q_stride: usize,
        q_head_offset: usize,
        head_dim: usize,
        queries: usize,
        q_i8: &mut [i8],
        _q_abs: &mut [u8],
        q_scales: &mut [f32],
        q_sums: &mut [i32],
    ) {
        unsafe {
            quantize_queries_avx_vnni(
                q,
                q_stride,
                q_head_offset,
                head_dim,
                queries,
                q_i8,
                q_scales,
                q_sums,
            );
        }
    }

    #[inline(always)]
    unsafe fn qk_panels(
        self,
        q_i8: &[i8],
        _q_abs: &[u8],
        q_stride: usize,
        q_scales: &[f32],
        q_sums: &[i32],
        k_panels: &[u8],
        k_scales: &[f32],
        head_dim: usize,
        queries: usize,
        keys: usize,
        out: &mut [f32],
        out_stride: usize,
    ) {
        unsafe {
            qk_panels_avx_vnni(
                q_i8, q_stride, q_scales, q_sums, k_panels, k_scales, head_dim, queries, keys, out,
                out_stride,
            );
        }
    }

    #[inline(always)]
    unsafe fn pack_value_block(
        self,
        v: &[f32],
        v_stride: usize,
        v_head_offset: usize,
        head_dim: usize,
        keys: usize,
        valid: Option<&[u8]>,
        block: usize,
        padded_head_dim: usize,
        out: &mut [i8],
        scales: &mut [f32],
        colsums_128: &mut [f32],
    ) {
        unsafe {
            pack_value_block_avx_vnni(
                v,
                v_stride,
                v_head_offset,
                head_dim,
                keys,
                valid,
                block,
                padded_head_dim,
                out,
                scales,
                colsums_128,
            );
        }
    }

    #[inline(always)]
    unsafe fn exp_rows_quant_p(
        self,
        values: &[f32],
        rows: usize,
        cols: usize,
        shifts: &[f32],
        block_maxes: &[f32],
        active: &[bool],
        has_neg_inf: bool,
        p_buf: &mut [u8],
        _p_abs: &mut [u8],
        p_scales: &mut [f32],
        sums: &mut [f32],
    ) {
        unsafe {
            exp_rows_quant_p_avx_vnni(
                values,
                rows,
                cols,
                shifts,
                block_maxes,
                active,
                has_neg_inf,
                p_buf,
                p_scales,
                sums,
            );
        }
    }

    #[inline(always)]
    unsafe fn pv_block(
        self,
        p_buf: &[u8],
        _p_abs: &[u8],
        p_scales: &[f32],
        row_alphas: &[f32],
        v_block_ptr: *const i8,
        v_scale_ptr: *const f32,
        _v_colsum128_ptr: *const f32,
        padded_head_dim: usize,
        head_dim: usize,
        queries: usize,
        key_count: usize,
        out: &mut [f32],
        out_stride: usize,
        out_head_offset: usize,
    ) {
        unsafe {
            pv_block_avx_vnni(
                p_buf,
                p_scales,
                row_alphas,
                v_block_ptr,
                v_scale_ptr,
                padded_head_dim,
                head_dim,
                queries,
                key_count,
                out,
                out_stride,
                out_head_offset,
            );
        }
    }
}
