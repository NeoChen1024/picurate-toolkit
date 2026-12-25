//! AVX512-VNNI INT8 implementation (_mm512_dpbusd_epi32, 8x32 + 8x16 GEMM).

use super::{Avx512VnniInt8, Int8Isa};
use crate::simd::float::{Avx512F32, FloatIsa};
use std::arch::x86_64::*;

/// 8-row x 32-col (2 panels) AVX512-VNNI GEMM microkernel (16 `zmm` accumulators + 2 weights +
/// broadcast activation <= 20 `zmm` registers, zero spills, halved activation broadcast traffic).
#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_8x32_vnni(
    qx: *const u8,
    x_stride: usize,
    weight0: *const i8,
    weight1: *const i8,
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
        let mut c00 = _mm512_setzero_si512();
        let mut c01 = _mm512_setzero_si512();
        let mut c10 = _mm512_setzero_si512();
        let mut c11 = _mm512_setzero_si512();
        let mut c20 = _mm512_setzero_si512();
        let mut c21 = _mm512_setzero_si512();
        let mut c30 = _mm512_setzero_si512();
        let mut c31 = _mm512_setzero_si512();
        let mut c40 = _mm512_setzero_si512();
        let mut c41 = _mm512_setzero_si512();
        let mut c50 = _mm512_setzero_si512();
        let mut c51 = _mm512_setzero_si512();
        let mut c60 = _mm512_setzero_si512();
        let mut c61 = _mm512_setzero_si512();
        let mut c70 = _mm512_setzero_si512();
        let mut c71 = _mm512_setzero_si512();

        let r0 = qx;
        let r1 = r0.add(x_stride);
        let r2 = r1.add(x_stride);
        let r3 = r2.add(x_stride);
        let r4 = r3.add(x_stride);
        let r5 = r4.add(x_stride);
        let r6 = r5.add(x_stride);
        let r7 = r6.add(x_stride);

        let mut bp0 = weight0;
        let mut bp1 = weight1;
        let mut kk = 0usize;

        macro_rules! step_k {
            ($k_off:expr) => {{
                let w0 = _mm512_loadu_si512(bp0 as *const __m512i);
                let w1 = _mm512_loadu_si512(bp1 as *const __m512i);
                bp0 = bp0.add(64);
                bp1 = bp1.add(64);

                let a0 = _mm512_set1_epi32(
                    std::ptr::read_unaligned(r0.add($k_off) as *const u32) as i32
                );
                c00 = _mm512_dpbusd_epi32(c00, a0, w0);
                c01 = _mm512_dpbusd_epi32(c01, a0, w1);

                let a1 = _mm512_set1_epi32(
                    std::ptr::read_unaligned(r1.add($k_off) as *const u32) as i32
                );
                c10 = _mm512_dpbusd_epi32(c10, a1, w0);
                c11 = _mm512_dpbusd_epi32(c11, a1, w1);

                let a2 = _mm512_set1_epi32(
                    std::ptr::read_unaligned(r2.add($k_off) as *const u32) as i32
                );
                c20 = _mm512_dpbusd_epi32(c20, a2, w0);
                c21 = _mm512_dpbusd_epi32(c21, a2, w1);

                let a3 = _mm512_set1_epi32(
                    std::ptr::read_unaligned(r3.add($k_off) as *const u32) as i32
                );
                c30 = _mm512_dpbusd_epi32(c30, a3, w0);
                c31 = _mm512_dpbusd_epi32(c31, a3, w1);

                let a4 = _mm512_set1_epi32(
                    std::ptr::read_unaligned(r4.add($k_off) as *const u32) as i32
                );
                c40 = _mm512_dpbusd_epi32(c40, a4, w0);
                c41 = _mm512_dpbusd_epi32(c41, a4, w1);

                let a5 = _mm512_set1_epi32(
                    std::ptr::read_unaligned(r5.add($k_off) as *const u32) as i32
                );
                c50 = _mm512_dpbusd_epi32(c50, a5, w0);
                c51 = _mm512_dpbusd_epi32(c51, a5, w1);

                let a6 = _mm512_set1_epi32(
                    std::ptr::read_unaligned(r6.add($k_off) as *const u32) as i32
                );
                c60 = _mm512_dpbusd_epi32(c60, a6, w0);
                c61 = _mm512_dpbusd_epi32(c61, a6, w1);

                let a7 = _mm512_set1_epi32(
                    std::ptr::read_unaligned(r7.add($k_off) as *const u32) as i32
                );
                c70 = _mm512_dpbusd_epi32(c70, a7, w0);
                c71 = _mm512_dpbusd_epi32(c71, a7, w1);
            }};
        }

        while kk + 8 <= k_len {
            _mm_prefetch(bp0.add(128) as *const i8, _MM_HINT_T0);
            _mm_prefetch(bp1.add(128) as *const i8, _MM_HINT_T0);
            step_k!(kk);
            step_k!(kk + 4);
            kk += 8;
        }
        while kk < k_len {
            step_k!(kk);
            kk += 4;
        }

        let sw0 = _mm512_loadu_ps(scale_w);
        let sw1 = _mm512_loadu_ps(scale_w.add(16));
        let corr0 = _mm512_slli_epi32::<7>(_mm512_cvtps_epi32(_mm512_loadu_ps(colsum)));
        let corr1 = _mm512_slli_epi32::<7>(_mm512_cvtps_epi32(_mm512_loadu_ps(colsum.add(16))));
        let (b0, b1) = if bias_present {
            (_mm512_loadu_ps(bias), _mm512_loadu_ps(bias.add(16)))
        } else {
            (_mm512_setzero_ps(), _mm512_setzero_ps())
        };
        let accs = [
            (c00, c01),
            (c10, c11),
            (c20, c21),
            (c30, c31),
            (c40, c41),
            (c50, c51),
            (c60, c61),
            (c70, c71),
        ];
        for (row, (acc0, acc1)) in accs.into_iter().enumerate().take(valid_rows) {
            let sa = _mm512_set1_ps(*scale_a.add(row));
            let mut v0 = _mm512_mul_ps(
                _mm512_cvtepi32_ps(_mm512_sub_epi32(acc0, corr0)),
                _mm512_mul_ps(sw0, sa),
            );
            let mut v1 = _mm512_mul_ps(
                _mm512_cvtepi32_ps(_mm512_sub_epi32(acc1, corr1)),
                _mm512_mul_ps(sw1, sa),
            );
            if bias_present {
                v0 = _mm512_add_ps(v0, b0);
                v1 = _mm512_add_ps(v1, b1);
            }
            let dst = out.add(row * out_stride);
            _mm512_storeu_ps(dst, v0);
            _mm512_storeu_ps(dst.add(16), v1);
        }
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_8x16_vnni(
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
        let mut c0 = _mm512_setzero_si512();
        let mut c1 = _mm512_setzero_si512();
        let mut c2 = _mm512_setzero_si512();
        let mut c3 = _mm512_setzero_si512();
        let mut c4 = _mm512_setzero_si512();
        let mut c5 = _mm512_setzero_si512();
        let mut c6 = _mm512_setzero_si512();
        let mut c7 = _mm512_setzero_si512();

        let r0 = qx;
        let r1 = r0.add(x_stride);
        let r2 = r1.add(x_stride);
        let r3 = r2.add(x_stride);
        let r4 = r3.add(x_stride);
        let r5 = r4.add(x_stride);
        let r6 = r5.add(x_stride);
        let r7 = r6.add(x_stride);

        let mut bp = weight;
        let mut kk = 0usize;
        macro_rules! step_k {
            ($k_off:expr) => {{
                let w = _mm512_loadu_si512(bp as *const __m512i);
                bp = bp.add(64);
                c0 = _mm512_dpbusd_epi32(
                    c0,
                    _mm512_set1_epi32(std::ptr::read_unaligned(r0.add($k_off) as *const u32) as i32),
                    w,
                );
                c1 = _mm512_dpbusd_epi32(
                    c1,
                    _mm512_set1_epi32(std::ptr::read_unaligned(r1.add($k_off) as *const u32) as i32),
                    w,
                );
                c2 = _mm512_dpbusd_epi32(
                    c2,
                    _mm512_set1_epi32(std::ptr::read_unaligned(r2.add($k_off) as *const u32) as i32),
                    w,
                );
                c3 = _mm512_dpbusd_epi32(
                    c3,
                    _mm512_set1_epi32(std::ptr::read_unaligned(r3.add($k_off) as *const u32) as i32),
                    w,
                );
                c4 = _mm512_dpbusd_epi32(
                    c4,
                    _mm512_set1_epi32(std::ptr::read_unaligned(r4.add($k_off) as *const u32) as i32),
                    w,
                );
                c5 = _mm512_dpbusd_epi32(
                    c5,
                    _mm512_set1_epi32(std::ptr::read_unaligned(r5.add($k_off) as *const u32) as i32),
                    w,
                );
                c6 = _mm512_dpbusd_epi32(
                    c6,
                    _mm512_set1_epi32(std::ptr::read_unaligned(r6.add($k_off) as *const u32) as i32),
                    w,
                );
                c7 = _mm512_dpbusd_epi32(
                    c7,
                    _mm512_set1_epi32(std::ptr::read_unaligned(r7.add($k_off) as *const u32) as i32),
                    w,
                );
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
        let sw = _mm512_loadu_ps(scale_w);
        let corr = _mm512_slli_epi32::<7>(_mm512_cvtps_epi32(_mm512_loadu_ps(colsum)));
        let bias_v = if bias_present {
            _mm512_loadu_ps(bias)
        } else {
            _mm512_setzero_ps()
        };
        let accs = [c0, c1, c2, c3, c4, c5, c6, c7];
        for (row, &acc) in accs.iter().enumerate().take(valid_rows) {
            let sa = _mm512_set1_ps(*scale_a.add(row));
            let mut val = _mm512_mul_ps(
                _mm512_cvtepi32_ps(_mm512_sub_epi32(acc, corr)),
                _mm512_mul_ps(sw, sa),
            );
            if bias_present {
                val = _mm512_add_ps(val, bias_v);
            }
            _mm512_storeu_ps(out.add(row * out_stride), val);
        }
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_6x32_vnni_pv(
    p_rows: *const u8,
    p_scales: *const f32,
    row_alphas: *const f32,
    v_panel: *const i8,
    scale_v: *const f32,
    key_groups: usize,
    out: *mut f32,
    out_stride: usize,
    valid_rows: usize,
) {
    unsafe {
        let mut a00 = _mm512_setzero_si512();
        let mut a01 = _mm512_setzero_si512();
        let mut a10 = _mm512_setzero_si512();
        let mut a11 = _mm512_setzero_si512();
        let mut a20 = _mm512_setzero_si512();
        let mut a21 = _mm512_setzero_si512();
        let mut a30 = _mm512_setzero_si512();
        let mut a31 = _mm512_setzero_si512();
        let mut a40 = _mm512_setzero_si512();
        let mut a41 = _mm512_setzero_si512();
        let mut a50 = _mm512_setzero_si512();
        let mut a51 = _mm512_setzero_si512();
        let mut p0 = p_rows;
        let mut p1 = p_rows.add(32);
        let mut p2 = p_rows.add(64);
        let mut p3 = p_rows.add(96);
        let mut p4 = p_rows.add(128);
        let mut p5 = p_rows.add(160);
        let mut vp = v_panel;
        for _ in 0..key_groups {
            let v0 = _mm512_loadu_si512(vp as *const __m512i);
            let v1 = _mm512_loadu_si512(vp.add(512) as *const __m512i);
            vp = vp.add(64);
            let q0 = _mm512_set1_epi32(std::ptr::read_unaligned(p0 as *const u32) as i32);
            let q1 = _mm512_set1_epi32(std::ptr::read_unaligned(p1 as *const u32) as i32);
            let q2 = _mm512_set1_epi32(std::ptr::read_unaligned(p2 as *const u32) as i32);
            let q3 = _mm512_set1_epi32(std::ptr::read_unaligned(p3 as *const u32) as i32);
            let q4 = _mm512_set1_epi32(std::ptr::read_unaligned(p4 as *const u32) as i32);
            let q5 = _mm512_set1_epi32(std::ptr::read_unaligned(p5 as *const u32) as i32);
            p0 = p0.add(4);
            p1 = p1.add(4);
            p2 = p2.add(4);
            p3 = p3.add(4);
            p4 = p4.add(4);
            p5 = p5.add(4);
            a00 = _mm512_dpbusd_epi32(a00, q0, v0);
            a01 = _mm512_dpbusd_epi32(a01, q0, v1);
            a10 = _mm512_dpbusd_epi32(a10, q1, v0);
            a11 = _mm512_dpbusd_epi32(a11, q1, v1);
            a20 = _mm512_dpbusd_epi32(a20, q2, v0);
            a21 = _mm512_dpbusd_epi32(a21, q2, v1);
            a30 = _mm512_dpbusd_epi32(a30, q3, v0);
            a31 = _mm512_dpbusd_epi32(a31, q3, v1);
            a40 = _mm512_dpbusd_epi32(a40, q4, v0);
            a41 = _mm512_dpbusd_epi32(a41, q4, v1);
            a50 = _mm512_dpbusd_epi32(a50, q5, v0);
            a51 = _mm512_dpbusd_epi32(a51, q5, v1);
        }
        let sc0 = _mm512_loadu_ps(scale_v);
        let sc1 = _mm512_loadu_ps(scale_v.add(16));
        let rows = [
            (a00, a01),
            (a10, a11),
            (a20, a21),
            (a30, a31),
            (a40, a41),
            (a50, a51),
        ];
        for (r, (acc0, acc1)) in rows.into_iter().enumerate().take(valid_rows) {
            let sp = _mm512_set1_ps(*p_scales.add(r));
            let alpha = _mm512_set1_ps(*row_alphas.add(r));
            let val0 = _mm512_mul_ps(_mm512_cvtepi32_ps(acc0), _mm512_mul_ps(sc0, sp));
            let val1 = _mm512_mul_ps(_mm512_cvtepi32_ps(acc1), _mm512_mul_ps(sc1, sp));
            let dst0 = out.add(r * out_stride);
            let dst1 = dst0.add(16);
            _mm512_storeu_ps(dst0, _mm512_fmadd_ps(_mm512_loadu_ps(dst0), alpha, val0));
            _mm512_storeu_ps(dst1, _mm512_fmadd_ps(_mm512_loadu_ps(dst1), alpha, val1));
        }
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_6x16_vnni_pv(
    p_rows: *const u8,
    p_scales: *const f32,
    row_alphas: *const f32,
    v_panel: *const i8,
    scale_v: *const f32,
    key_groups: usize,
    out: *mut f32,
    out_stride: usize,
    valid_rows: usize,
    valid_cols: usize,
) {
    unsafe {
        let mut c0 = _mm512_setzero_si512();
        let mut c1 = _mm512_setzero_si512();
        let mut c2 = _mm512_setzero_si512();
        let mut c3 = _mm512_setzero_si512();
        let mut c4 = _mm512_setzero_si512();
        let mut c5 = _mm512_setzero_si512();
        let mut p0 = p_rows;
        let mut p1 = p_rows.add(32);
        let mut p2 = p_rows.add(64);
        let mut p3 = p_rows.add(96);
        let mut p4 = p_rows.add(128);
        let mut p5 = p_rows.add(160);
        let mut vp = v_panel;
        for _ in 0..key_groups {
            let v = _mm512_loadu_si512(vp as *const __m512i);
            vp = vp.add(64);
            c0 = _mm512_dpbusd_epi32(
                c0,
                _mm512_set1_epi32(std::ptr::read_unaligned(p0 as *const u32) as i32),
                v,
            );
            c1 = _mm512_dpbusd_epi32(
                c1,
                _mm512_set1_epi32(std::ptr::read_unaligned(p1 as *const u32) as i32),
                v,
            );
            c2 = _mm512_dpbusd_epi32(
                c2,
                _mm512_set1_epi32(std::ptr::read_unaligned(p2 as *const u32) as i32),
                v,
            );
            c3 = _mm512_dpbusd_epi32(
                c3,
                _mm512_set1_epi32(std::ptr::read_unaligned(p3 as *const u32) as i32),
                v,
            );
            c4 = _mm512_dpbusd_epi32(
                c4,
                _mm512_set1_epi32(std::ptr::read_unaligned(p4 as *const u32) as i32),
                v,
            );
            c5 = _mm512_dpbusd_epi32(
                c5,
                _mm512_set1_epi32(std::ptr::read_unaligned(p5 as *const u32) as i32),
                v,
            );
            p0 = p0.add(4);
            p1 = p1.add(4);
            p2 = p2.add(4);
            p3 = p3.add(4);
            p4 = p4.add(4);
            p5 = p5.add(4);
        }
        let sc = _mm512_loadu_ps(scale_v);
        let mask: __mmask16 = if valid_cols >= 16 {
            u16::MAX
        } else {
            ((1u32 << valid_cols) - 1) as u16
        };
        let accs = [c0, c1, c2, c3, c4, c5];
        for (r, &acc) in accs.iter().enumerate().take(valid_rows) {
            let val = _mm512_mul_ps(
                _mm512_cvtepi32_ps(acc),
                _mm512_mul_ps(sc, _mm512_set1_ps(*p_scales.add(r))),
            );
            let alpha = _mm512_set1_ps(*row_alphas.add(r));
            let dst = out.add(r * out_stride);
            if valid_cols == 16 {
                _mm512_storeu_ps(dst, _mm512_fmadd_ps(_mm512_loadu_ps(dst), alpha, val));
            } else {
                let old = _mm512_maskz_loadu_ps(mask, dst);
                _mm512_mask_storeu_ps(dst, mask, _mm512_fmadd_ps(old, alpha, val));
            }
        }
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn quantize_activation_rows_vnni(
    x: *const f32,
    start_row: usize,
    end_row: usize,
    in_dim: usize,
    smooth_inv: *const f32,
    q_x: *mut u8,
    scale_a: *mut f32,
) {
    unsafe {
        let zero = _mm512_setzero_ps();
        let min_q = _mm512_set1_ps(-127.0);
        let max_q = _mm512_set1_ps(127.0);
        let offset128 = _mm512_set1_epi32(128);
        for row in start_row..end_row {
            let x_row = x.add(row * in_dim);
            let dst = q_x.add(row * in_dim);
            if smooth_inv.is_null() {
                let mut max_vec = zero;
                let mut j = 0usize;
                while j + 16 <= in_dim {
                    max_vec = _mm512_max_ps(max_vec, _mm512_abs_ps(_mm512_loadu_ps(x_row.add(j))));
                    j += 16;
                }
                let mut max_abs = _mm512_reduce_max_ps(max_vec);
                while j < in_dim {
                    max_abs = max_abs.max((*x_row.add(j)).abs());
                    j += 1;
                }
                let scale = (max_abs / 127.0).max(1e-12);
                *scale_a.add(row) = scale;
                let inv = 1.0 / scale;
                let inv_vec = _mm512_set1_ps(inv);
                let mut j = 0usize;
                while j + 16 <= in_dim {
                    let v = _mm512_mul_ps(_mm512_loadu_ps(x_row.add(j)), inv_vec);
                    let clamped = _mm512_min_ps(_mm512_max_ps(v, min_q), max_q);
                    let q = _mm512_add_epi32(_mm512_cvtps_epi32(clamped), offset128);
                    _mm_storeu_si128(dst.add(j) as *mut __m128i, _mm512_cvtusepi32_epi8(q));
                    j += 16;
                }
                while j < in_dim {
                    let q = (*x_row.add(j) * inv).round_ties_even().clamp(-127.0, 127.0) as i32;
                    *dst.add(j) = (q + 128) as u8;
                    j += 1;
                }
                continue;
            }
            let mut max_vec = zero;
            let mut j = 0usize;
            while j + 16 <= in_dim {
                let v = _mm512_mul_ps(
                    _mm512_loadu_ps(x_row.add(j)),
                    _mm512_loadu_ps(smooth_inv.add(j)),
                );
                max_vec = _mm512_max_ps(max_vec, _mm512_abs_ps(v));
                j += 16;
            }
            let mut max_abs = _mm512_reduce_max_ps(max_vec);
            while j < in_dim {
                max_abs = max_abs.max((*x_row.add(j) * *smooth_inv.add(j)).abs());
                j += 1;
            }
            let scale = (max_abs / 127.0).max(1e-12);
            *scale_a.add(row) = scale;
            let inv = 1.0 / scale;
            let inv_vec = _mm512_set1_ps(inv);
            let mut j = 0usize;
            while j + 16 <= in_dim {
                let v = _mm512_mul_ps(
                    _mm512_mul_ps(
                        _mm512_loadu_ps(x_row.add(j)),
                        _mm512_loadu_ps(smooth_inv.add(j)),
                    ),
                    inv_vec,
                );
                let clamped = _mm512_min_ps(_mm512_max_ps(v, min_q), max_q);
                let q = _mm512_add_epi32(_mm512_cvtps_epi32(clamped), offset128);
                _mm_storeu_si128(dst.add(j) as *mut __m128i, _mm512_cvtusepi32_epi8(q));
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

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_key_panel_vnni(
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
        dst.fill(128);
        let start = panel * 16;
        let end = (start + 16).min(keys);
        let chunks = head_dim / 16;
        let tail = head_dim % 16;
        let tail_mask: __mmask16 = if tail == 0 {
            0
        } else {
            ((1u32 << tail) - 1) as u16
        };
        let mut max_vec = _mm512_setzero_ps();
        for j in start..end {
            if valid.is_some_and(|mask| mask[j] == 0) {
                continue;
            }
            let row = k.as_ptr().add(j * k_stride + k_head_offset);
            for c in 0..chunks {
                let v = _mm512_sub_ps(
                    _mm512_loadu_ps(row.add(c * 16)),
                    _mm512_loadu_ps(mean.as_ptr().add(c * 16)),
                );
                max_vec = _mm512_max_ps(max_vec, _mm512_abs_ps(v));
            }
            if tail > 0 {
                let off = chunks * 16;
                let v = _mm512_sub_ps(
                    _mm512_maskz_loadu_ps(tail_mask, row.add(off)),
                    _mm512_maskz_loadu_ps(tail_mask, mean.as_ptr().add(off)),
                );
                max_vec = _mm512_max_ps(max_vec, _mm512_abs_ps(v));
            }
        }
        let scale = (_mm512_reduce_max_ps(max_vec) / 127.0).max(1e-12);
        *scale_out = scale;
        let inv = _mm512_set1_ps(1.0 / scale);
        let min_q = _mm512_set1_ps(-127.0);
        let max_q = _mm512_set1_ps(127.0);
        let offset128 = _mm512_set1_epi32(128);
        let mut tmp = [0u8; 16];
        for j in start..end {
            if valid.is_some_and(|mask| mask[j] == 0) {
                continue;
            }
            let lane = j - start;
            let row = k.as_ptr().add(j * k_stride + k_head_offset);
            for c in 0..chunks {
                let off = c * 16;
                let v = _mm512_mul_ps(
                    _mm512_sub_ps(
                        _mm512_loadu_ps(row.add(off)),
                        _mm512_loadu_ps(mean.as_ptr().add(off)),
                    ),
                    inv,
                );
                let q = _mm512_add_epi32(
                    _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(v, min_q), max_q)),
                    offset128,
                );
                _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, _mm512_cvtusepi32_epi8(q));
                for g in 0..4 {
                    std::ptr::copy_nonoverlapping(
                        tmp.as_ptr().add(g * 4),
                        dst.as_mut_ptr().add(((off / 4) + g) * 64 + lane * 4),
                        4,
                    );
                }
            }
            if tail > 0 {
                let off = chunks * 16;
                let v = _mm512_mul_ps(
                    _mm512_sub_ps(
                        _mm512_maskz_loadu_ps(tail_mask, row.add(off)),
                        _mm512_maskz_loadu_ps(tail_mask, mean.as_ptr().add(off)),
                    ),
                    inv,
                );
                let q = _mm512_add_epi32(
                    _mm512_cvtps_epi32(_mm512_min_ps(_mm512_max_ps(v, min_q), max_q)),
                    offset128,
                );
                _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, _mm512_cvtusepi32_epi8(q));
                for g in 0..(tail / 4) {
                    std::ptr::copy_nonoverlapping(
                        tmp.as_ptr().add(g * 4),
                        dst.as_mut_ptr().add(((off / 4) + g) * 64 + lane * 4),
                        4,
                    );
                }
            }
        }
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn quantize_queries_vnni(
    q: &[f32],
    q_stride: usize,
    q_head_offset: usize,
    head_dim: usize,
    queries: usize,
    q_i8: &mut [i8],
    q_scales: &mut [f32],
    q_sums: &mut [i32],
) {
    unsafe {
        let chunks = head_dim / 16;
        let tail = head_dim % 16;
        let tail_mask: __mmask16 = if tail == 0 {
            0
        } else {
            ((1u32 << tail) - 1) as u16
        };
        let sign_bit = _mm_set1_epi8(-128i8);
        let min_q = _mm512_set1_ps(-127.0);
        let max_q = _mm512_set1_ps(127.0);
        let offset128 = _mm512_set1_epi32(128);
        for qi in 0..queries {
            let row = q.as_ptr().add(qi * q_stride + q_head_offset);
            let mut max_vec = _mm512_setzero_ps();
            for c in 0..chunks {
                max_vec = _mm512_max_ps(max_vec, _mm512_abs_ps(_mm512_loadu_ps(row.add(c * 16))));
            }
            if tail > 0 {
                max_vec = _mm512_max_ps(
                    max_vec,
                    _mm512_abs_ps(_mm512_maskz_loadu_ps(tail_mask, row.add(chunks * 16))),
                );
            }
            let scale = (_mm512_reduce_max_ps(max_vec) / 127.0).max(1e-12);
            q_scales[qi] = scale;
            let inv = 1.0 / scale;
            let inv_vec = _mm512_set1_ps(inv);
            let dst = q_i8.as_mut_ptr().add(qi * head_dim);
            let mut sum_vec = _mm512_setzero_si512();
            for c in 0..chunks {
                let off = c * 16;
                let clamped = _mm512_min_ps(
                    _mm512_max_ps(_mm512_mul_ps(_mm512_loadu_ps(row.add(off)), inv_vec), min_q),
                    max_q,
                );
                let qi32 = _mm512_cvtps_epi32(clamped);
                sum_vec = _mm512_add_epi32(sum_vec, qi32);
                let bytes = _mm512_cvtusepi32_epi8(_mm512_add_epi32(qi32, offset128));
                _mm_storeu_si128(dst.add(off) as *mut __m128i, _mm_xor_si128(bytes, sign_bit));
            }
            let mut sum = _mm512_reduce_add_epi32(sum_vec);
            for d in chunks * 16..head_dim {
                let qv = (*row.add(d) * inv).round_ties_even().clamp(-127.0, 127.0) as i32;
                *dst.add(d) = qv as i8;
                sum += qv;
            }
            q_sums[qi] = sum;
        }
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn qk_panels_vnni(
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
            let mask: __mmask16 = if cols == 16 {
                u16::MAX
            } else {
                ((1u32 << cols) - 1) as u16
            };
            let mut qi = 0usize;
            while qi < queries {
                let rows = (queries - qi).min(8);
                let q0 = q_ptr.add(qi * q_stride);
                let q1 = q0.add(q_stride);
                let q2 = q1.add(q_stride);
                let q3 = q2.add(q_stride);
                let q4 = q3.add(q_stride);
                let q5 = q4.add(q_stride);
                let q6 = q5.add(q_stride);
                let q7 = q6.add(q_stride);
                let mut c0 = _mm512_setzero_si512();
                let mut c1 = _mm512_setzero_si512();
                let mut c2 = _mm512_setzero_si512();
                let mut c3 = _mm512_setzero_si512();
                let mut c4 = _mm512_setzero_si512();
                let mut c5 = _mm512_setzero_si512();
                let mut c6 = _mm512_setzero_si512();
                let mut c7 = _mm512_setzero_si512();
                for dg in 0..d4 {
                    let kv = _mm512_loadu_si512(panel_ptr.add(dg * 64) as *const __m512i);
                    c0 = _mm512_dpbusd_epi32(
                        c0,
                        kv,
                        _mm512_set1_epi32(std::ptr::read_unaligned(q0.add(dg * 4) as *const i32)),
                    );
                    c1 = _mm512_dpbusd_epi32(
                        c1,
                        kv,
                        _mm512_set1_epi32(std::ptr::read_unaligned(q1.add(dg * 4) as *const i32)),
                    );
                    c2 = _mm512_dpbusd_epi32(
                        c2,
                        kv,
                        _mm512_set1_epi32(std::ptr::read_unaligned(q2.add(dg * 4) as *const i32)),
                    );
                    c3 = _mm512_dpbusd_epi32(
                        c3,
                        kv,
                        _mm512_set1_epi32(std::ptr::read_unaligned(q3.add(dg * 4) as *const i32)),
                    );
                    c4 = _mm512_dpbusd_epi32(
                        c4,
                        kv,
                        _mm512_set1_epi32(std::ptr::read_unaligned(q4.add(dg * 4) as *const i32)),
                    );
                    c5 = _mm512_dpbusd_epi32(
                        c5,
                        kv,
                        _mm512_set1_epi32(std::ptr::read_unaligned(q5.add(dg * 4) as *const i32)),
                    );
                    c6 = _mm512_dpbusd_epi32(
                        c6,
                        kv,
                        _mm512_set1_epi32(std::ptr::read_unaligned(q6.add(dg * 4) as *const i32)),
                    );
                    c7 = _mm512_dpbusd_epi32(
                        c7,
                        kv,
                        _mm512_set1_epi32(std::ptr::read_unaligned(q7.add(dg * 4) as *const i32)),
                    );
                }
                let accs = [c0, c1, c2, c3, c4, c5, c6, c7];
                for (r, &acc) in accs.iter().enumerate().take(rows) {
                    let row_idx = qi + r;
                    let corr = _mm512_set1_epi32(*q_sums.get_unchecked(row_idx) << 7);
                    let scale = _mm512_set1_ps(*q_scales.get_unchecked(row_idx) * k_scale);
                    let vals =
                        _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(acc, corr)), scale);
                    let dst = out.as_mut_ptr().add(row_idx * out_stride + panel * 16);
                    if cols == 16 {
                        _mm512_storeu_ps(dst, vals);
                    } else {
                        _mm512_mask_storeu_ps(dst, mask, vals);
                    }
                }
                qi += 8;
            }
        }
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_value_block_vnni(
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
        let block_start = block * 32;
        let count = keys.saturating_sub(block_start).min(32);
        let panels = padded_head_dim / 16;
        let valid_key = |local: usize| {
            local < count && !valid.is_some_and(|mask| mask[block_start + local] == 0)
        };
        let min_q = _mm512_set1_ps(-127.0);
        let max_q = _mm512_set1_ps(127.0);
        let offset128 = _mm512_set1_epi32(128);
        let sign_bit = _mm_set1_epi8(-128i8);
        for panel in 0..panels {
            let dim_start = panel * 16;
            let cols = head_dim.saturating_sub(dim_start).min(16);
            let dim_mask: __mmask16 = if cols == 16 {
                u16::MAX
            } else if cols == 0 {
                0
            } else {
                ((1u32 << cols) - 1) as u16
            };
            let mut max_vec = _mm512_setzero_ps();
            for local in 0..count {
                if !valid_key(local) {
                    continue;
                }
                let row = v
                    .as_ptr()
                    .add((block_start + local) * v_stride + v_head_offset + dim_start);
                max_vec =
                    _mm512_max_ps(max_vec, _mm512_abs_ps(_mm512_maskz_loadu_ps(dim_mask, row)));
            }
            let scale_vec = _mm512_max_ps(
                _mm512_mul_ps(max_vec, _mm512_set1_ps(1.0 / 127.0)),
                _mm512_set1_ps(1e-12),
            );
            _mm512_storeu_ps(scales.as_mut_ptr().add(panel * 16), scale_vec);
            _mm512_storeu_ps(
                colsums_128.as_mut_ptr().add(panel * 16),
                _mm512_setzero_ps(),
            );
            let inv_vec = _mm512_div_ps(_mm512_set1_ps(1.0), scale_vec);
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
                    let x = _mm512_maskz_loadu_ps(dim_mask, row);
                    let clamped =
                        _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(x, inv_vec), min_q), max_q);
                    let bytes = _mm512_cvtusepi32_epi8(_mm512_add_epi32(
                        _mm512_cvtps_epi32(clamped),
                        offset128,
                    ));
                    *row_bytes = _mm_xor_si128(bytes, sign_bit);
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

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn exp_rows_quant_p_vnni(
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
    let f = Avx512F32;
    unsafe {
        debug_assert!(rows <= 32);
        let mut inv_scales = [0.0f32; 32];
        let inv255 = _mm512_set1_ps(1.0 / 255.0);
        let min_scale = _mm512_set1_ps(1e-12);
        let one = _mm512_set1_ps(1.0);
        let mut r = 0usize;
        while r < rows {
            let rem = rows - r;
            let m: __mmask16 = if rem >= 16 {
                u16::MAX
            } else {
                ((1u32 << rem) - 1) as u16
            };
            let bmax = _mm512_maskz_loadu_ps(m, block_maxes.as_ptr().add(r));
            let sh = _mm512_maskz_loadu_ps(m, shifts.as_ptr().add(r));
            let sc = _mm512_max_ps(
                _mm512_mul_ps(f.fast_exp(_mm512_sub_ps(bmax, sh)), inv255),
                min_scale,
            );
            let inv_v = _mm512_div_ps(one, sc);
            _mm512_mask_storeu_ps(p_scales.as_mut_ptr().add(r), m, sc);
            _mm512_storeu_ps(inv_scales.as_mut_ptr().add(r), inv_v);
            r += 16;
        }

        let min_q = _mm512_set1_ps(0.0);
        let max_q = _mm512_set1_ps(255.0);

        if cols == 32 && !has_neg_inf {
            for qi in 0..rows {
                let dst = p_buf.as_mut_ptr().add(qi * 32);
                if !active[qi] {
                    std::ptr::write_bytes(dst, 0, 32);
                    p_scales[qi] = 0.0;
                    sums[qi] = 0.0;
                    continue;
                }
                let inv_vec = _mm512_set1_ps(inv_scales[qi]);
                let shift_vec = _mm512_set1_ps(shifts[qi]);
                let row_ptr = values.as_ptr().add(qi * 32);

                let e0 = f.fast_exp(_mm512_sub_ps(_mm512_loadu_ps(row_ptr), shift_vec));
                let e1 = f.fast_exp(_mm512_sub_ps(_mm512_loadu_ps(row_ptr.add(16)), shift_vec));
                sums[qi] = crate::simd::float::hsum512(_mm512_add_ps(e0, e1));

                let q0 = _mm512_cvtps_epi32(_mm512_min_ps(
                    _mm512_max_ps(_mm512_mul_ps(e0, inv_vec), min_q),
                    max_q,
                ));
                let q1 = _mm512_cvtps_epi32(_mm512_min_ps(
                    _mm512_max_ps(_mm512_mul_ps(e1, inv_vec), min_q),
                    max_q,
                ));
                _mm_storeu_si128(dst as *mut __m128i, _mm512_cvtusepi32_epi8(q0));
                _mm_storeu_si128(dst.add(16) as *mut __m128i, _mm512_cvtusepi32_epi8(q1));
            }
            return;
        }

        let neg_inf = _mm512_set1_ps(f32::NEG_INFINITY);
        let sentinel = _mm512_set1_ps(-1.0e30);
        let zero = _mm512_setzero_ps();
        let chunks = cols / 16;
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
            let inv_vec = _mm512_set1_ps(inv);
            let shift_vec = _mm512_set1_ps(shift);
            let row_ptr = values.as_ptr().add(qi * cols);
            let mut sum_vec = zero;
            for c in 0..chunks {
                let off = c * 16;
                let raw = _mm512_loadu_ps(row_ptr.add(off));
                let e = if has_neg_inf {
                    let is_masked = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(raw, neg_inf);
                    _mm512_mask_blend_ps(
                        is_masked,
                        f.fast_exp(_mm512_sub_ps(
                            _mm512_mask_blend_ps(is_masked, raw, sentinel),
                            shift_vec,
                        )),
                        zero,
                    )
                } else {
                    f.fast_exp(_mm512_sub_ps(raw, shift_vec))
                };
                sum_vec = _mm512_add_ps(sum_vec, e);
                let clamped = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(e, inv_vec), min_q), max_q);
                _mm_storeu_si128(
                    dst.as_mut_ptr().add(off) as *mut __m128i,
                    _mm512_cvtusepi32_epi8(_mm512_cvtps_epi32(clamped)),
                );
            }
            let mut sum = crate::simd::float::hsum512(sum_vec);
            for j in chunks * 16..cols {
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

impl Int8Isa for Avx512VnniInt8 {
    const GEMM_MR: usize = 8;
    const QK_MR: usize = 8;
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
            quantize_activation_rows_vnni(x, start_row, end_row, in_dim, smooth_inv, q_x, scale_a);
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
            let mut p = panel_start;
            while p + 2 <= panel_end {
                let n = p * 16;
                let w0 = packed_base.add(p * panel_bytes);
                let w1 = w0.add(panel_bytes);
                let sw = scale_w_base.add(n);
                let cs = colsum_w_base.add(n);
                let bp = if bias_present {
                    bias_base.add(n)
                } else {
                    std::ptr::null()
                };
                let mut row = start_row;
                while row < end_row {
                    let valid_rows = (end_row - row).min(8);
                    micro_8x32_vnni(
                        q_x.add(row * in_dim),
                        in_dim,
                        w0,
                        w1,
                        in_dim,
                        out_base.add(row * out_stride + n),
                        out_stride,
                        valid_rows,
                        sw,
                        cs,
                        scale_a.add(row),
                        bp,
                        bias_present,
                    );
                    row += 8;
                }
                p += 2;
            }
            if p < panel_end {
                let n = p * 16;
                let w0 = packed_base.add(p * panel_bytes);
                let sw = scale_w_base.add(n);
                let cs = colsum_w_base.add(n);
                let bp = if bias_present {
                    bias_base.add(n)
                } else {
                    std::ptr::null()
                };
                let mut row = start_row;
                while row < end_row {
                    let valid_rows = (end_row - row).min(8);
                    micro_8x16_vnni(
                        q_x.add(row * in_dim),
                        in_dim,
                        w0,
                        in_dim,
                        out_base.add(row * out_stride + n),
                        out_stride,
                        valid_rows,
                        sw,
                        cs,
                        scale_a.add(row),
                        bp,
                        bias_present,
                    );
                    row += 8;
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
            pack_key_panel_vnni(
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
            quantize_queries_vnni(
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
            qk_panels_vnni(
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
            pack_value_block_vnni(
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
            exp_rows_quant_p_vnni(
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
            let panels = padded_head_dim / 16;
            let key_groups = key_count.div_ceil(4);
            let mut q_start = 0usize;
            while q_start < queries {
                let rows = (queries - q_start).min(6);
                let p_ptr = p_buf.as_ptr().add(q_start * 32);
                let ps_ptr = p_scales.as_ptr().add(q_start);
                let alpha_ptr = row_alphas.as_ptr().add(q_start);
                let out_base = out.as_mut_ptr().add(q_start * out_stride + out_head_offset);
                let mut panel = 0usize;
                while panel + 2 <= panels && (panel + 2) * 16 <= head_dim {
                    micro_6x32_vnni_pv(
                        p_ptr,
                        ps_ptr,
                        alpha_ptr,
                        v_block_ptr.add(panel * 512),
                        v_scale_ptr.add(panel * 16),
                        key_groups,
                        out_base.add(panel * 16),
                        out_stride,
                        rows,
                    );
                    panel += 2;
                }
                while panel < panels {
                    let cols = (head_dim - panel * 16).min(16);
                    micro_6x16_vnni_pv(
                        p_ptr,
                        ps_ptr,
                        alpha_ptr,
                        v_block_ptr.add(panel * 512),
                        v_scale_ptr.add(panel * 16),
                        key_groups,
                        out_base.add(panel * 16),
                        out_stride,
                        rows,
                        cols,
                    );
                    panel += 1;
                }
                q_start += 6;
            }
        }
    }
}
