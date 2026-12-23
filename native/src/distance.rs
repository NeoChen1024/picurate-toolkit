//! x86-64 `F16C` + AVX2 / AVX512F + Rayon kernels for `EmbeddingIndex` (row L2 norms and cosine
//! similarity over `float16` embeddings) and CPU `DistanceIndex` (exact FP32 direct-difference
//! pairwise Euclidean distance blocks and thresholded close-pair search over `float16` or `float32`).

use crate::error::{Error, Result};
use crate::simd::use_avx512_fp32;
use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Software IEEE-754 binary16 -> binary32 fallback for scalar tails (`dim % 8 != 0`).
#[inline(always)]
fn f16_to_f32_scalar(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;
    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn row_norm_f16_avx2(row: &[u16]) -> f32 {
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let len = row.len();
        let mut i = 0usize;
        let ptr = row.as_ptr();
        while i + 16 <= len {
            let h0 = _mm_loadu_si128(ptr.add(i) as *const __m128i);
            let h1 = _mm_loadu_si128(ptr.add(i + 8) as *const __m128i);
            let v0 = _mm256_cvtph_ps(h0);
            let v1 = _mm256_cvtph_ps(h1);
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
            acc1 = _mm256_fmadd_ps(v1, v1, acc1);
            i += 16;
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        if i + 8 <= len {
            let h0 = _mm_loadu_si128(ptr.add(i) as *const __m128i);
            let v0 = _mm256_cvtph_ps(h0);
            acc0 = _mm256_fmadd_ps(v0, v0, acc0);
            i += 8;
        }
        let hi = _mm256_extractf128_ps(acc0, 1);
        let lo = _mm256_castps256_ps128(acc0);
        let sum4 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum4);
        let sums = _mm_add_ps(sum4, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
        while i < len {
            let v = f16_to_f32_scalar(*ptr.add(i));
            total += v * v;
            i += 1;
        }
        total.sqrt()
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avx512f")]
unsafe fn row_norm_f16_avx512(row: &[u16]) -> f32 {
    unsafe {
        let mut acc0 = _mm512_setzero_ps();
        let mut acc1 = _mm512_setzero_ps();
        let len = row.len();
        let mut i = 0usize;
        let ptr = row.as_ptr();
        while i + 32 <= len {
            let h0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let h1 = _mm256_loadu_si256(ptr.add(i + 16) as *const __m256i);
            let v0 = _mm512_cvtph_ps(h0);
            let v1 = _mm512_cvtph_ps(h1);
            acc0 = _mm512_fmadd_ps(v0, v0, acc0);
            acc1 = _mm512_fmadd_ps(v1, v1, acc1);
            i += 32;
        }
        acc0 = _mm512_add_ps(acc0, acc1);
        if i + 16 <= len {
            let h0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let v0 = _mm512_cvtph_ps(h0);
            acc0 = _mm512_fmadd_ps(v0, v0, acc0);
            i += 16;
        }
        let mut total = _mm512_reduce_add_ps(acc0);
        while i < len {
            let v = f16_to_f32_scalar(*ptr.add(i));
            total += v * v;
            i += 1;
        }
        total.sqrt()
    }
}

/// Compute `float32` L2 norms for each row of an `(n, dim)` IEEE-754 `float16` (`u16` bits) matrix.
pub fn f16_row_norms(matrix_f16: &[u16], n: usize, dim: usize) -> Result<Vec<f32>> {
    if matrix_f16.len()
        != n.checked_mul(dim)
            .ok_or_else(|| Error::new("shape overflow"))?
    {
        return Err(Error::new("f16_row_norms shape mismatch"));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    if dim == 0 {
        return Ok(vec![0.0f32; n]);
    }
    let mut out = vec![0.0f32; n];
    #[cfg(target_arch = "x86_64")]
    let avx512 = use_avx512_fp32() && is_x86_feature_detected!("f16c");
    #[cfg(target_arch = "x86_64")]
    let f16c = is_x86_feature_detected!("f16c") && is_x86_feature_detected!("avx2");

    let compute_one = |row: &[u16]| -> f32 {
        #[cfg(target_arch = "x86_64")]
        {
            if avx512 {
                return unsafe { row_norm_f16_avx512(row) };
            }
            if f16c {
                return unsafe { row_norm_f16_avx2(row) };
            }
        }
        let mut acc = 0.0f32;
        for &bits in row {
            let v = f16_to_f32_scalar(bits);
            acc += v * v;
        }
        acc.sqrt()
    };

    if n * dim >= 32_768 {
        out.par_iter_mut()
            .zip(matrix_f16.par_chunks_exact(dim))
            .for_each(|(dst, row)| {
                *dst = compute_one(row);
            });
    } else {
        for (dst, row) in out.iter_mut().zip(matrix_f16.chunks_exact(dim)) {
            *dst = compute_one(row);
        }
    }
    Ok(out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16_queries_avx2(
    row: &[u16],
    inv_row_norm: f32,
    queries: &[f32],
    dim: usize,
    k: usize,
    out_row: &mut [f32],
) {
    unsafe {
        let ptr = row.as_ptr();
        let mut q = 0usize;
        while q + 4 <= k {
            let q0 = queries.as_ptr().add(q * dim);
            let q1 = queries.as_ptr().add((q + 1) * dim);
            let q2 = queries.as_ptr().add((q + 2) * dim);
            let q3 = queries.as_ptr().add((q + 3) * dim);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 8 <= dim {
                let h = _mm_loadu_si128(ptr.add(i) as *const __m128i);
                let rv = _mm256_cvtph_ps(h);
                a0 = _mm256_fmadd_ps(rv, _mm256_loadu_ps(q0.add(i)), a0);
                a1 = _mm256_fmadd_ps(rv, _mm256_loadu_ps(q1.add(i)), a1);
                a2 = _mm256_fmadd_ps(rv, _mm256_loadu_ps(q2.add(i)), a2);
                a3 = _mm256_fmadd_ps(rv, _mm256_loadu_ps(q3.add(i)), a3);
                i += 8;
            }
            let hsum = |v: __m256| -> f32 {
                let hi = _mm256_extractf128_ps(v, 1);
                let lo = _mm256_castps256_ps128(v);
                let s4 = _mm_add_ps(lo, hi);
                let sh = _mm_movehdup_ps(s4);
                let s2 = _mm_add_ps(s4, sh);
                let sh2 = _mm_movehl_ps(sh, s2);
                _mm_cvtss_f32(_mm_add_ss(s2, sh2))
            };
            let mut s0 = hsum(a0);
            let mut s1 = hsum(a1);
            let mut s2 = hsum(a2);
            let mut s3 = hsum(a3);
            while i < dim {
                let rv = f16_to_f32_scalar(*ptr.add(i));
                s0 += rv * *q0.add(i);
                s1 += rv * *q1.add(i);
                s2 += rv * *q2.add(i);
                s3 += rv * *q3.add(i);
                i += 1;
            }
            out_row[q] = s0 * inv_row_norm;
            out_row[q + 1] = s1 * inv_row_norm;
            out_row[q + 2] = s2 * inv_row_norm;
            out_row[q + 3] = s3 * inv_row_norm;
            q += 4;
        }
        while q < k {
            let q0 = queries.as_ptr().add(q * dim);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= dim {
                let h0 = _mm_loadu_si128(ptr.add(i) as *const __m128i);
                let h1 = _mm_loadu_si128(ptr.add(i + 8) as *const __m128i);
                let rv0 = _mm256_cvtph_ps(h0);
                let rv1 = _mm256_cvtph_ps(h1);
                a0 = _mm256_fmadd_ps(rv0, _mm256_loadu_ps(q0.add(i)), a0);
                a1 = _mm256_fmadd_ps(rv1, _mm256_loadu_ps(q0.add(i + 8)), a1);
                i += 16;
            }
            a0 = _mm256_add_ps(a0, a1);
            if i + 8 <= dim {
                let h0 = _mm_loadu_si128(ptr.add(i) as *const __m128i);
                let rv0 = _mm256_cvtph_ps(h0);
                a0 = _mm256_fmadd_ps(rv0, _mm256_loadu_ps(q0.add(i)), a0);
                i += 8;
            }
            let hi = _mm256_extractf128_ps(a0, 1);
            let lo = _mm256_castps256_ps128(a0);
            let s4 = _mm_add_ps(lo, hi);
            let sh = _mm_movehdup_ps(s4);
            let s2 = _mm_add_ps(s4, sh);
            let sh2 = _mm_movehl_ps(sh, s2);
            let mut s0 = _mm_cvtss_f32(_mm_add_ss(s2, sh2));
            while i < dim {
                let rv = f16_to_f32_scalar(*ptr.add(i));
                s0 += rv * *q0.add(i);
                i += 1;
            }
            out_row[q] = s0 * inv_row_norm;
            q += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avx512f")]
unsafe fn dot_f16_queries_avx512(
    row: &[u16],
    inv_row_norm: f32,
    queries: &[f32],
    dim: usize,
    k: usize,
    out_row: &mut [f32],
) {
    unsafe {
        let ptr = row.as_ptr();
        let mut q = 0usize;
        while q + 4 <= k {
            let q0 = queries.as_ptr().add(q * dim);
            let q1 = queries.as_ptr().add((q + 1) * dim);
            let q2 = queries.as_ptr().add((q + 2) * dim);
            let q3 = queries.as_ptr().add((q + 3) * dim);
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= dim {
                let h = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
                let rv = _mm512_cvtph_ps(h);
                a0 = _mm512_fmadd_ps(rv, _mm512_loadu_ps(q0.add(i)), a0);
                a1 = _mm512_fmadd_ps(rv, _mm512_loadu_ps(q1.add(i)), a1);
                a2 = _mm512_fmadd_ps(rv, _mm512_loadu_ps(q2.add(i)), a2);
                a3 = _mm512_fmadd_ps(rv, _mm512_loadu_ps(q3.add(i)), a3);
                i += 16;
            }
            let mut s0 = _mm512_reduce_add_ps(a0);
            let mut s1 = _mm512_reduce_add_ps(a1);
            let mut s2 = _mm512_reduce_add_ps(a2);
            let mut s3 = _mm512_reduce_add_ps(a3);
            while i < dim {
                let rv = f16_to_f32_scalar(*ptr.add(i));
                s0 += rv * *q0.add(i);
                s1 += rv * *q1.add(i);
                s2 += rv * *q2.add(i);
                s3 += rv * *q3.add(i);
                i += 1;
            }
            out_row[q] = s0 * inv_row_norm;
            out_row[q + 1] = s1 * inv_row_norm;
            out_row[q + 2] = s2 * inv_row_norm;
            out_row[q + 3] = s3 * inv_row_norm;
            q += 4;
        }
        while q < k {
            let q0 = queries.as_ptr().add(q * dim);
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 32 <= dim {
                let h0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
                let h1 = _mm256_loadu_si256(ptr.add(i + 16) as *const __m256i);
                let rv0 = _mm512_cvtph_ps(h0);
                let rv1 = _mm512_cvtph_ps(h1);
                a0 = _mm512_fmadd_ps(rv0, _mm512_loadu_ps(q0.add(i)), a0);
                a1 = _mm512_fmadd_ps(rv1, _mm512_loadu_ps(q0.add(i + 16)), a1);
                i += 32;
            }
            a0 = _mm512_add_ps(a0, a1);
            if i + 16 <= dim {
                let h0 = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
                let rv0 = _mm512_cvtph_ps(h0);
                a0 = _mm512_fmadd_ps(rv0, _mm512_loadu_ps(q0.add(i)), a0);
                i += 16;
            }
            let mut s0 = _mm512_reduce_add_ps(a0);
            while i < dim {
                let rv = f16_to_f32_scalar(*ptr.add(i));
                s0 += rv * *q0.add(i);
                i += 1;
            }
            out_row[q] = s0 * inv_row_norm;
            q += 1;
        }
    }
}

/// Compute `(n, k)` cosine similarity scores between an `(n, dim)` `float16` embedding matrix
/// (with precomputed `(n,)` `float32` row `norms`, where `NaN` marks missing embeddings) and
/// `(k, dim)` `float32` query vectors.
pub fn f16_cosine_scores(
    matrix_f16: &[u16],
    norms: &[f32],
    queries: &[f32],
    n: usize,
    dim: usize,
    k: usize,
) -> Result<Vec<f32>> {
    if matrix_f16.len()
        != n.checked_mul(dim)
            .ok_or_else(|| Error::new("shape overflow"))?
        || norms.len() != n
        || queries.len()
            != k.checked_mul(dim)
                .ok_or_else(|| Error::new("query shape overflow"))?
    {
        return Err(Error::new("f16_cosine_scores shape mismatch"));
    }
    if n == 0 || k == 0 {
        return Ok(Vec::new());
    }
    if dim == 0 {
        return Ok(vec![f32::NAN; n * k]);
    }

    // L2-normalize each query vector once (`0.0 / 0.0 -> NaN` matching `scores.py`).
    let mut norm_queries = vec![0.0f32; k * dim];
    for (src_q, dst_q) in queries
        .chunks_exact(dim)
        .zip(norm_queries.chunks_exact_mut(dim))
    {
        let mut sq = 0.0f32;
        for &v in src_q {
            sq += v * v;
        }
        let qn = sq.sqrt();
        for (d, &s) in dst_q.iter_mut().zip(src_q.iter()) {
            *d = s / qn;
        }
    }

    let mut out = vec![0.0f32; n * k];
    #[cfg(target_arch = "x86_64")]
    let avx512 = use_avx512_fp32() && is_x86_feature_detected!("f16c");
    #[cfg(target_arch = "x86_64")]
    let f16c = is_x86_feature_detected!("f16c") && is_x86_feature_detected!("avx2");

    let process_row = |row_idx: usize, out_row: &mut [f32]| {
        let row_norm = norms[row_idx];
        if row_norm.is_nan() || row_norm == 0.0 {
            out_row.fill(f32::NAN);
            return;
        }
        let inv_norm = 1.0f32 / row_norm;
        let row = &matrix_f16[row_idx * dim..(row_idx + 1) * dim];
        #[cfg(target_arch = "x86_64")]
        {
            if avx512 {
                unsafe {
                    dot_f16_queries_avx512(row, inv_norm, &norm_queries, dim, k, out_row);
                }
                return;
            }
            if f16c {
                unsafe {
                    dot_f16_queries_avx2(row, inv_norm, &norm_queries, dim, k, out_row);
                }
                return;
            }
        }
        for (q_idx, q_vec) in norm_queries.chunks_exact(dim).enumerate() {
            let mut acc = 0.0f32;
            for (&bits, &qv) in row.iter().zip(q_vec.iter()) {
                acc += f16_to_f32_scalar(bits) * qv;
            }
            out_row[q_idx] = acc * inv_norm;
        }
    };

    if n * dim * k >= 65_536 {
        out.par_chunks_exact_mut(k)
            .enumerate()
            .for_each(|(row_idx, out_row)| process_row(row_idx, out_row));
    } else {
        for (row_idx, out_row) in out.chunks_exact_mut(k).enumerate() {
            process_row(row_idx, out_row);
        }
    }
    Ok(out)
}

// ============================================================================
// Exact FP32 Direct-Difference Pairwise Euclidean Distance (`sum((a - b)^2)`)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn l2_row_vs_block_f32_avx2(
    q_row: &[f32],
    base: &[f32],
    dim: usize,
    n_base: usize,
    out: &mut [f32],
) {
    unsafe {
        let qp = q_row.as_ptr();
        let mut j = 0usize;
        while j + 4 <= n_base {
            let b0 = base.as_ptr().add(j * dim);
            let b1 = base.as_ptr().add((j + 1) * dim);
            let b2 = base.as_ptr().add((j + 2) * dim);
            let b3 = base.as_ptr().add((j + 3) * dim);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 8 <= dim {
                let qv = _mm256_loadu_ps(qp.add(i));
                let d0 = _mm256_sub_ps(qv, _mm256_loadu_ps(b0.add(i)));
                let d1 = _mm256_sub_ps(qv, _mm256_loadu_ps(b1.add(i)));
                let d2 = _mm256_sub_ps(qv, _mm256_loadu_ps(b2.add(i)));
                let d3 = _mm256_sub_ps(qv, _mm256_loadu_ps(b3.add(i)));
                a0 = _mm256_fmadd_ps(d0, d0, a0);
                a1 = _mm256_fmadd_ps(d1, d1, a1);
                a2 = _mm256_fmadd_ps(d2, d2, a2);
                a3 = _mm256_fmadd_ps(d3, d3, a3);
                i += 8;
            }
            let hsum = |v: __m256| -> f32 {
                let hi = _mm256_extractf128_ps(v, 1);
                let lo = _mm256_castps256_ps128(v);
                let s4 = _mm_add_ps(lo, hi);
                let sh = _mm_movehdup_ps(s4);
                let s2 = _mm_add_ps(s4, sh);
                let sh2 = _mm_movehl_ps(sh, s2);
                _mm_cvtss_f32(_mm_add_ss(s2, sh2))
            };
            let mut s0 = hsum(a0);
            let mut s1 = hsum(a1);
            let mut s2 = hsum(a2);
            let mut s3 = hsum(a3);
            while i < dim {
                let qv = *qp.add(i);
                let d0 = qv - *b0.add(i);
                let d1 = qv - *b1.add(i);
                let d2 = qv - *b2.add(i);
                let d3 = qv - *b3.add(i);
                s0 += d0 * d0;
                s1 += d1 * d1;
                s2 += d2 * d2;
                s3 += d3 * d3;
                i += 1;
            }
            out[j] = s0.sqrt();
            out[j + 1] = s1.sqrt();
            out[j + 2] = s2.sqrt();
            out[j + 3] = s3.sqrt();
            j += 4;
        }
        while j < n_base {
            let b0 = base.as_ptr().add(j * dim);
            let mut a0 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 8 <= dim {
                let d0 = _mm256_sub_ps(_mm256_loadu_ps(qp.add(i)), _mm256_loadu_ps(b0.add(i)));
                a0 = _mm256_fmadd_ps(d0, d0, a0);
                i += 8;
            }
            let hi = _mm256_extractf128_ps(a0, 1);
            let lo = _mm256_castps256_ps128(a0);
            let s4 = _mm_add_ps(lo, hi);
            let sh = _mm_movehdup_ps(s4);
            let s2 = _mm_add_ps(s4, sh);
            let sh2 = _mm_movehl_ps(sh, s2);
            let mut s0 = _mm_cvtss_f32(_mm_add_ss(s2, sh2));
            while i < dim {
                let d0 = *qp.add(i) - *b0.add(i);
                s0 += d0 * d0;
                i += 1;
            }
            out[j] = s0.sqrt();
            j += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
unsafe fn l2_row_vs_block_f32_avx512(
    q_row: &[f32],
    base: &[f32],
    dim: usize,
    n_base: usize,
    out: &mut [f32],
) {
    unsafe {
        let qp = q_row.as_ptr();
        let mut j = 0usize;
        while j + 4 <= n_base {
            let b0 = base.as_ptr().add(j * dim);
            let b1 = base.as_ptr().add((j + 1) * dim);
            let b2 = base.as_ptr().add((j + 2) * dim);
            let b3 = base.as_ptr().add((j + 3) * dim);
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= dim {
                let qv = _mm512_loadu_ps(qp.add(i));
                let d0 = _mm512_sub_ps(qv, _mm512_loadu_ps(b0.add(i)));
                let d1 = _mm512_sub_ps(qv, _mm512_loadu_ps(b1.add(i)));
                let d2 = _mm512_sub_ps(qv, _mm512_loadu_ps(b2.add(i)));
                let d3 = _mm512_sub_ps(qv, _mm512_loadu_ps(b3.add(i)));
                a0 = _mm512_fmadd_ps(d0, d0, a0);
                a1 = _mm512_fmadd_ps(d1, d1, a1);
                a2 = _mm512_fmadd_ps(d2, d2, a2);
                a3 = _mm512_fmadd_ps(d3, d3, a3);
                i += 16;
            }
            let mut s0 = _mm512_reduce_add_ps(a0);
            let mut s1 = _mm512_reduce_add_ps(a1);
            let mut s2 = _mm512_reduce_add_ps(a2);
            let mut s3 = _mm512_reduce_add_ps(a3);
            while i < dim {
                let qv = *qp.add(i);
                let d0 = qv - *b0.add(i);
                let d1 = qv - *b1.add(i);
                let d2 = qv - *b2.add(i);
                let d3 = qv - *b3.add(i);
                s0 += d0 * d0;
                s1 += d1 * d1;
                s2 += d2 * d2;
                s3 += d3 * d3;
                i += 1;
            }
            out[j] = s0.sqrt();
            out[j + 1] = s1.sqrt();
            out[j + 2] = s2.sqrt();
            out[j + 3] = s3.sqrt();
            j += 4;
        }
        while j < n_base {
            let b0 = base.as_ptr().add(j * dim);
            let mut a0 = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= dim {
                let d0 = _mm512_sub_ps(_mm512_loadu_ps(qp.add(i)), _mm512_loadu_ps(b0.add(i)));
                a0 = _mm512_fmadd_ps(d0, d0, a0);
                i += 16;
            }
            let mut s0 = _mm512_reduce_add_ps(a0);
            while i < dim {
                let d0 = *qp.add(i) - *b0.add(i);
                s0 += d0 * d0;
                i += 1;
            }
            out[j] = s0.sqrt();
            j += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn convert_f16_row_avx2(src: &[u16], dst: &mut [f32]) {
    unsafe {
        let len = src.len();
        let mut i = 0usize;
        while i + 8 <= len {
            let h = _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i);
            let v = _mm256_cvtph_ps(h);
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), v);
            i += 8;
        }
        while i < len {
            dst[i] = f16_to_f32_scalar(src[i]);
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn l2_row_f32_vs_block_f16_avx2(
    q_row: &[f32],
    base_f16: &[u16],
    dim: usize,
    n_base: usize,
    out: &mut [f32],
) {
    unsafe {
        let qp = q_row.as_ptr();
        let mut j = 0usize;
        while j + 4 <= n_base {
            let b0 = base_f16.as_ptr().add(j * dim);
            let b1 = base_f16.as_ptr().add((j + 1) * dim);
            let b2 = base_f16.as_ptr().add((j + 2) * dim);
            let b3 = base_f16.as_ptr().add((j + 3) * dim);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 8 <= dim {
                let qv = _mm256_loadu_ps(qp.add(i));
                let v0 = _mm256_cvtph_ps(_mm_loadu_si128(b0.add(i) as *const __m128i));
                let v1 = _mm256_cvtph_ps(_mm_loadu_si128(b1.add(i) as *const __m128i));
                let v2 = _mm256_cvtph_ps(_mm_loadu_si128(b2.add(i) as *const __m128i));
                let v3 = _mm256_cvtph_ps(_mm_loadu_si128(b3.add(i) as *const __m128i));
                let d0 = _mm256_sub_ps(qv, v0);
                let d1 = _mm256_sub_ps(qv, v1);
                let d2 = _mm256_sub_ps(qv, v2);
                let d3 = _mm256_sub_ps(qv, v3);
                a0 = _mm256_fmadd_ps(d0, d0, a0);
                a1 = _mm256_fmadd_ps(d1, d1, a1);
                a2 = _mm256_fmadd_ps(d2, d2, a2);
                a3 = _mm256_fmadd_ps(d3, d3, a3);
                i += 8;
            }
            let hsum = |v: __m256| -> f32 {
                let hi = _mm256_extractf128_ps(v, 1);
                let lo = _mm256_castps256_ps128(v);
                let s4 = _mm_add_ps(lo, hi);
                let sh = _mm_movehdup_ps(s4);
                let s2 = _mm_add_ps(s4, sh);
                let sh2 = _mm_movehl_ps(sh, s2);
                _mm_cvtss_f32(_mm_add_ss(s2, sh2))
            };
            let mut s0 = hsum(a0);
            let mut s1 = hsum(a1);
            let mut s2 = hsum(a2);
            let mut s3 = hsum(a3);
            while i < dim {
                let qv = *qp.add(i);
                let d0 = qv - f16_to_f32_scalar(*b0.add(i));
                let d1 = qv - f16_to_f32_scalar(*b1.add(i));
                let d2 = qv - f16_to_f32_scalar(*b2.add(i));
                let d3 = qv - f16_to_f32_scalar(*b3.add(i));
                s0 += d0 * d0;
                s1 += d1 * d1;
                s2 += d2 * d2;
                s3 += d3 * d3;
                i += 1;
            }
            out[j] = s0.sqrt();
            out[j + 1] = s1.sqrt();
            out[j + 2] = s2.sqrt();
            out[j + 3] = s3.sqrt();
            j += 4;
        }
        while j < n_base {
            let b0 = base_f16.as_ptr().add(j * dim);
            let mut a0 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 8 <= dim {
                let v0 = _mm256_cvtph_ps(_mm_loadu_si128(b0.add(i) as *const __m128i));
                let d0 = _mm256_sub_ps(_mm256_loadu_ps(qp.add(i)), v0);
                a0 = _mm256_fmadd_ps(d0, d0, a0);
                i += 8;
            }
            let hi = _mm256_extractf128_ps(a0, 1);
            let lo = _mm256_castps256_ps128(a0);
            let s4 = _mm_add_ps(lo, hi);
            let sh = _mm_movehdup_ps(s4);
            let s2 = _mm_add_ps(s4, sh);
            let sh2 = _mm_movehl_ps(sh, s2);
            let mut s0 = _mm_cvtss_f32(_mm_add_ss(s2, sh2));
            while i < dim {
                let d0 = *qp.add(i) - f16_to_f32_scalar(*b0.add(i));
                s0 += d0 * d0;
                i += 1;
            }
            out[j] = s0.sqrt();
            j += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,avx512f")]
unsafe fn l2_row_f32_vs_block_f16_avx512(
    q_row: &[f32],
    base_f16: &[u16],
    dim: usize,
    n_base: usize,
    out: &mut [f32],
) {
    unsafe {
        let qp = q_row.as_ptr();
        let mut j = 0usize;
        while j + 4 <= n_base {
            let b0 = base_f16.as_ptr().add(j * dim);
            let b1 = base_f16.as_ptr().add((j + 1) * dim);
            let b2 = base_f16.as_ptr().add((j + 2) * dim);
            let b3 = base_f16.as_ptr().add((j + 3) * dim);
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= dim {
                let qv = _mm512_loadu_ps(qp.add(i));
                let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(b0.add(i) as *const __m256i));
                let v1 = _mm512_cvtph_ps(_mm256_loadu_si256(b1.add(i) as *const __m256i));
                let v2 = _mm512_cvtph_ps(_mm256_loadu_si256(b2.add(i) as *const __m256i));
                let v3 = _mm512_cvtph_ps(_mm256_loadu_si256(b3.add(i) as *const __m256i));
                let d0 = _mm512_sub_ps(qv, v0);
                let d1 = _mm512_sub_ps(qv, v1);
                let d2 = _mm512_sub_ps(qv, v2);
                let d3 = _mm512_sub_ps(qv, v3);
                a0 = _mm512_fmadd_ps(d0, d0, a0);
                a1 = _mm512_fmadd_ps(d1, d1, a1);
                a2 = _mm512_fmadd_ps(d2, d2, a2);
                a3 = _mm512_fmadd_ps(d3, d3, a3);
                i += 16;
            }
            let mut s0 = _mm512_reduce_add_ps(a0);
            let mut s1 = _mm512_reduce_add_ps(a1);
            let mut s2 = _mm512_reduce_add_ps(a2);
            let mut s3 = _mm512_reduce_add_ps(a3);
            while i < dim {
                let qv = *qp.add(i);
                let d0 = qv - f16_to_f32_scalar(*b0.add(i));
                let d1 = qv - f16_to_f32_scalar(*b1.add(i));
                let d2 = qv - f16_to_f32_scalar(*b2.add(i));
                let d3 = qv - f16_to_f32_scalar(*b3.add(i));
                s0 += d0 * d0;
                s1 += d1 * d1;
                s2 += d2 * d2;
                s3 += d3 * d3;
                i += 1;
            }
            out[j] = s0.sqrt();
            out[j + 1] = s1.sqrt();
            out[j + 2] = s2.sqrt();
            out[j + 3] = s3.sqrt();
            j += 4;
        }
        while j < n_base {
            let b0 = base_f16.as_ptr().add(j * dim);
            let mut a0 = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= dim {
                let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(b0.add(i) as *const __m256i));
                let d0 = _mm512_sub_ps(_mm512_loadu_ps(qp.add(i)), v0);
                a0 = _mm512_fmadd_ps(d0, d0, a0);
                i += 16;
            }
            let mut s0 = _mm512_reduce_add_ps(a0);
            while i < dim {
                let d0 = *qp.add(i) - f16_to_f32_scalar(*b0.add(i));
                s0 += d0 * d0;
                i += 1;
            }
            out[j] = s0.sqrt();
            j += 1;
        }
    }
}

/// Compute `(n_q, n_b)` exact FP32 direct-difference Euclidean distances between `(n_q, dim)` and
/// `(n_b, dim)` `float32` matrices.
pub fn l2_distance_block_f32(
    queries: &[f32],
    base: &[f32],
    n_q: usize,
    n_b: usize,
    dim: usize,
) -> Result<Vec<f32>> {
    if queries.len()
        != n_q
            .checked_mul(dim)
            .ok_or_else(|| Error::new("shape overflow"))?
        || base.len()
            != n_b
                .checked_mul(dim)
                .ok_or_else(|| Error::new("shape overflow"))?
    {
        return Err(Error::new("l2_distance_block_f32 shape mismatch"));
    }
    if n_q == 0 || n_b == 0 {
        return Ok(Vec::new());
    }
    if dim == 0 {
        return Ok(vec![0.0f32; n_q * n_b]);
    }
    let mut out = vec![0.0f32; n_q * n_b];
    #[cfg(target_arch = "x86_64")]
    let avx512 = use_avx512_fp32();
    #[cfg(target_arch = "x86_64")]
    let avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");

    let run_row = |q_row: &[f32], out_row: &mut [f32]| {
        #[cfg(target_arch = "x86_64")]
        {
            if avx512 {
                unsafe { l2_row_vs_block_f32_avx512(q_row, base, dim, n_b, out_row) };
                return;
            }
            if avx2 {
                unsafe { l2_row_vs_block_f32_avx2(q_row, base, dim, n_b, out_row) };
                return;
            }
        }
        for (j, b_row) in base.chunks_exact(dim).enumerate() {
            let mut acc = 0.0f32;
            for (&a, &b) in q_row.iter().zip(b_row.iter()) {
                let d = a - b;
                acc += d * d;
            }
            out_row[j] = acc.sqrt();
        }
    };

    if n_q * n_b * dim >= 65_536 {
        out.par_chunks_exact_mut(n_b)
            .zip(queries.par_chunks_exact(dim))
            .for_each(|(out_row, q_row)| run_row(q_row, out_row));
    } else {
        for (out_row, q_row) in out.chunks_exact_mut(n_b).zip(queries.chunks_exact(dim)) {
            run_row(q_row, out_row);
        }
    }
    Ok(out)
}

/// Compute `(n_q, n_b)` exact FP32 direct-difference Euclidean distances between `(n_q, dim)` and
/// `(n_b, dim)` `float16` (`u16` bits) matrices, keeping the database in `float16` in memory and
/// converting via `F16C` inside registers.
pub fn l2_distance_block_f16(
    queries_f16: &[u16],
    base_f16: &[u16],
    n_q: usize,
    n_b: usize,
    dim: usize,
) -> Result<Vec<f32>> {
    if queries_f16.len()
        != n_q
            .checked_mul(dim)
            .ok_or_else(|| Error::new("shape overflow"))?
        || base_f16.len()
            != n_b
                .checked_mul(dim)
                .ok_or_else(|| Error::new("shape overflow"))?
    {
        return Err(Error::new("l2_distance_block_f16 shape mismatch"));
    }
    if n_q == 0 || n_b == 0 {
        return Ok(Vec::new());
    }
    if dim == 0 {
        return Ok(vec![0.0f32; n_q * n_b]);
    }
    let mut out = vec![0.0f32; n_q * n_b];
    #[cfg(target_arch = "x86_64")]
    let avx512 = use_avx512_fp32() && is_x86_feature_detected!("f16c");
    #[cfg(target_arch = "x86_64")]
    let f16c = is_x86_feature_detected!("f16c") && is_x86_feature_detected!("avx2");

    let run_row = |q_f16: &[u16], out_row: &mut [f32]| {
        let mut q_f32 = vec![0.0f32; dim];
        #[cfg(target_arch = "x86_64")]
        if f16c {
            unsafe { convert_f16_row_avx2(q_f16, &mut q_f32) };
            if avx512 {
                unsafe { l2_row_f32_vs_block_f16_avx512(&q_f32, base_f16, dim, n_b, out_row) };
            } else {
                unsafe { l2_row_f32_vs_block_f16_avx2(&q_f32, base_f16, dim, n_b, out_row) };
            }
            return;
        }
        for (d, &bits) in q_f32.iter_mut().zip(q_f16.iter()) {
            *d = f16_to_f32_scalar(bits);
        }
        for (j, b_row) in base_f16.chunks_exact(dim).enumerate() {
            let mut acc = 0.0f32;
            for (&qv, &bb) in q_f32.iter().zip(b_row.iter()) {
                let d = qv - f16_to_f32_scalar(bb);
                acc += d * d;
            }
            out_row[j] = acc.sqrt();
        }
    };

    if n_q * n_b * dim >= 65_536 {
        out.par_chunks_exact_mut(n_b)
            .zip(queries_f16.par_chunks_exact(dim))
            .for_each(|(out_row, q_row)| run_row(q_row, out_row));
    } else {
        for (out_row, q_row) in out.chunks_exact_mut(n_b).zip(queries_f16.chunks_exact(dim)) {
            run_row(q_row, out_row);
        }
    }
    Ok(out)
}

pub type ClosePairs = (Vec<i64>, Vec<i64>, Vec<f32>);

/// Filter upper-triangular `(upper_only = true)` or full `(upper_only = false)` pairs with
/// `d <= threshold` from a `(n_q, n_b)` distance block without transferring the dense block to Python.
pub fn filter_close_pairs(
    distances: &[f32],
    n_q: usize,
    n_b: usize,
    query_offset: usize,
    base_offset: usize,
    threshold: f32,
    upper_only: bool,
) -> ClosePairs {
    let mut ii = Vec::new();
    let mut jj = Vec::new();
    let mut dd = Vec::new();
    for r in 0..n_q {
        let row = &distances[r * n_b..(r + 1) * n_b];
        let c_start = if upper_only { r + 1 } else { 0 };
        for (c, &d) in row.iter().enumerate().skip(c_start) {
            if d <= threshold {
                ii.push((query_offset + r) as i64);
                jj.push((base_offset + c) as i64);
                dd.push(d);
            }
        }
    }
    (ii, jj, dd)
}
