//! Unified FP32 SIMD trait (`Avx2F32` 8-lane & `Avx512F32` 16-lane) and FP32 matrix/attention microkernels.
//!
//! Elementwise operations (`fast_exp`, `gelu`, norms, RoPE, softmax, dot, axpy) are written once
//! against [`FloatIsa`]; matrix microkernels (`6x16` on AVX2, `6x32`+`6x16` on AVX512F; `4x16` vs
//! `8x32` QK; `4x16` vs `8x32` PV) specialize only the inner register tiles over the shared
//! `[out/16, in, 16]` panel layout.

#![cfg(target_arch = "x86_64")]

use std::arch::x86_64::*;

pub trait FloatIsa: Copy + Send + Sync + 'static {
    const LANES: usize;
    type V: Copy;
    type IV: Copy;
    type Mask: Copy;

    unsafe fn zero(self) -> Self::V;
    unsafe fn splat(self, value: f32) -> Self::V;
    unsafe fn loadu(self, ptr: *const f32) -> Self::V;
    unsafe fn storeu(self, ptr: *mut f32, v: Self::V);
    unsafe fn add(self, a: Self::V, b: Self::V) -> Self::V;
    unsafe fn sub(self, a: Self::V, b: Self::V) -> Self::V;
    unsafe fn mul(self, a: Self::V, b: Self::V) -> Self::V;
    unsafe fn div(self, a: Self::V, b: Self::V) -> Self::V;
    unsafe fn fmadd(self, a: Self::V, b: Self::V, c: Self::V) -> Self::V;
    unsafe fn max(self, a: Self::V, b: Self::V) -> Self::V;
    unsafe fn min(self, a: Self::V, b: Self::V) -> Self::V;
    unsafe fn abs(self, a: Self::V) -> Self::V;
    unsafe fn cmp_eq(self, a: Self::V, b: Self::V) -> Self::Mask;
    unsafe fn blend(self, mask: Self::Mask, if_false: Self::V, if_true: Self::V) -> Self::V;
    unsafe fn hsum(self, v: Self::V) -> f32;
    unsafe fn hmax(self, v: Self::V) -> f32;
    unsafe fn cvt_nearest_i32(self, v: Self::V) -> Self::IV;
    unsafe fn cvt_i32_f32(self, v: Self::IV) -> Self::V;
    unsafe fn pow2i(self, n: Self::IV) -> Self::V;

    /// Cephes-style binary32 `expf`, shared across AVX2 and AVX512F.
    #[inline(always)]
    unsafe fn fast_exp(self, x: Self::V) -> Self::V {
        unsafe {
            let x = self.min(x, self.splat(88.0));
            let x = self.max(x, self.splat(-87.0));
            let n = self.cvt_nearest_i32(self.mul(x, self.splat(std::f32::consts::LOG2_E)));
            let n_f = self.cvt_i32_f32(n);
            let r = self.sub(
                self.sub(x, self.mul(n_f, self.splat(0.693_359_375))),
                self.mul(n_f, self.splat(-2.121_944_4e-4)),
            );
            let mut p = self.splat(1.987_569_1e-4);
            p = self.fmadd(p, r, self.splat(1.398_199_9e-3));
            p = self.fmadd(p, r, self.splat(8.333_452e-3));
            p = self.fmadd(p, r, self.splat(0.041_665_795));
            p = self.fmadd(p, r, self.splat(0.166_666_65));
            p = self.fmadd(p, r, self.splat(0.5));
            p = self.fmadd(p, r, self.splat(1.0));
            p = self.fmadd(p, r, self.splat(1.0));
            self.mul(p, self.pow2i(n))
        }
    }

    /// PyTorch `gelu(..., approximate="tanh")`, shared across AVX2 and AVX512F.
    #[inline(always)]
    unsafe fn gelu(self, x: Self::V) -> Self::V {
        unsafe {
            let sqrt_2_pi = self.splat(0.797_884_560_802_865_4);
            let cubic = self.splat(0.044_715);
            let one = self.splat(1.0);
            let neg_two = self.splat(-2.0);
            let x2 = self.mul(x, x);
            let poly = self.fmadd(cubic, x2, one);
            let inner = self.mul(self.mul(sqrt_2_pi, x), poly);
            let denom = self.add(one, self.fast_exp(self.mul(neg_two, inner)));
            self.div(x, denom)
        }
    }

    /// PyTorch exact `nn.GELU()` (`0.5 * x * (1 + erf(x / sqrt(2)))`), shared across AVX2 and AVX512F.
    ///
    /// Uses Abramowitz & Stegun 7.1.26 (`max |err| < 1.5e-7`) in complementary form (`erfc(|z|)`)
    /// so negative tails suffer zero catastrophic cancellation.
    #[inline(always)]
    unsafe fn gelu_exact(self, x: Self::V) -> Self::V {
        unsafe {
            let zero = self.zero();
            let one = self.splat(1.0);
            let half = self.splat(0.5);
            let inv_sqrt2 = self.splat(std::f32::consts::FRAC_1_SQRT_2);
            let z = self.mul(self.abs(x), inv_sqrt2);
            let t = self.div(one, self.fmadd(self.splat(0.327_591_1), z, one));
            let mut poly = self.splat(1.061_405_4);
            poly = self.fmadd(poly, t, self.splat(-1.453_152));
            poly = self.fmadd(poly, t, self.splat(1.421_413_8));
            poly = self.fmadd(poly, t, self.splat(-0.284_496_72));
            poly = self.fmadd(poly, t, self.splat(0.254_829_6));
            poly = self.mul(poly, t);
            let neg_z2 = self.sub(zero, self.mul(z, z));
            let half_erfc = self.mul(half, self.mul(poly, self.fast_exp(neg_z2)));
            let is_non_neg = self.cmp_eq(x, self.max(x, zero));
            let scale = self.blend(is_non_neg, half_erfc, self.sub(one, half_erfc));
            self.mul(x, scale)
        }
    }

    /// Compute one `MC x (panels * 16)` block of packed FP32 GEMM (`MR = 6`).
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemm_packed_panels(
        self,
        ap_base: *const f32,
        in_dim: usize,
        pc: usize,
        k_len: usize,
        bp_base: *const f32,
        panel_start: usize,
        panel_end: usize,
        out_base: *mut f32,
        out_stride: usize,
        row_start: usize,
        row_end: usize,
        bias_base: Option<*const f32>,
        accumulate: bool,
    );

    /// Compute `scores[q, k] = Q[q] . K_packed[k]` from prepacked `[head_dim, packed_stride]` keys.
    #[allow(clippy::too_many_arguments)]
    unsafe fn qk_prepacked(
        self,
        q_ptr: *const f32,
        q_stride: usize,
        packed_ptr: *const f32,
        packed_stride: usize,
        head_dim: usize,
        queries: usize,
        keys: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    );

    /// Compute `out[q, d] = (accumulate ? out[q, d] : 0) + sum_k P[q, k] * V[k, d]`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn pv_block(
        self,
        probs_ptr: *const f32,
        prob_stride: usize,
        v_ptr: *const f32,
        v_stride: usize,
        head_dim: usize,
        queries: usize,
        keys: usize,
        out_ptr: *mut f32,
        out_stride: usize,
        accumulate: bool,
    );
}

#[derive(Clone, Copy)]
pub struct Avx2F32;

#[derive(Clone, Copy)]
pub struct Avx512F32;

/// Dispatch a generic `FloatIsa` closure once at kernel entry into a `#[target_feature]` function.
#[macro_export]
macro_rules! dispatch_float_isa {
    ($isa:ident => $body:block) => {{
        #[target_feature(enable = "avx2,fma")]
        unsafe fn run_avx2<F: FnOnce($crate::simd::float::Avx2F32) -> R, R>(f: F) -> R {
            f($crate::simd::float::Avx2F32)
        }
        #[target_feature(enable = "avx2,fma,avx512f")]
        unsafe fn run_avx512<F: FnOnce($crate::simd::float::Avx512F32) -> R, R>(f: F) -> R {
            f($crate::simd::float::Avx512F32)
        }
        if $crate::simd::use_avx512_fp32() {
            let closure = |$isa: $crate::simd::float::Avx512F32| $body;
            // SAFETY: `use_avx512_fp32()` verified `avx2`, `fma`, and `avx512f`.
            unsafe { run_avx512(closure) }
        } else {
            let closure = |$isa: $crate::simd::float::Avx2F32| $body;
            // SAFETY: `x86-64-v3` baseline / `init_isa` verified `avx2` and `fma`.
            unsafe { run_avx2(closure) }
        }
    }};
}

// ============================================================================
// AVX2 + FMA implementation (8-wide __m256)
// ============================================================================

/// The sum of 8 lanes in a fixed tree: lanes `i` and `i + 4`, then `i` and `i + 2`, then the last two.
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) unsafe fn hsum256(value: __m256) -> f32 {
    let low = _mm256_castps256_ps128(value);
    let high = _mm256_extractf128_ps(value, 1);
    let mut sum = _mm_add_ps(low, high);
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ps(sum, _mm_shuffle_ps(sum, sum, 1));
    _mm_cvtss_f32(sum)
}

/// The sum of 16 lanes: the high half is added to the low half, then [`hsum256`]. The order is
/// written out here because the 8-lane kernels must add in the same order (they keep the two
/// halves in two vectors); `_mm512_reduce_add_ps` does not promise an order.
#[target_feature(enable = "avx2,fma,avx512f")]
#[inline]
pub(crate) unsafe fn hsum512(value: __m512) -> f32 {
    unsafe {
        let low = _mm512_castps512_ps256(value);
        let high = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(value)));
        hsum256(_mm256_add_ps(low, high))
    }
}

/// `FloatIsa::fast_exp` of one value: the lane result of the vector kernel. A scalar remainder
/// that uses it agrees with a vector body on every tier, and no result depends on the C library.
#[inline]
pub fn fast_exp_scalar(x: f32) -> f32 {
    #[target_feature(enable = "avx2,fma")]
    unsafe fn lane(x: f32) -> f32 {
        unsafe { _mm_cvtss_f32(_mm256_castps256_ps128(Avx2F32.fast_exp(_mm256_set1_ps(x)))) }
    }
    // SAFETY: the crate builds for the `x86-64-v3` baseline, which has AVX2 and FMA.
    unsafe { lane(x) }
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hmax256(value: __m256) -> f32 {
    let low = _mm256_castps256_ps128(value);
    let high = _mm256_extractf128_ps(value, 1);
    let mut max = _mm_max_ps(low, high);
    max = _mm_max_ps(max, _mm_movehl_ps(max, max));
    max = _mm_max_ps(max, _mm_shuffle_ps(max, max, 1));
    _mm_cvtss_f32(max)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn micro_6x16_avx2(
    a: *const f32,
    b: *const f32,
    k_len: usize,
    out: *mut f32,
    out_stride: usize,
    valid_rows: usize,
    bias: *const f32,
    bias_present: bool,
    accumulate: bool,
) {
    unsafe {
        let mut c00 = _mm256_setzero_ps();
        let mut c01 = _mm256_setzero_ps();
        let mut c10 = _mm256_setzero_ps();
        let mut c11 = _mm256_setzero_ps();
        let mut c20 = _mm256_setzero_ps();
        let mut c21 = _mm256_setzero_ps();
        let mut c30 = _mm256_setzero_ps();
        let mut c31 = _mm256_setzero_ps();
        let mut c40 = _mm256_setzero_ps();
        let mut c41 = _mm256_setzero_ps();
        let mut c50 = _mm256_setzero_ps();
        let mut c51 = _mm256_setzero_ps();
        let mut ap = a;
        let mut bp = b;
        let mut k = 0usize;
        macro_rules! step_k {
            () => {{
                let b0 = _mm256_loadu_ps(bp);
                let b1 = _mm256_loadu_ps(bp.add(8));
                bp = bp.add(16);
                let x0 = _mm256_set1_ps(*ap);
                c00 = _mm256_fmadd_ps(x0, b0, c00);
                c01 = _mm256_fmadd_ps(x0, b1, c01);
                let x1 = _mm256_set1_ps(*ap.add(1));
                c10 = _mm256_fmadd_ps(x1, b0, c10);
                c11 = _mm256_fmadd_ps(x1, b1, c11);
                let x2 = _mm256_set1_ps(*ap.add(2));
                c20 = _mm256_fmadd_ps(x2, b0, c20);
                c21 = _mm256_fmadd_ps(x2, b1, c21);
                let x3 = _mm256_set1_ps(*ap.add(3));
                c30 = _mm256_fmadd_ps(x3, b0, c30);
                c31 = _mm256_fmadd_ps(x3, b1, c31);
                let x4 = _mm256_set1_ps(*ap.add(4));
                c40 = _mm256_fmadd_ps(x4, b0, c40);
                c41 = _mm256_fmadd_ps(x4, b1, c41);
                let x5 = _mm256_set1_ps(*ap.add(5));
                c50 = _mm256_fmadd_ps(x5, b0, c50);
                c51 = _mm256_fmadd_ps(x5, b1, c51);
                ap = ap.add(6);
            }};
        }
        while k + 4 <= k_len {
            _mm_prefetch(bp.add(64) as *const i8, _MM_HINT_T0);
            step_k!();
            step_k!();
            step_k!();
            step_k!();
            k += 4;
        }
        while k < k_len {
            step_k!();
            k += 1;
        }
        let finish = |r0: __m256, r1: __m256, row: usize| {
            if row >= valid_rows {
                return;
            }
            let dst = out.add(row * out_stride);
            let (mut v0, mut v1) = (r0, r1);
            if accumulate {
                v0 = _mm256_add_ps(v0, _mm256_loadu_ps(dst));
                v1 = _mm256_add_ps(v1, _mm256_loadu_ps(dst.add(8)));
            } else if bias_present {
                v0 = _mm256_add_ps(v0, _mm256_loadu_ps(bias));
                v1 = _mm256_add_ps(v1, _mm256_loadu_ps(bias.add(8)));
            }
            _mm256_storeu_ps(dst, v0);
            _mm256_storeu_ps(dst.add(8), v1);
        };
        finish(c00, c01, 0);
        finish(c10, c11, 1);
        finish(c20, c21, 2);
        finish(c30, c31, 3);
        finish(c40, c41, 4);
        finish(c50, c51, 5);
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn qk_4x16_avx2(
    q: *const f32,
    q_stride: usize,
    k_packed: *const f32,
    k_stride: usize,
    head_dim: usize,
    out: *mut f32,
    out_stride: usize,
    cols: usize,
) {
    unsafe {
        let mut c00 = _mm256_setzero_ps();
        let mut c01 = _mm256_setzero_ps();
        let mut c10 = _mm256_setzero_ps();
        let mut c11 = _mm256_setzero_ps();
        let mut c20 = _mm256_setzero_ps();
        let mut c21 = _mm256_setzero_ps();
        let mut c30 = _mm256_setzero_ps();
        let mut c31 = _mm256_setzero_ps();
        let row0 = q;
        let row1 = q.add(q_stride);
        let row2 = q.add(2 * q_stride);
        let row3 = q.add(3 * q_stride);
        let mut kp = k_packed;
        for d in 0..head_dim {
            let k0 = _mm256_loadu_ps(kp);
            let k1 = _mm256_loadu_ps(kp.add(8));
            kp = kp.add(k_stride);
            let q0 = _mm256_set1_ps(*row0.add(d));
            c00 = _mm256_fmadd_ps(q0, k0, c00);
            c01 = _mm256_fmadd_ps(q0, k1, c01);
            let q1 = _mm256_set1_ps(*row1.add(d));
            c10 = _mm256_fmadd_ps(q1, k0, c10);
            c11 = _mm256_fmadd_ps(q1, k1, c11);
            let q2 = _mm256_set1_ps(*row2.add(d));
            c20 = _mm256_fmadd_ps(q2, k0, c20);
            c21 = _mm256_fmadd_ps(q2, k1, c21);
            let q3 = _mm256_set1_ps(*row3.add(d));
            c30 = _mm256_fmadd_ps(q3, k0, c30);
            c31 = _mm256_fmadd_ps(q3, k1, c31);
        }
        if cols == 16 {
            _mm256_storeu_ps(out, c00);
            _mm256_storeu_ps(out.add(8), c01);
            _mm256_storeu_ps(out.add(out_stride), c10);
            _mm256_storeu_ps(out.add(out_stride + 8), c11);
            _mm256_storeu_ps(out.add(2 * out_stride), c20);
            _mm256_storeu_ps(out.add(2 * out_stride + 8), c21);
            _mm256_storeu_ps(out.add(3 * out_stride), c30);
            _mm256_storeu_ps(out.add(3 * out_stride + 8), c31);
        } else {
            let rows = [(c00, c01), (c10, c11), (c20, c21), (c30, c31)];
            let mut buf = [0.0f32; 16];
            for (r, (lo, hi)) in rows.into_iter().enumerate() {
                _mm256_storeu_ps(buf.as_mut_ptr(), lo);
                _mm256_storeu_ps(buf.as_mut_ptr().add(8), hi);
                std::ptr::copy_nonoverlapping(buf.as_ptr(), out.add(r * out_stride), cols);
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn qk_1x16_avx2(
    q: *const f32,
    k_packed: *const f32,
    k_stride: usize,
    head_dim: usize,
    out: *mut f32,
    cols: usize,
) {
    unsafe {
        let mut c0 = _mm256_setzero_ps();
        let mut c1 = _mm256_setzero_ps();
        let mut kp = k_packed;
        for d in 0..head_dim {
            let k0 = _mm256_loadu_ps(kp);
            let k1 = _mm256_loadu_ps(kp.add(8));
            kp = kp.add(k_stride);
            let qv = _mm256_set1_ps(*q.add(d));
            c0 = _mm256_fmadd_ps(qv, k0, c0);
            c1 = _mm256_fmadd_ps(qv, k1, c1);
        }
        if cols == 16 {
            _mm256_storeu_ps(out, c0);
            _mm256_storeu_ps(out.add(8), c1);
        } else {
            let mut buf = [0.0f32; 16];
            _mm256_storeu_ps(buf.as_mut_ptr(), c0);
            _mm256_storeu_ps(buf.as_mut_ptr().add(8), c1);
            std::ptr::copy_nonoverlapping(buf.as_ptr(), out, cols);
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn pv_4x16_avx2(
    probs: *const f32,
    prob_stride: usize,
    v: *const f32,
    v_stride: usize,
    keys: usize,
    out: *mut f32,
    out_stride: usize,
    accumulate: bool,
) {
    unsafe {
        let load = |ptr: *const f32| {
            if accumulate {
                _mm256_loadu_ps(ptr)
            } else {
                _mm256_setzero_ps()
            }
        };
        let mut a00 = load(out);
        let mut a01 = load(out.add(8));
        let mut a10 = load(out.add(out_stride));
        let mut a11 = load(out.add(out_stride + 8));
        let mut a20 = load(out.add(2 * out_stride));
        let mut a21 = load(out.add(2 * out_stride + 8));
        let mut a30 = load(out.add(3 * out_stride));
        let mut a31 = load(out.add(3 * out_stride + 8));
        let p0 = probs;
        let p1 = probs.add(prob_stride);
        let p2 = probs.add(2 * prob_stride);
        let p3 = probs.add(3 * prob_stride);
        let mut vp = v;
        for kj in 0..keys {
            let v0 = _mm256_loadu_ps(vp);
            let v1 = _mm256_loadu_ps(vp.add(8));
            vp = vp.add(v_stride);
            let q0 = _mm256_set1_ps(*p0.add(kj));
            a00 = _mm256_fmadd_ps(q0, v0, a00);
            a01 = _mm256_fmadd_ps(q0, v1, a01);
            let q1 = _mm256_set1_ps(*p1.add(kj));
            a10 = _mm256_fmadd_ps(q1, v0, a10);
            a11 = _mm256_fmadd_ps(q1, v1, a11);
            let q2 = _mm256_set1_ps(*p2.add(kj));
            a20 = _mm256_fmadd_ps(q2, v0, a20);
            a21 = _mm256_fmadd_ps(q2, v1, a21);
            let q3 = _mm256_set1_ps(*p3.add(kj));
            a30 = _mm256_fmadd_ps(q3, v0, a30);
            a31 = _mm256_fmadd_ps(q3, v1, a31);
        }
        _mm256_storeu_ps(out, a00);
        _mm256_storeu_ps(out.add(8), a01);
        _mm256_storeu_ps(out.add(out_stride), a10);
        _mm256_storeu_ps(out.add(out_stride + 8), a11);
        _mm256_storeu_ps(out.add(2 * out_stride), a20);
        _mm256_storeu_ps(out.add(2 * out_stride + 8), a21);
        _mm256_storeu_ps(out.add(3 * out_stride), a30);
        _mm256_storeu_ps(out.add(3 * out_stride + 8), a31);
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn pv_4x8_avx2(
    probs: *const f32,
    prob_stride: usize,
    v: *const f32,
    v_stride: usize,
    keys: usize,
    out: *mut f32,
    out_stride: usize,
    accumulate: bool,
) {
    unsafe {
        let load = |ptr: *const f32| {
            if accumulate {
                _mm256_loadu_ps(ptr)
            } else {
                _mm256_setzero_ps()
            }
        };
        let mut a0 = load(out);
        let mut a1 = load(out.add(out_stride));
        let mut a2 = load(out.add(2 * out_stride));
        let mut a3 = load(out.add(3 * out_stride));
        for kj in 0..keys {
            let v0 = _mm256_loadu_ps(v.add(kj * v_stride));
            a0 = _mm256_fmadd_ps(_mm256_set1_ps(*probs.add(kj)), v0, a0);
            a1 = _mm256_fmadd_ps(_mm256_set1_ps(*probs.add(prob_stride + kj)), v0, a1);
            a2 = _mm256_fmadd_ps(_mm256_set1_ps(*probs.add(2 * prob_stride + kj)), v0, a2);
            a3 = _mm256_fmadd_ps(_mm256_set1_ps(*probs.add(3 * prob_stride + kj)), v0, a3);
        }
        _mm256_storeu_ps(out, a0);
        _mm256_storeu_ps(out.add(out_stride), a1);
        _mm256_storeu_ps(out.add(2 * out_stride), a2);
        _mm256_storeu_ps(out.add(3 * out_stride), a3);
    }
}

impl FloatIsa for Avx2F32 {
    const LANES: usize = 8;
    type V = __m256;
    type IV = __m256i;
    type Mask = __m256;

    #[inline(always)]
    unsafe fn zero(self) -> Self::V {
        unsafe { _mm256_setzero_ps() }
    }
    #[inline(always)]
    unsafe fn splat(self, value: f32) -> Self::V {
        unsafe { _mm256_set1_ps(value) }
    }
    #[inline(always)]
    unsafe fn loadu(self, ptr: *const f32) -> Self::V {
        unsafe { _mm256_loadu_ps(ptr) }
    }
    #[inline(always)]
    unsafe fn storeu(self, ptr: *mut f32, v: Self::V) {
        unsafe { _mm256_storeu_ps(ptr, v) }
    }
    #[inline(always)]
    unsafe fn add(self, a: Self::V, b: Self::V) -> Self::V {
        unsafe { _mm256_add_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn sub(self, a: Self::V, b: Self::V) -> Self::V {
        unsafe { _mm256_sub_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn mul(self, a: Self::V, b: Self::V) -> Self::V {
        unsafe { _mm256_mul_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn div(self, a: Self::V, b: Self::V) -> Self::V {
        unsafe { _mm256_div_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn fmadd(self, a: Self::V, b: Self::V, c: Self::V) -> Self::V {
        unsafe { _mm256_fmadd_ps(a, b, c) }
    }
    #[inline(always)]
    unsafe fn max(self, a: Self::V, b: Self::V) -> Self::V {
        unsafe { _mm256_max_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn min(self, a: Self::V, b: Self::V) -> Self::V {
        unsafe { _mm256_min_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn abs(self, a: Self::V) -> Self::V {
        unsafe { _mm256_andnot_ps(_mm256_set1_ps(-0.0), a) }
    }
    #[inline(always)]
    unsafe fn cmp_eq(self, a: Self::V, b: Self::V) -> Self::Mask {
        unsafe { _mm256_cmp_ps(a, b, _CMP_EQ_OQ) }
    }
    #[inline(always)]
    unsafe fn blend(self, mask: Self::Mask, if_false: Self::V, if_true: Self::V) -> Self::V {
        unsafe { _mm256_blendv_ps(if_false, if_true, mask) }
    }
    #[inline(always)]
    unsafe fn hsum(self, v: Self::V) -> f32 {
        unsafe { hsum256(v) }
    }
    #[inline(always)]
    unsafe fn hmax(self, v: Self::V) -> f32 {
        unsafe { hmax256(v) }
    }
    #[inline(always)]
    unsafe fn cvt_nearest_i32(self, v: Self::V) -> Self::IV {
        unsafe { _mm256_cvtps_epi32(v) }
    }
    #[inline(always)]
    unsafe fn cvt_i32_f32(self, v: Self::IV) -> Self::V {
        unsafe { _mm256_cvtepi32_ps(v) }
    }
    #[inline(always)]
    unsafe fn pow2i(self, n: Self::IV) -> Self::V {
        unsafe {
            _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_add_epi32(n, _mm256_set1_epi32(127)),
                23,
            ))
        }
    }

    #[inline(always)]
    unsafe fn gemm_packed_panels(
        self,
        ap_base: *const f32,
        in_dim: usize,
        pc: usize,
        k_len: usize,
        bp_base: *const f32,
        panel_start: usize,
        panel_end: usize,
        out_base: *mut f32,
        out_stride: usize,
        row_start: usize,
        row_end: usize,
        bias_base: Option<*const f32>,
        accumulate: bool,
    ) {
        const MR: usize = 6;
        const NR: usize = 16;
        unsafe {
            let groups = (row_end - row_start).div_ceil(MR);
            for panel in panel_start..panel_end {
                let n = panel * NR;
                let bptr = bp_base.add(panel * in_dim * NR + pc * NR);
                let bias_ptr = bias_base.map_or(std::ptr::null(), |ptr| ptr.add(n));
                for g in 0..groups {
                    let r = row_start + g * MR;
                    let global_group = row_start / MR + g;
                    let valid_rows = (row_end - r).min(MR);
                    micro_6x16_avx2(
                        ap_base.add((global_group * in_dim + pc) * MR),
                        bptr,
                        k_len,
                        out_base.add(r * out_stride + n),
                        out_stride,
                        valid_rows,
                        bias_ptr,
                        bias_base.is_some(),
                        accumulate,
                    );
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn qk_prepacked(
        self,
        q_ptr: *const f32,
        q_stride: usize,
        packed_ptr: *const f32,
        packed_stride: usize,
        head_dim: usize,
        queries: usize,
        keys: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        unsafe {
            let mut qi = 0usize;
            while qi + 4 <= queries {
                let mut kj = 0usize;
                while kj < keys {
                    let cols = (keys - kj).min(16);
                    qk_4x16_avx2(
                        q_ptr.add(qi * q_stride),
                        q_stride,
                        packed_ptr.add(kj),
                        packed_stride,
                        head_dim,
                        out_ptr.add(qi * out_stride + kj),
                        out_stride,
                        cols,
                    );
                    kj += 16;
                }
                qi += 4;
            }
            while qi < queries {
                let mut kj = 0usize;
                while kj < keys {
                    let cols = (keys - kj).min(16);
                    qk_1x16_avx2(
                        q_ptr.add(qi * q_stride),
                        packed_ptr.add(kj),
                        packed_stride,
                        head_dim,
                        out_ptr.add(qi * out_stride + kj),
                        cols,
                    );
                    kj += 16;
                }
                qi += 1;
            }
        }
    }

    #[inline(always)]
    unsafe fn pv_block(
        self,
        probs_ptr: *const f32,
        prob_stride: usize,
        v_ptr: *const f32,
        v_stride: usize,
        head_dim: usize,
        queries: usize,
        keys: usize,
        out_ptr: *mut f32,
        out_stride: usize,
        accumulate: bool,
    ) {
        unsafe {
            let mut qi = 0usize;
            while qi + 4 <= queries {
                let mut d = 0usize;
                while d + 16 <= head_dim {
                    pv_4x16_avx2(
                        probs_ptr.add(qi * prob_stride),
                        prob_stride,
                        v_ptr.add(d),
                        v_stride,
                        keys,
                        out_ptr.add(qi * out_stride + d),
                        out_stride,
                        accumulate,
                    );
                    d += 16;
                }
                if d + 8 <= head_dim {
                    pv_4x8_avx2(
                        probs_ptr.add(qi * prob_stride),
                        prob_stride,
                        v_ptr.add(d),
                        v_stride,
                        keys,
                        out_ptr.add(qi * out_stride + d),
                        out_stride,
                        accumulate,
                    );
                    d += 8;
                }
                while d < head_dim {
                    for r in 0..4 {
                        let dst = (qi + r) * out_stride + d;
                        let mut sum = if accumulate { *out_ptr.add(dst) } else { 0.0 };
                        for kj in 0..keys {
                            sum = (*probs_ptr.add((qi + r) * prob_stride + kj))
                                .mul_add(*v_ptr.add(kj * v_stride + d), sum);
                        }
                        *out_ptr.add(dst) = sum;
                    }
                    d += 1;
                }
                qi += 4;
            }
            while qi < queries {
                let dst_row = out_ptr.add(qi * out_stride);
                if !accumulate {
                    std::slice::from_raw_parts_mut(dst_row, head_dim).fill(0.0);
                }
                for kj in 0..keys {
                    let p = *probs_ptr.add(qi * prob_stride + kj);
                    let pv = _mm256_set1_ps(p);
                    let vr = v_ptr.add(kj * v_stride);
                    let mut d = 0usize;
                    while d + 8 <= head_dim {
                        let cur = _mm256_loadu_ps(dst_row.add(d));
                        _mm256_storeu_ps(
                            dst_row.add(d),
                            _mm256_fmadd_ps(pv, _mm256_loadu_ps(vr.add(d)), cur),
                        );
                        d += 8;
                    }
                    while d < head_dim {
                        *dst_row.add(d) = p.mul_add(*vr.add(d), *dst_row.add(d));
                        d += 1;
                    }
                }
                qi += 1;
            }
        }
    }
}

// ============================================================================
// AVX512F implementation (16-wide __m512)
// ============================================================================

#[target_feature(enable = "avx2,fma,avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn micro_6x32_avx512(
    a: *const f32,
    b0: *const f32,
    b1: *const f32,
    k_len: usize,
    out: *mut f32,
    out_stride: usize,
    valid_rows: usize,
    bias: *const f32,
    bias_present: bool,
    accumulate: bool,
) {
    unsafe {
        let mut c00 = _mm512_setzero_ps();
        let mut c01 = _mm512_setzero_ps();
        let mut c10 = _mm512_setzero_ps();
        let mut c11 = _mm512_setzero_ps();
        let mut c20 = _mm512_setzero_ps();
        let mut c21 = _mm512_setzero_ps();
        let mut c30 = _mm512_setzero_ps();
        let mut c31 = _mm512_setzero_ps();
        let mut c40 = _mm512_setzero_ps();
        let mut c41 = _mm512_setzero_ps();
        let mut c50 = _mm512_setzero_ps();
        let mut c51 = _mm512_setzero_ps();
        let mut ap = a;
        let mut bp0 = b0;
        let mut bp1 = b1;
        let mut k = 0usize;
        macro_rules! step_k {
            () => {{
                let w0 = _mm512_loadu_ps(bp0);
                let w1 = _mm512_loadu_ps(bp1);
                bp0 = bp0.add(16);
                bp1 = bp1.add(16);
                let x0 = _mm512_set1_ps(*ap);
                c00 = _mm512_fmadd_ps(x0, w0, c00);
                c01 = _mm512_fmadd_ps(x0, w1, c01);
                let x1 = _mm512_set1_ps(*ap.add(1));
                c10 = _mm512_fmadd_ps(x1, w0, c10);
                c11 = _mm512_fmadd_ps(x1, w1, c11);
                let x2 = _mm512_set1_ps(*ap.add(2));
                c20 = _mm512_fmadd_ps(x2, w0, c20);
                c21 = _mm512_fmadd_ps(x2, w1, c21);
                let x3 = _mm512_set1_ps(*ap.add(3));
                c30 = _mm512_fmadd_ps(x3, w0, c30);
                c31 = _mm512_fmadd_ps(x3, w1, c31);
                let x4 = _mm512_set1_ps(*ap.add(4));
                c40 = _mm512_fmadd_ps(x4, w0, c40);
                c41 = _mm512_fmadd_ps(x4, w1, c41);
                let x5 = _mm512_set1_ps(*ap.add(5));
                c50 = _mm512_fmadd_ps(x5, w0, c50);
                c51 = _mm512_fmadd_ps(x5, w1, c51);
                ap = ap.add(6);
            }};
        }
        while k + 4 <= k_len {
            _mm_prefetch(bp0.add(64) as *const i8, _MM_HINT_T0);
            _mm_prefetch(bp1.add(64) as *const i8, _MM_HINT_T0);
            step_k!();
            step_k!();
            step_k!();
            step_k!();
            k += 4;
        }
        while k < k_len {
            step_k!();
            k += 1;
        }
        let finish = |r0: __m512, r1: __m512, row: usize| {
            if row >= valid_rows {
                return;
            }
            let dst = out.add(row * out_stride);
            let (mut v0, mut v1) = (r0, r1);
            if accumulate {
                v0 = _mm512_add_ps(v0, _mm512_loadu_ps(dst));
                v1 = _mm512_add_ps(v1, _mm512_loadu_ps(dst.add(16)));
            } else if bias_present {
                v0 = _mm512_add_ps(v0, _mm512_loadu_ps(bias));
                v1 = _mm512_add_ps(v1, _mm512_loadu_ps(bias.add(16)));
            }
            _mm512_storeu_ps(dst, v0);
            _mm512_storeu_ps(dst.add(16), v1);
        };
        finish(c00, c01, 0);
        finish(c10, c11, 1);
        finish(c20, c21, 2);
        finish(c30, c31, 3);
        finish(c40, c41, 4);
        finish(c50, c51, 5);
    }
}

#[target_feature(enable = "avx2,fma,avx512f")]
unsafe fn micro_6x16_avx512(
    a: *const f32,
    b: *const f32,
    k_len: usize,
    out: *mut f32,
    out_stride: usize,
    valid_rows: usize,
    bias: *const f32,
    bias_present: bool,
    accumulate: bool,
) {
    unsafe {
        let mut c0 = _mm512_setzero_ps();
        let mut c1 = _mm512_setzero_ps();
        let mut c2 = _mm512_setzero_ps();
        let mut c3 = _mm512_setzero_ps();
        let mut c4 = _mm512_setzero_ps();
        let mut c5 = _mm512_setzero_ps();
        let mut ap = a;
        let mut bp = b;
        let mut k = 0usize;
        macro_rules! step_k {
            () => {{
                let w = _mm512_loadu_ps(bp);
                bp = bp.add(16);
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(*ap), w, c0);
                c1 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(1)), w, c1);
                c2 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(2)), w, c2);
                c3 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(3)), w, c3);
                c4 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(4)), w, c4);
                c5 = _mm512_fmadd_ps(_mm512_set1_ps(*ap.add(5)), w, c5);
                ap = ap.add(6);
            }};
        }
        while k + 4 <= k_len {
            _mm_prefetch(bp.add(64) as *const i8, _MM_HINT_T0);
            step_k!();
            step_k!();
            step_k!();
            step_k!();
            k += 4;
        }
        while k < k_len {
            step_k!();
            k += 1;
        }
        let finish = |r0: __m512, row: usize| {
            if row >= valid_rows {
                return;
            }
            let dst = out.add(row * out_stride);
            let mut v0 = r0;
            if accumulate {
                v0 = _mm512_add_ps(v0, _mm512_loadu_ps(dst));
            } else if bias_present {
                v0 = _mm512_add_ps(v0, _mm512_loadu_ps(bias));
            }
            _mm512_storeu_ps(dst, v0);
        };
        finish(c0, 0);
        finish(c1, 1);
        finish(c2, 2);
        finish(c3, 3);
        finish(c4, 4);
        finish(c5, 5);
    }
}

#[target_feature(enable = "avx2,fma,avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn qk_8x16_avx512(
    q: *const f32,
    q_stride: usize,
    k_packed: *const f32,
    k_stride: usize,
    head_dim: usize,
    out: *mut f32,
    out_stride: usize,
    valid_rows: usize,
    cols: usize,
) {
    unsafe {
        let mask: __mmask16 = if cols >= 16 {
            u16::MAX
        } else {
            ((1u32 << cols) - 1) as u16
        };
        let r0 = q;
        let r1 = if valid_rows > 1 { q.add(q_stride) } else { q };
        let r2 = if valid_rows > 2 {
            q.add(2 * q_stride)
        } else {
            q
        };
        let r3 = if valid_rows > 3 {
            q.add(3 * q_stride)
        } else {
            q
        };
        let r4 = if valid_rows > 4 {
            q.add(4 * q_stride)
        } else {
            q
        };
        let r5 = if valid_rows > 5 {
            q.add(5 * q_stride)
        } else {
            q
        };
        let r6 = if valid_rows > 6 {
            q.add(6 * q_stride)
        } else {
            q
        };
        let r7 = if valid_rows > 7 {
            q.add(7 * q_stride)
        } else {
            q
        };
        let mut c0 = _mm512_setzero_ps();
        let mut c1 = _mm512_setzero_ps();
        let mut c2 = _mm512_setzero_ps();
        let mut c3 = _mm512_setzero_ps();
        let mut c4 = _mm512_setzero_ps();
        let mut c5 = _mm512_setzero_ps();
        let mut c6 = _mm512_setzero_ps();
        let mut c7 = _mm512_setzero_ps();
        let mut kp = k_packed;
        for d in 0..head_dim {
            let kv = _mm512_maskz_loadu_ps(mask, kp);
            kp = kp.add(k_stride);
            c0 = _mm512_fmadd_ps(_mm512_set1_ps(*r0.add(d)), kv, c0);
            c1 = _mm512_fmadd_ps(_mm512_set1_ps(*r1.add(d)), kv, c1);
            c2 = _mm512_fmadd_ps(_mm512_set1_ps(*r2.add(d)), kv, c2);
            c3 = _mm512_fmadd_ps(_mm512_set1_ps(*r3.add(d)), kv, c3);
            c4 = _mm512_fmadd_ps(_mm512_set1_ps(*r4.add(d)), kv, c4);
            c5 = _mm512_fmadd_ps(_mm512_set1_ps(*r5.add(d)), kv, c5);
            c6 = _mm512_fmadd_ps(_mm512_set1_ps(*r6.add(d)), kv, c6);
            c7 = _mm512_fmadd_ps(_mm512_set1_ps(*r7.add(d)), kv, c7);
        }
        let accs = [c0, c1, c2, c3, c4, c5, c6, c7];
        for (row, &acc) in accs.iter().enumerate().take(valid_rows) {
            let dst = out.add(row * out_stride);
            if cols == 16 {
                _mm512_storeu_ps(dst, acc);
            } else {
                _mm512_mask_storeu_ps(dst, mask, acc);
            }
        }
    }
}

#[target_feature(enable = "avx2,fma,avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn pv_8x32_avx512(
    p: [*const f32; 8],
    v: *const f32,
    v_stride: usize,
    keys: usize,
    out: *mut f32,
    out_stride: usize,
    accumulate: bool,
    valid_rows: usize,
) {
    unsafe {
        let zero = _mm512_setzero_ps();
        macro_rules! init_row {
            ($r:expr, $a0:ident, $a1:ident) => {
                let mut $a0 = if accumulate && valid_rows > $r {
                    _mm512_loadu_ps(out.add($r * out_stride))
                } else {
                    zero
                };
                let mut $a1 = if accumulate && valid_rows > $r {
                    _mm512_loadu_ps(out.add($r * out_stride + 16))
                } else {
                    zero
                };
            };
        }
        init_row!(0, a00, a01);
        init_row!(1, a10, a11);
        init_row!(2, a20, a21);
        init_row!(3, a30, a31);
        init_row!(4, a40, a41);
        init_row!(5, a50, a51);
        init_row!(6, a60, a61);
        init_row!(7, a70, a71);
        let mut vp = v;
        for kj in 0..keys {
            let v0 = _mm512_loadu_ps(vp);
            let v1 = _mm512_loadu_ps(vp.add(16));
            vp = vp.add(v_stride);
            let q0 = _mm512_set1_ps(*p[0].add(kj));
            a00 = _mm512_fmadd_ps(q0, v0, a00);
            a01 = _mm512_fmadd_ps(q0, v1, a01);
            let q1 = _mm512_set1_ps(*p[1].add(kj));
            a10 = _mm512_fmadd_ps(q1, v0, a10);
            a11 = _mm512_fmadd_ps(q1, v1, a11);
            let q2 = _mm512_set1_ps(*p[2].add(kj));
            a20 = _mm512_fmadd_ps(q2, v0, a20);
            a21 = _mm512_fmadd_ps(q2, v1, a21);
            let q3 = _mm512_set1_ps(*p[3].add(kj));
            a30 = _mm512_fmadd_ps(q3, v0, a30);
            a31 = _mm512_fmadd_ps(q3, v1, a31);
            let q4 = _mm512_set1_ps(*p[4].add(kj));
            a40 = _mm512_fmadd_ps(q4, v0, a40);
            a41 = _mm512_fmadd_ps(q4, v1, a41);
            let q5 = _mm512_set1_ps(*p[5].add(kj));
            a50 = _mm512_fmadd_ps(q5, v0, a50);
            a51 = _mm512_fmadd_ps(q5, v1, a51);
            let q6 = _mm512_set1_ps(*p[6].add(kj));
            a60 = _mm512_fmadd_ps(q6, v0, a60);
            a61 = _mm512_fmadd_ps(q6, v1, a61);
            let q7 = _mm512_set1_ps(*p[7].add(kj));
            a70 = _mm512_fmadd_ps(q7, v0, a70);
            a71 = _mm512_fmadd_ps(q7, v1, a71);
        }
        let rows = [
            (a00, a01),
            (a10, a11),
            (a20, a21),
            (a30, a31),
            (a40, a41),
            (a50, a51),
            (a60, a61),
            (a70, a71),
        ];
        for (r, (lo, hi)) in rows.into_iter().enumerate().take(valid_rows) {
            _mm512_storeu_ps(out.add(r * out_stride), lo);
            _mm512_storeu_ps(out.add(r * out_stride + 16), hi);
        }
    }
}

#[target_feature(enable = "avx2,fma,avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn pv_8x16_avx512(
    p: [*const f32; 8],
    v: *const f32,
    v_stride: usize,
    keys: usize,
    out: *mut f32,
    out_stride: usize,
    accumulate: bool,
    valid_rows: usize,
    cols: usize,
) {
    unsafe {
        let mask: __mmask16 = if cols >= 16 {
            u16::MAX
        } else {
            ((1u32 << cols) - 1) as u16
        };
        let zero = _mm512_setzero_ps();
        let mut a = [zero; 8];
        if accumulate {
            for (r, slot) in a.iter_mut().enumerate().take(valid_rows) {
                *slot = _mm512_maskz_loadu_ps(mask, out.add(r * out_stride));
            }
        }
        let mut vp = v;
        for kj in 0..keys {
            let v0 = _mm512_maskz_loadu_ps(mask, vp);
            vp = vp.add(v_stride);
            a[0] = _mm512_fmadd_ps(_mm512_set1_ps(*p[0].add(kj)), v0, a[0]);
            a[1] = _mm512_fmadd_ps(_mm512_set1_ps(*p[1].add(kj)), v0, a[1]);
            a[2] = _mm512_fmadd_ps(_mm512_set1_ps(*p[2].add(kj)), v0, a[2]);
            a[3] = _mm512_fmadd_ps(_mm512_set1_ps(*p[3].add(kj)), v0, a[3]);
            a[4] = _mm512_fmadd_ps(_mm512_set1_ps(*p[4].add(kj)), v0, a[4]);
            a[5] = _mm512_fmadd_ps(_mm512_set1_ps(*p[5].add(kj)), v0, a[5]);
            a[6] = _mm512_fmadd_ps(_mm512_set1_ps(*p[6].add(kj)), v0, a[6]);
            a[7] = _mm512_fmadd_ps(_mm512_set1_ps(*p[7].add(kj)), v0, a[7]);
        }
        for (r, &acc) in a.iter().enumerate().take(valid_rows) {
            _mm512_mask_storeu_ps(out.add(r * out_stride), mask, acc);
        }
    }
}

impl FloatIsa for Avx512F32 {
    const LANES: usize = 16;
    type V = __m512;
    type IV = __m512i;
    type Mask = __mmask16;

    #[inline(always)]
    unsafe fn zero(self) -> Self::V {
        unsafe { _mm512_setzero_ps() }
    }
    #[inline(always)]
    unsafe fn splat(self, value: f32) -> Self::V {
        unsafe { _mm512_set1_ps(value) }
    }
    #[inline(always)]
    unsafe fn loadu(self, ptr: *const f32) -> Self::V {
        unsafe { _mm512_loadu_ps(ptr) }
    }
    #[inline(always)]
    unsafe fn storeu(self, ptr: *mut f32, v: Self::V) {
        unsafe { _mm512_storeu_ps(ptr, v) }
    }
    #[inline(always)]
    unsafe fn add(self, a: Self::V, b: Self::V) -> Self::V {
        unsafe { _mm512_add_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn sub(self, a: Self::V, b: Self::V) -> Self::V {
        unsafe { _mm512_sub_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn mul(self, a: Self::V, b: Self::V) -> Self::V {
        unsafe { _mm512_mul_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn div(self, a: Self::V, b: Self::V) -> Self::V {
        unsafe { _mm512_div_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn fmadd(self, a: Self::V, b: Self::V, c: Self::V) -> Self::V {
        unsafe { _mm512_fmadd_ps(a, b, c) }
    }
    #[inline(always)]
    unsafe fn max(self, a: Self::V, b: Self::V) -> Self::V {
        unsafe { _mm512_max_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn min(self, a: Self::V, b: Self::V) -> Self::V {
        unsafe { _mm512_min_ps(a, b) }
    }
    #[inline(always)]
    unsafe fn abs(self, a: Self::V) -> Self::V {
        unsafe { _mm512_abs_ps(a) }
    }
    #[inline(always)]
    unsafe fn cmp_eq(self, a: Self::V, b: Self::V) -> Self::Mask {
        unsafe { _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(a, b) }
    }
    #[inline(always)]
    unsafe fn blend(self, mask: Self::Mask, if_false: Self::V, if_true: Self::V) -> Self::V {
        unsafe { _mm512_mask_blend_ps(mask, if_false, if_true) }
    }
    #[inline(always)]
    unsafe fn hsum(self, v: Self::V) -> f32 {
        unsafe { hsum512(v) }
    }
    #[inline(always)]
    unsafe fn hmax(self, v: Self::V) -> f32 {
        unsafe { _mm512_reduce_max_ps(v) }
    }
    #[inline(always)]
    unsafe fn cvt_nearest_i32(self, v: Self::V) -> Self::IV {
        unsafe { _mm512_cvtps_epi32(v) }
    }
    #[inline(always)]
    unsafe fn cvt_i32_f32(self, v: Self::IV) -> Self::V {
        unsafe { _mm512_cvtepi32_ps(v) }
    }
    #[inline(always)]
    unsafe fn pow2i(self, n: Self::IV) -> Self::V {
        unsafe {
            _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_add_epi32(n, _mm512_set1_epi32(127)),
                23,
            ))
        }
    }

    #[inline(always)]
    unsafe fn gemm_packed_panels(
        self,
        ap_base: *const f32,
        in_dim: usize,
        pc: usize,
        k_len: usize,
        bp_base: *const f32,
        panel_start: usize,
        panel_end: usize,
        out_base: *mut f32,
        out_stride: usize,
        row_start: usize,
        row_end: usize,
        bias_base: Option<*const f32>,
        accumulate: bool,
    ) {
        const MR: usize = 6;
        const NR: usize = 16;
        unsafe {
            let groups = (row_end - row_start).div_ceil(MR);
            let mut panel = panel_start;
            while panel + 2 <= panel_end {
                let n = panel * NR;
                let bptr0 = bp_base.add(panel * in_dim * NR + pc * NR);
                let bptr1 = bptr0.add(in_dim * NR);
                let bias_ptr = bias_base.map_or(std::ptr::null(), |ptr| ptr.add(n));
                for g in 0..groups {
                    let r = row_start + g * MR;
                    let global_group = row_start / MR + g;
                    let valid_rows = (row_end - r).min(MR);
                    micro_6x32_avx512(
                        ap_base.add((global_group * in_dim + pc) * MR),
                        bptr0,
                        bptr1,
                        k_len,
                        out_base.add(r * out_stride + n),
                        out_stride,
                        valid_rows,
                        bias_ptr,
                        bias_base.is_some(),
                        accumulate,
                    );
                }
                panel += 2;
            }
            if panel < panel_end {
                let n = panel * NR;
                let bptr = bp_base.add(panel * in_dim * NR + pc * NR);
                let bias_ptr = bias_base.map_or(std::ptr::null(), |ptr| ptr.add(n));
                for g in 0..groups {
                    let r = row_start + g * MR;
                    let global_group = row_start / MR + g;
                    let valid_rows = (row_end - r).min(MR);
                    micro_6x16_avx512(
                        ap_base.add((global_group * in_dim + pc) * MR),
                        bptr,
                        k_len,
                        out_base.add(r * out_stride + n),
                        out_stride,
                        valid_rows,
                        bias_ptr,
                        bias_base.is_some(),
                        accumulate,
                    );
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn qk_prepacked(
        self,
        q_ptr: *const f32,
        q_stride: usize,
        packed_ptr: *const f32,
        packed_stride: usize,
        head_dim: usize,
        queries: usize,
        keys: usize,
        out_ptr: *mut f32,
        out_stride: usize,
    ) {
        unsafe {
            let mut qi = 0usize;
            while qi < queries {
                let rows = (queries - qi).min(8);
                let mut kj = 0usize;
                while kj < keys {
                    let cols = (keys - kj).min(16);
                    qk_8x16_avx512(
                        q_ptr.add(qi * q_stride),
                        q_stride,
                        packed_ptr.add(kj),
                        packed_stride,
                        head_dim,
                        out_ptr.add(qi * out_stride + kj),
                        out_stride,
                        rows,
                        cols,
                    );
                    kj += 16;
                }
                qi += 8;
            }
        }
    }

    #[inline(always)]
    unsafe fn pv_block(
        self,
        probs_ptr: *const f32,
        prob_stride: usize,
        v_ptr: *const f32,
        v_stride: usize,
        head_dim: usize,
        queries: usize,
        keys: usize,
        out_ptr: *mut f32,
        out_stride: usize,
        accumulate: bool,
    ) {
        unsafe {
            let mut qi = 0usize;
            while qi < queries {
                let rows = (queries - qi).min(8);
                let p0 = probs_ptr.add(qi * prob_stride);
                let mut p = [p0; 8];
                for (r, slot) in p.iter_mut().enumerate().take(rows).skip(1) {
                    *slot = probs_ptr.add((qi + r) * prob_stride);
                }
                let mut d = 0usize;
                while d + 32 <= head_dim {
                    pv_8x32_avx512(
                        p,
                        v_ptr.add(d),
                        v_stride,
                        keys,
                        out_ptr.add(qi * out_stride + d),
                        out_stride,
                        accumulate,
                        rows,
                    );
                    d += 32;
                }
                while d < head_dim {
                    let cols = (head_dim - d).min(16);
                    pv_8x16_avx512(
                        p,
                        v_ptr.add(d),
                        v_stride,
                        keys,
                        out_ptr.add(qi * out_stride + d),
                        out_stride,
                        accumulate,
                        rows,
                        cols,
                    );
                    d += 16;
                }
                qi += 8;
            }
        }
    }
}
