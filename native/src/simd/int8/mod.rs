//! Unified INT8 SIMD trait (`Avx2Int8`, `AvxVnniInt8`, and `Avx512VnniInt8`).
//!
//! All three backends consume the exact same `[out/16, in/4, 16, 4]` `i8` packed linear weights,
//! `[panel, head_dim/4, 16, 4]` K panels, and `[block, panel, 8, 16, 4]` V blocks, and produce
//! mathematically identical integer inner products without `i16` saturation.

#![cfg(target_arch = "x86_64")]

mod avx2;
mod avx512_vnni;
mod avx_vnni;

use std::arch::x86_64::*;

pub trait Int8Isa: Copy + Send + Sync + 'static {
    const GEMM_MR: usize;
    const QK_MR: usize;
    const PV_MR: usize;
    /// Byte value representing a quantized zero in packed K panels (`0` on AVX2, `128` on VNNI).
    const K_ZERO_BYTE: u8;

    #[allow(clippy::too_many_arguments)]
    unsafe fn quantize_activation_rows(
        self,
        x: *const f32,
        start_row: usize,
        end_row: usize,
        in_dim: usize,
        smooth_inv: *const f32,
        q_x: *mut u8,
        abs_x: *mut u8,
        scale_a: *mut f32,
    );

    #[allow(clippy::too_many_arguments)]
    unsafe fn gemm_panels(
        self,
        q_x: *const u8,
        abs_x: *const u8,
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
    );

    #[allow(clippy::too_many_arguments)]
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
    );

    #[allow(clippy::too_many_arguments)]
    unsafe fn quantize_queries(
        self,
        q: &[f32],
        q_stride: usize,
        q_head_offset: usize,
        head_dim: usize,
        queries: usize,
        q_i8: &mut [i8],
        q_abs: &mut [u8],
        q_scales: &mut [f32],
        q_sums: &mut [i32],
    );

    #[allow(clippy::too_many_arguments)]
    unsafe fn qk_panels(
        self,
        q_i8: &[i8],
        q_abs: &[u8],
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
    );

    #[allow(clippy::too_many_arguments)]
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
    );

    #[allow(clippy::too_many_arguments)]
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
        p_abs: &mut [u8],
        p_scales: &mut [f32],
        sums: &mut [f32],
    );

    #[allow(clippy::too_many_arguments)]
    unsafe fn pv_block(
        self,
        p_buf: &[u8],
        p_abs: &[u8],
        p_scales: &[f32],
        row_alphas: &[f32],
        v_block_ptr: *const i8,
        v_scale_ptr: *const f32,
        v_colsum128_ptr: *const f32,
        padded_head_dim: usize,
        head_dim: usize,
        queries: usize,
        key_count: usize,
        out: &mut [f32],
        out_stride: usize,
        out_head_offset: usize,
    );
}

#[derive(Clone, Copy)]
pub struct Avx2Int8;

#[derive(Clone, Copy)]
pub struct AvxVnniInt8;

#[derive(Clone, Copy)]
pub struct Avx512VnniInt8;

/// Dispatch a generic `Int8Isa` closure once at kernel entry into a `#[target_feature]` function.
#[macro_export]
macro_rules! dispatch_int8_isa {
    ($isa:ident => $body:block) => {{
        #[target_feature(enable = "avx2,fma")]
        unsafe fn run_avx2<F: FnOnce($crate::simd::int8::Avx2Int8) -> R, R>(f: F) -> R {
            f($crate::simd::int8::Avx2Int8)
        }
        #[target_feature(enable = "avx2,fma,avxvnni")]
        unsafe fn run_avx_vnni<F: FnOnce($crate::simd::int8::AvxVnniInt8) -> R, R>(f: F) -> R {
            f($crate::simd::int8::AvxVnniInt8)
        }
        #[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
        unsafe fn run_vnni<F: FnOnce($crate::simd::int8::Avx512VnniInt8) -> R, R>(f: F) -> R {
            f($crate::simd::int8::Avx512VnniInt8)
        }
        if $crate::simd::use_avx512_int8() {
            let closure = |$isa: $crate::simd::int8::Avx512VnniInt8| $body;
            // SAFETY: `use_avx512_int8()` verified `avx512f`, `avx512bw`, and `avx512vnni`.
            unsafe { run_vnni(closure) }
        } else if $crate::simd::use_avx_vnni_int8() {
            let closure = |$isa: $crate::simd::int8::AvxVnniInt8| $body;
            // SAFETY: `use_avx_vnni_int8()` verified `avx2`, `fma`, and `avxvnni`.
            unsafe { run_avx_vnni(closure) }
        } else {
            let closure = |$isa: $crate::simd::int8::Avx2Int8| $body;
            // SAFETY: `x86-64-v3` baseline / `init_isa` verified `avx2` and `fma`.
            unsafe { run_avx2(closure) }
        }
    }};
}

#[target_feature(enable = "avx2,fma")]
#[inline]
pub(super) unsafe fn pack_i32x16_to_i8x16_avx2(i0: __m256i, i1: __m256i) -> __m128i {
    let i0_lo = _mm256_castsi256_si128(i0);
    let i0_hi = _mm256_extracti128_si256::<1>(i0);
    let i1_lo = _mm256_castsi256_si128(i1);
    let i1_hi = _mm256_extracti128_si256::<1>(i1);
    let p0 = _mm_packs_epi32(i0_lo, i0_hi);
    let p1 = _mm_packs_epi32(i1_lo, i1_hi);
    _mm_packs_epi16(p0, p1)
}

#[target_feature(enable = "avx2,fma")]
#[inline]
pub(super) unsafe fn pack_i32x16_to_u8x16_avx2(i0: __m256i, i1: __m256i) -> __m128i {
    let i0_lo = _mm256_castsi256_si128(i0);
    let i0_hi = _mm256_extracti128_si256::<1>(i0);
    let i1_lo = _mm256_castsi256_si128(i1);
    let i1_hi = _mm256_extracti128_si256::<1>(i1);
    let p0 = _mm_packus_epi32(i0_lo, i0_hi);
    let p1 = _mm_packus_epi32(i1_lo, i1_hi);
    _mm_packus_epi16(p0, p1)
}
