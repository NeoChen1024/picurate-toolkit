//! Elementwise SIMD kernels parameterized over [`FloatIsa`] (AVX2 8-lane and AVX512F 16-lane).

use crate::dispatch_float_isa;
use crate::simd::float::FloatIsa;
use rayon::prelude::*;

#[inline(always)]
unsafe fn dot_impl<I: FloatIsa>(isa: I, a: &[f32], b: &[f32]) -> f32 {
    unsafe {
        let lanes = I::LANES;
        let mut acc0 = isa.zero();
        let mut acc1 = isa.zero();
        let mut acc2 = isa.zero();
        let mut acc3 = isa.zero();
        let chunks = a.len() / lanes;
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut c = 0usize;
        while c + 4 <= chunks {
            let o = c * lanes;
            acc0 = isa.fmadd(isa.loadu(ap.add(o)), isa.loadu(bp.add(o)), acc0);
            acc1 = isa.fmadd(
                isa.loadu(ap.add(o + lanes)),
                isa.loadu(bp.add(o + lanes)),
                acc1,
            );
            acc2 = isa.fmadd(
                isa.loadu(ap.add(o + 2 * lanes)),
                isa.loadu(bp.add(o + 2 * lanes)),
                acc2,
            );
            acc3 = isa.fmadd(
                isa.loadu(ap.add(o + 3 * lanes)),
                isa.loadu(bp.add(o + 3 * lanes)),
                acc3,
            );
            c += 4;
        }
        while c < chunks {
            let o = c * lanes;
            acc0 = isa.fmadd(isa.loadu(ap.add(o)), isa.loadu(bp.add(o)), acc0);
            c += 1;
        }
        let mut total = isa.hsum(isa.add(isa.add(acc0, acc1), isa.add(acc2, acc3)));
        for i in chunks * lanes..a.len() {
            total += *ap.add(i) * *bp.add(i);
        }
        total
    }
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len(), "dot product length mismatch");
    dispatch_float_isa!(isa => { unsafe { dot_impl(isa, a, b) } })
}

#[inline(always)]
unsafe fn axpy_impl<I: FloatIsa>(isa: I, dst: &mut [f32], src: &[f32], scale: f32) {
    unsafe {
        let lanes = I::LANES;
        let sv = isa.splat(scale);
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let chunks = dst.len() / lanes;
        for c in 0..chunks {
            let o = c * lanes;
            isa.storeu(
                dp.add(o),
                isa.fmadd(sv, isa.loadu(sp.add(o)), isa.loadu(dp.add(o))),
            );
        }
        for i in chunks * lanes..dst.len() {
            *dp.add(i) += scale * *sp.add(i);
        }
    }
}

#[inline]
pub fn axpy_scaled(dst: &mut [f32], src: &[f32], scale: f32) {
    debug_assert_eq!(dst.len(), src.len(), "axpy length mismatch");
    dispatch_float_isa!(isa => { unsafe { axpy_impl(isa, dst, src, scale) } });
}

/// `dst += src`, elementwise, parallelized across the process pool for large tensors.
pub fn add_in_place(dst: &mut [f32], src: &[f32]) {
    let _profile = crate::profile::scope(crate::profile::Phase::Residual);
    assert_eq!(dst.len(), src.len(), "add_in_place shape mismatch");
    if dst.is_empty() {
        return;
    }
    const CHUNK: usize = 8192;
    if crate::runtime::threads() > 1 && dst.len() >= 262_144 {
        crate::runtime::install(|| {
            dst.par_chunks_mut(CHUNK)
                .zip(src.par_chunks(CHUNK))
                .for_each(|(d, s)| axpy_scaled(d, s, 1.0));
        });
    } else {
        axpy_scaled(dst, src, 1.0);
    }
}

#[inline(always)]
unsafe fn rope_row_impl<I: FloatIsa>(isa: I, row: &mut [f32], cos: &[f32], sin: &[f32]) {
    unsafe {
        let lanes = I::LANES;
        let half = cos.len();
        let ptr = row.as_mut_ptr();
        let mut o = 0usize;
        while o + lanes <= half {
            let q0 = isa.loadu(ptr.add(o));
            let q1 = isa.loadu(ptr.add(half + o));
            let c = isa.loadu(cos.as_ptr().add(o));
            let s = isa.loadu(sin.as_ptr().add(o));
            let out0 = isa.sub(isa.mul(q0, c), isa.mul(q1, s));
            let out1 = isa.fmadd(q1, c, isa.mul(q0, s));
            isa.storeu(ptr.add(o), out0);
            isa.storeu(ptr.add(half + o), out1);
            o += lanes;
        }
        for d in o..half {
            let q0 = *ptr.add(d);
            let q1 = *ptr.add(half + d);
            let c = cos[d];
            let s = sin[d];
            *ptr.add(d) = q0 * c - q1 * s;
            *ptr.add(half + d) = q1 * c + q0 * s;
        }
    }
}

/// Rotate one RoPE pair block in place: `[q0, q1] -> [q0*cos - q1*sin, q1*cos + q0*sin]`.
pub fn apply_rope_row(row: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    assert_eq!(sin.len(), half, "RoPE cos/sin length mismatch");
    assert_eq!(row.len(), 2 * half, "RoPE row length mismatch");
    dispatch_float_isa!(isa => { unsafe { rope_row_impl(isa, row, cos, sin) } });
}

/// Re-order head-major `[heads, tokens, head_dim]` output into row-major `[tokens, heads, head_dim]`.
pub fn scatter_heads_row_major(
    head_major: &[f32],
    heads: usize,
    tokens: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    assert_eq!(
        head_major.len(),
        heads * tokens * head_dim,
        "head-major attention shape"
    );
    assert_eq!(
        out.len(),
        tokens * heads * head_dim,
        "attention output shape"
    );
    if heads == 0 || tokens == 0 || head_dim == 0 {
        return;
    }
    let q_dim = heads * head_dim;
    let scatter_row = |token: usize, row: &mut [f32]| {
        for head in 0..heads {
            let src_start = (head * tokens + token) * head_dim;
            row[head * head_dim..(head + 1) * head_dim]
                .copy_from_slice(&head_major[src_start..src_start + head_dim]);
        }
    };
    if crate::runtime::threads() > 1 && tokens * q_dim >= 131_072 && tokens >= 4 {
        crate::runtime::install(|| {
            out.par_chunks_mut(q_dim)
                .enumerate()
                .for_each(|(token, row)| scatter_row(token, row));
        });
    } else {
        for (token, row) in out.chunks_exact_mut(q_dim).enumerate() {
            scatter_row(token, row);
        }
    }
}

#[inline(always)]
unsafe fn sum_f32<I: FloatIsa>(isa: I, row: &[f32]) -> f32 {
    unsafe {
        let lanes = I::LANES;
        let chunks = row.len() / lanes;
        let ptr = row.as_ptr();
        let mut acc0 = isa.zero();
        let mut acc1 = isa.zero();
        let mut c = 0usize;
        while c + 2 <= chunks {
            acc0 = isa.add(acc0, isa.loadu(ptr.add(c * lanes)));
            acc1 = isa.add(acc1, isa.loadu(ptr.add((c + 1) * lanes)));
            c += 2;
        }
        if c < chunks {
            acc0 = isa.add(acc0, isa.loadu(ptr.add(c * lanes)));
        }
        let mut sum = isa.hsum(isa.add(acc0, acc1));
        for &v in &row[chunks * lanes..] {
            sum += v;
        }
        sum
    }
}

#[inline(always)]
unsafe fn sum_sq_f32<I: FloatIsa>(isa: I, row: &[f32]) -> f32 {
    unsafe { dot_impl(isa, row, row) }
}

/// PyTorch LayerNorm: biased variance, `(x - mean) / sqrt(var + eps) * weight + bias`.
pub fn layer_norm(
    x: &[f32],
    rows: usize,
    dim: usize,
    weight: &[f32],
    bias: &[f32],
    eps: f32,
    out: &mut [f32],
) {
    let _profile = crate::profile::scope(crate::profile::Phase::LayerNorm);
    assert_eq!(x.len(), rows * dim, "layer_norm input shape");
    assert_eq!(out.len(), rows * dim, "layer_norm output shape");
    assert_eq!(weight.len(), dim, "layer_norm weight shape");
    assert_eq!(bias.len(), dim, "layer_norm bias shape");
    if rows == 0 || dim == 0 {
        return;
    }
    let inv_dim = 1.0 / dim as f32;
    let run_rows = |x_sub: &[f32], out_sub: &mut [f32]| {
        dispatch_float_isa!(isa => {
            unsafe {
                let lanes = lanes_of(&isa);
                for (row, out_row) in x_sub.chunks_exact(dim).zip(out_sub.chunks_exact_mut(dim)) {
                    let mean = sum_f32(isa, row) * inv_dim;
                    let mean_v = isa.splat(mean);
                    let chunks = dim / lanes;
                    let rp = row.as_ptr();
                    let mut var_v0 = isa.zero();
                    let mut var_v1 = isa.zero();
                    let mut c = 0usize;
                    while c + 2 <= chunks {
                        let d0 = isa.sub(isa.loadu(rp.add(c * lanes)), mean_v);
                        let d1 = isa.sub(isa.loadu(rp.add((c + 1) * lanes)), mean_v);
                        var_v0 = isa.fmadd(d0, d0, var_v0);
                        var_v1 = isa.fmadd(d1, d1, var_v1);
                        c += 2;
                    }
                    if c < chunks {
                        let d0 = isa.sub(isa.loadu(rp.add(c * lanes)), mean_v);
                        var_v0 = isa.fmadd(d0, d0, var_v0);
                    }
                    let mut var = isa.hsum(isa.add(var_v0, var_v1));
                    for &v in &row[chunks * lanes..] {
                        let d = v - mean;
                        var += d * d;
                    }
                    let inv_std = 1.0 / (var * inv_dim + eps).sqrt();
                    let inv_std_v = isa.splat(inv_std);
                    let wp = weight.as_ptr();
                    let bp = bias.as_ptr();
                    let op = out_row.as_mut_ptr();
                    for c in 0..chunks {
                        let o = c * lanes;
                        let centered = isa.mul(isa.sub(isa.loadu(rp.add(o)), mean_v), inv_std_v);
                        isa.storeu(op.add(o), isa.fmadd(centered, isa.loadu(wp.add(o)), isa.loadu(bp.add(o))));
                    }
                    for i in chunks * lanes..dim {
                        out_row[i] = (row[i] - mean) * inv_std * weight[i] + bias[i];
                    }
                }
            }
        });
    };
    if crate::runtime::threads() > 1 && rows >= 8 && rows * dim >= 65_536 {
        let rows_per_chunk = rows.div_ceil(crate::runtime::threads()).max(1);
        crate::runtime::install(|| {
            x.par_chunks(rows_per_chunk * dim)
                .zip(out.par_chunks_mut(rows_per_chunk * dim))
                .for_each(|(xs, os)| run_rows(xs, os));
        });
    } else {
        run_rows(x, out);
    }
}

#[inline(always)]
const fn lanes_of<I: FloatIsa>(_: &I) -> usize {
    I::LANES
}

/// Widest [`FloatIsa`] vector, in lanes.
const MAX_LANES: usize = 16;

/// Replace every element of `values` with the lane function `f` of that element.
///
/// A result depends only on the element value and not on the element offset: the remainder that
/// does not fill a vector also runs through `f`, in a zero-padded vector. A caller can therefore
/// put several rows in one buffer, or split a buffer at any offset, without changing a result.
///
/// One loop evaluates `f` for the full vectors and for the padded remainder. The kernel then holds
/// one copy of `f`, which the compiler must inline into the `#[target_feature]` function.
#[inline(always)]
unsafe fn map_in_place<I: FloatIsa>(isa: I, values: &mut [f32], f: impl Fn(I::V) -> I::V) {
    const { assert!(I::LANES <= MAX_LANES) };
    unsafe {
        let lanes = I::LANES;
        let full = values.len() / lanes;
        let rest = values.len() - full * lanes;
        let mut pad = [0.0f32; MAX_LANES];
        pad[..rest].copy_from_slice(&values[full * lanes..]);
        let ptr = values.as_mut_ptr();
        let pad_ptr = pad.as_mut_ptr();
        for c in 0..full + usize::from(rest > 0) {
            let at = if c < full {
                ptr.add(c * lanes)
            } else {
                pad_ptr
            };
            isa.storeu(at, f(isa.loadu(at)));
        }
        values[full * lanes..].copy_from_slice(&pad[..rest]);
    }
}

#[inline(always)]
unsafe fn rms_scale_row<I: FloatIsa>(
    isa: I,
    src: &[f32],
    weight: Option<&[f32]>,
    inv_dim: f32,
    eps: f32,
    dst: &mut [f32],
) {
    unsafe {
        let lanes = I::LANES;
        let inv_scale = 1.0 / (sum_sq_f32(isa, src) * inv_dim + eps).sqrt();
        let sv = isa.splat(inv_scale);
        let chunks = src.len() / lanes;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        if let Some(w) = weight {
            let wp = w.as_ptr();
            for c in 0..chunks {
                let o = c * lanes;
                isa.storeu(
                    dp.add(o),
                    isa.mul(isa.mul(isa.loadu(sp.add(o)), sv), isa.loadu(wp.add(o))),
                );
            }
            for i in chunks * lanes..src.len() {
                *dp.add(i) = *sp.add(i) * inv_scale * *wp.add(i);
            }
        } else {
            for c in 0..chunks {
                let o = c * lanes;
                isa.storeu(dp.add(o), isa.mul(isa.loadu(sp.add(o)), sv));
            }
            for i in chunks * lanes..src.len() {
                *dp.add(i) = *sp.add(i) * inv_scale;
            }
        }
    }
}

/// RMSNorm: `x * (mean(x^2) + eps)^-0.5 * weight`, with `weight` optional (scale-free norm).
pub fn rms_norm(
    x: &[f32],
    rows: usize,
    dim: usize,
    weight: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
) {
    let _profile = crate::profile::scope(crate::profile::Phase::RmsNorm);
    assert_eq!(x.len(), rows * dim, "rms_norm input shape");
    assert_eq!(out.len(), rows * dim, "rms_norm output shape");
    if let Some(w) = weight {
        assert_eq!(w.len(), dim, "rms_norm weight shape");
    }
    if rows == 0 || dim == 0 {
        return;
    }
    let inv_dim = 1.0 / dim as f32;
    let run = |xs: &[f32], os: &mut [f32]| {
        dispatch_float_isa!(isa => {
            for (r, o) in xs.chunks_exact(dim).zip(os.chunks_exact_mut(dim)) {
                unsafe { rms_scale_row(isa, r, weight, inv_dim, eps, o); }
            }
        });
    };
    if crate::runtime::threads() > 1 && rows >= 8 && rows * dim >= 65_536 {
        let step = rows.div_ceil(crate::runtime::threads()).max(1) * dim;
        crate::runtime::install(|| {
            x.par_chunks(step)
                .zip(out.par_chunks_mut(step))
                .for_each(|(xs, os)| run(xs, os));
        });
    } else {
        run(x, out);
    }
}

/// In-place RMSNorm matching [`rms_norm`].
pub fn rms_norm_in_place(x: &mut [f32], rows: usize, dim: usize, weight: Option<&[f32]>, eps: f32) {
    let _profile = crate::profile::scope(crate::profile::Phase::RmsNorm);
    assert_eq!(x.len(), rows * dim, "rms_norm input shape");
    if let Some(w) = weight {
        assert_eq!(w.len(), dim, "rms_norm weight shape");
    }
    if rows == 0 || dim == 0 {
        return;
    }
    let inv_dim = 1.0 / dim as f32;
    let run = |xs: &mut [f32]| {
        dispatch_float_isa!(isa => {
            let lanes = lanes_of(&isa);
            for row in xs.chunks_exact_mut(dim) {
                unsafe {
                    let inv_scale = 1.0 / (sum_sq_f32(isa, row) * inv_dim + eps).sqrt();
                    let sv = isa.splat(inv_scale);
                    let chunks = dim / lanes;
                    let rp = row.as_mut_ptr();
                    if let Some(w) = weight {
                        let wp = w.as_ptr();
                        for c in 0..chunks {
                            let o = c * lanes;
                            isa.storeu(rp.add(o), isa.mul(isa.mul(isa.loadu(rp.add(o)), sv), isa.loadu(wp.add(o))));
                        }
                        for i in chunks * lanes..dim {
                            *rp.add(i) = *rp.add(i) * inv_scale * *wp.add(i);
                        }
                    } else {
                        for c in 0..chunks {
                            let o = c * lanes;
                            isa.storeu(rp.add(o), isa.mul(isa.loadu(rp.add(o)), sv));
                        }
                        for i in chunks * lanes..dim {
                            *rp.add(i) *= inv_scale;
                        }
                    }
                }
            }
        });
    };
    if crate::runtime::threads() > 1 && rows >= 8 && rows * dim >= 65_536 {
        let step = rows.div_ceil(crate::runtime::threads()).max(1) * dim;
        crate::runtime::install(|| {
            x.par_chunks_mut(step).for_each(run);
        });
    } else {
        run(x);
    }
}

/// Fuse RMSNorm with a scaled residual update: `residual = (residual + rms_norm(src)) * scale`.
pub fn rms_norm_add_scaled_into(
    src: &[f32],
    rows: usize,
    dim: usize,
    weight: Option<&[f32]>,
    eps: f32,
    residual: &mut [f32],
    scale: f32,
) {
    let _profile = crate::profile::scope(crate::profile::Phase::Residual);
    assert_eq!(src.len(), rows * dim, "rms_norm_add source shape");
    assert_eq!(residual.len(), rows * dim, "rms_norm_add residual shape");
    if let Some(w) = weight {
        assert_eq!(w.len(), dim, "rms_norm_add weight shape");
    }
    if rows == 0 || dim == 0 {
        return;
    }
    let inv_dim = 1.0 / dim as f32;
    let run = |ss: &[f32], rs: &mut [f32]| {
        dispatch_float_isa!(isa => {
            let lanes = lanes_of(&isa);
            let scale_v = unsafe { isa.splat(scale) };
            for (s_row, r_row) in ss.chunks_exact(dim).zip(rs.chunks_exact_mut(dim)) {
                unsafe {
                    let inv_scale = 1.0 / (sum_sq_f32(isa, s_row) * inv_dim + eps).sqrt();
                    let sv = isa.splat(inv_scale);
                    let chunks = dim / lanes;
                    let sp = s_row.as_ptr();
                    let rp = r_row.as_mut_ptr();
                    if let Some(w) = weight {
                        let wp = w.as_ptr();
                        for c in 0..chunks {
                            let o = c * lanes;
                            let normed = isa.mul(isa.mul(isa.loadu(sp.add(o)), sv), isa.loadu(wp.add(o)));
                            let sum = isa.add(isa.loadu(rp.add(o)), normed);
                            isa.storeu(rp.add(o), if scale == 1.0 { sum } else { isa.mul(sum, scale_v) });
                        }
                        for i in chunks * lanes..dim {
                            *rp.add(i) = (*rp.add(i) + *sp.add(i) * inv_scale * *wp.add(i)) * scale;
                        }
                    } else {
                        for c in 0..chunks {
                            let o = c * lanes;
                            let sum = isa.fmadd(isa.loadu(sp.add(o)), sv, isa.loadu(rp.add(o)));
                            isa.storeu(rp.add(o), if scale == 1.0 { sum } else { isa.mul(sum, scale_v) });
                        }
                        for i in chunks * lanes..dim {
                            *rp.add(i) = (*rp.add(i) + *sp.add(i) * inv_scale) * scale;
                        }
                    }
                }
            }
        });
    };
    if crate::runtime::threads() > 1 && rows >= 8 && rows * dim >= 65_536 {
        let step = rows.div_ceil(crate::runtime::threads()).max(1) * dim;
        crate::runtime::install(|| {
            src.par_chunks(step)
                .zip(residual.par_chunks_mut(step))
                .for_each(|(ss, rs)| run(ss, rs));
        });
    } else {
        run(src, residual);
    }
}

/// Fuse RMSNorm with a residual update: `residual += rms_norm(src)`.
pub fn rms_norm_add_into(
    src: &[f32],
    rows: usize,
    dim: usize,
    weight: Option<&[f32]>,
    eps: f32,
    residual: &mut [f32],
) {
    rms_norm_add_scaled_into(src, rows, dim, weight, eps, residual, 1.0);
}

/// `F.gelu(..., approximate="tanh")` in place.
pub fn gelu_tanh_in_place(values: &mut [f32]) {
    let _profile = crate::profile::scope(crate::profile::Phase::Gelu);
    let run_chunk = |chunk: &mut [f32]| {
        dispatch_float_isa!(isa => {
            unsafe { map_in_place(isa, chunk, |x| isa.gelu(x)) }
        });
    };
    const CHUNK: usize = 8192;
    if crate::runtime::threads() > 1 && values.len() >= 262_144 {
        crate::runtime::install(|| {
            values.par_chunks_mut(CHUNK).for_each(run_chunk);
        });
    } else {
        run_chunk(values);
    }
}

/// Exact `nn.GELU()` (`0.5 * x * (1 + erf(x / sqrt(2)))`) in place.
pub fn gelu_exact_in_place(values: &mut [f32]) {
    let _profile = crate::profile::scope(crate::profile::Phase::Gelu);
    let run_chunk = |chunk: &mut [f32]| {
        dispatch_float_isa!(isa => {
            unsafe { map_in_place(isa, chunk, |x| isa.gelu_exact(x)) }
        });
    };
    const CHUNK: usize = 8192;
    if crate::runtime::threads() > 1 && values.len() >= 262_144 {
        crate::runtime::install(|| {
            values.par_chunks_mut(CHUNK).for_each(run_chunk);
        });
    } else {
        run_chunk(values);
    }
}

/// `1 / (1 + exp(-x))` in place.
pub fn sigmoid_in_place(values: &mut [f32]) {
    dispatch_float_isa!(isa => {
        unsafe {
            let zero = isa.zero();
            let one = isa.splat(1.0);
            map_in_place(isa, values, |x| {
                isa.div(one, isa.add(one, isa.fast_exp(isa.sub(zero, x))))
            });
        }
    });
}

/// Fused `gate[i] = gelu(gate[i]) * up[i]` pass.
pub fn gelu_mul_in_place(gate: &mut [f32], up: &[f32]) {
    let _profile = crate::profile::scope(crate::profile::Phase::Gelu);
    assert_eq!(gate.len(), up.len(), "gelu_mul shape mismatch");
    let run_chunk = |g_chunk: &mut [f32], u_chunk: &[f32]| {
        dispatch_float_isa!(isa => {
            unsafe {
                // Same rule as `map_in_place`: the remainder runs in zero-padded vectors, in the
                // loop that also runs the full vectors.
                let lanes = lanes_of(&isa);
                let full = g_chunk.len() / lanes;
                let rest = g_chunk.len() - full * lanes;
                let mut g_pad = [0.0f32; MAX_LANES];
                let mut u_pad = [0.0f32; MAX_LANES];
                g_pad[..rest].copy_from_slice(&g_chunk[full * lanes..]);
                u_pad[..rest].copy_from_slice(&u_chunk[full * lanes..]);
                let gp = g_chunk.as_mut_ptr();
                let up_ptr = u_chunk.as_ptr();
                for c in 0..full + usize::from(rest > 0) {
                    let (g_at, u_at) = if c < full {
                        (gp.add(c * lanes), up_ptr.add(c * lanes))
                    } else {
                        (g_pad.as_mut_ptr(), u_pad.as_ptr())
                    };
                    isa.storeu(g_at, isa.mul(isa.gelu(isa.loadu(g_at)), isa.loadu(u_at)));
                }
                g_chunk[full * lanes..].copy_from_slice(&g_pad[..rest]);
            }
        });
    };
    const CHUNK: usize = 8192;
    if crate::runtime::threads() > 1 && gate.len() >= 262_144 {
        crate::runtime::install(|| {
            gate.par_chunks_mut(CHUNK)
                .zip(up.par_chunks(CHUNK))
                .for_each(|(g, u)| run_chunk(g, u));
        });
    } else {
        run_chunk(gate, up);
    }
}

/// Per-row maxima for a row-major `[rows, cols]` block.
pub fn row_maxes(values: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    assert_eq!(values.len(), rows * cols, "row maxima shape");
    assert!(out.len() >= rows, "row maxima output");
    if rows == 0 || cols == 0 {
        out[..rows].fill(f32::NEG_INFINITY);
        return;
    }
    dispatch_float_isa!(isa => {
        unsafe {
            let lanes = lanes_of(&isa);
            let chunks = cols / lanes;
            for qi in 0..rows {
                let row = &values[qi * cols..(qi + 1) * cols];
                let mut best = isa.splat(f32::NEG_INFINITY);
                for c in 0..chunks {
                    best = isa.max(best, isa.loadu(row.as_ptr().add(c * lanes)));
                }
                let mut max_val = isa.hmax(best);
                for &v in &row[chunks * lanes..] {
                    max_val = max_val.max(v);
                }
                out[qi] = max_val;
            }
        }
    });
}

/// Vectorized `exp(x - shift)` and row sums for online softmax (`-inf` -> `0.0`).
pub fn exp_rows_in_place(
    values: &mut [f32],
    rows: usize,
    cols: usize,
    shifts: &[f32],
    active: &[bool],
    sums: &mut [f32],
) {
    assert_eq!(values.len(), rows * cols, "exp rows shape");
    assert!(shifts.len() >= rows && active.len() >= rows && sums.len() >= rows);
    if rows == 0 || cols == 0 {
        sums[..rows].fill(0.0);
        return;
    }
    dispatch_float_isa!(isa => {
        unsafe {
            let lanes = lanes_of(&isa);
            let neg_inf = isa.splat(f32::NEG_INFINITY);
            let sentinel = isa.splat(-1.0e30);
            let zero = isa.zero();
            let chunks = cols / lanes;
            for qi in 0..rows {
                let row = &mut values[qi * cols..(qi + 1) * cols];
                if !active[qi] {
                    row.fill(0.0);
                    sums[qi] = 0.0;
                    continue;
                }
                let shift_s = shifts[qi];
                let shift_v = isa.splat(shift_s);
                let ptr = row.as_mut_ptr();
                let mut sum_v = zero;
                for c in 0..chunks {
                    let o = c * lanes;
                    let x = isa.loadu(ptr.add(o));
                    let is_masked = isa.cmp_eq(x, neg_inf);
                    let e = isa.blend(
                        is_masked,
                        isa.fast_exp(isa.sub(isa.blend(is_masked, x, sentinel), shift_v)),
                        zero,
                    );
                    isa.storeu(ptr.add(o), e);
                    sum_v = isa.add(sum_v, e);
                }
                let mut sum = isa.hsum(sum_v);
                for v in &mut row[chunks * lanes..] {
                    if *v == f32::NEG_INFINITY {
                        *v = 0.0;
                    } else {
                        *v = (*v - shift_s).exp();
                        sum += *v;
                    }
                }
                sums[qi] = sum;
            }
        }
    });
}

/// L2-normalize each row of length `dim` in place.
pub fn l2_normalize_rows(values: &mut [f32], dim: usize) {
    assert_eq!(values.len() % dim, 0, "normalization row width");
    let process_row = |row: &mut [f32]| {
        let norm_sq = dot(row, row);
        let inv = 1.0 / norm_sq.sqrt();
        dispatch_float_isa!(isa => {
            unsafe {
                let lanes = lanes_of(&isa);
                let iv = isa.splat(inv);
                let chunks = row.len() / lanes;
                let ptr = row.as_mut_ptr();
                for c in 0..chunks {
                    let o = c * lanes;
                    isa.storeu(ptr.add(o), isa.mul(isa.loadu(ptr.add(o)), iv));
                }
                for v in &mut row[chunks * lanes..] {
                    *v *= inv;
                }
            }
        });
    };
    if crate::runtime::threads() > 1 && values.len() >= 262_144 {
        crate::runtime::install(|| {
            values.par_chunks_mut(dim).for_each(process_row);
        });
    } else {
        for row in values.chunks_exact_mut(dim) {
            process_row(row);
        }
    }
}

/// Take the first `out_dim` columns of each `full_dim`-wide row and L2-normalize them (MRL truncation).
pub fn l2_normalize_prefix_rows(values: &[f32], full_dim: usize, out_dim: usize) -> Vec<f32> {
    assert!(
        out_dim > 0 && out_dim <= full_dim,
        "invalid truncated dimension"
    );
    assert_eq!(values.len() % full_dim, 0, "normalization row width");
    let rows = values.len() / full_dim;
    let mut out = vec![0.0f32; rows * out_dim];
    for (src, dst) in values
        .chunks_exact(full_dim)
        .zip(out.chunks_exact_mut(out_dim))
    {
        dst.copy_from_slice(&src[..out_dim]);
    }
    l2_normalize_rows(&mut out, out_dim);
    out
}

/// Clamp `values` to `[min_val, max_val]` in place using SIMD `min`/`max`.
pub fn clamp_in_place(values: &mut [f32], min_val: f32, max_val: f32) {
    if values.is_empty() || (min_val <= f32::NEG_INFINITY && max_val >= f32::INFINITY) {
        return;
    }
    let run_chunk = |chunk: &mut [f32]| {
        dispatch_float_isa!(isa => {
            unsafe {
                let lanes = lanes_of(&isa);
                let lo = isa.splat(min_val);
                let hi = isa.splat(max_val);
                let ptr = chunk.as_mut_ptr();
                let mut o = 0usize;
                while o + lanes <= chunk.len() {
                    let v = isa.min(isa.max(isa.loadu(ptr.add(o)), lo), hi);
                    isa.storeu(ptr.add(o), v);
                    o += lanes;
                }
                for v in &mut chunk[o..] {
                    *v = v.clamp(min_val, max_val);
                }
            }
        });
    };
    const CHUNK: usize = 8192;
    if crate::runtime::threads() > 1 && values.len() >= 262_144 {
        crate::runtime::install(|| {
            values.par_chunks_mut(CHUNK).for_each(run_chunk);
        });
    } else {
        run_chunk(values);
    }
}

/// Clamp `src` into `dst` (`dst[i] = src[i].clamp(min_val, max_val)`).
pub fn clamp_into(src: &[f32], min_val: f32, max_val: f32, dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len(), "clamp_into shape mismatch");
    if src.is_empty() {
        return;
    }
    if min_val <= f32::NEG_INFINITY && max_val >= f32::INFINITY {
        dst.copy_from_slice(src);
        return;
    }
    let run_chunk = |s_chunk: &[f32], d_chunk: &mut [f32]| {
        dispatch_float_isa!(isa => {
            unsafe {
                let lanes = lanes_of(&isa);
                let lo = isa.splat(min_val);
                let hi = isa.splat(max_val);
                let sp = s_chunk.as_ptr();
                let dp = d_chunk.as_mut_ptr();
                let mut o = 0usize;
                while o + lanes <= s_chunk.len() {
                    let v = isa.min(isa.max(isa.loadu(sp.add(o)), lo), hi);
                    isa.storeu(dp.add(o), v);
                    o += lanes;
                }
                for i in o..s_chunk.len() {
                    d_chunk[i] = s_chunk[i].clamp(min_val, max_val);
                }
            }
        });
    };
    const CHUNK: usize = 8192;
    if crate::runtime::threads() > 1 && src.len() >= 262_144 {
        crate::runtime::install(|| {
            src.par_chunks(CHUNK)
                .zip(dst.par_chunks_mut(CHUNK))
                .for_each(|(s, d)| run_chunk(s, d));
        });
    } else {
        run_chunk(src, dst);
    }
}

/// `F.silu(x) = x / (1 + exp(-x))` in place.
pub fn silu_in_place(values: &mut [f32]) {
    if values.is_empty() {
        return;
    }
    let run_chunk = |chunk: &mut [f32]| {
        dispatch_float_isa!(isa => {
            unsafe {
                let zero = isa.zero();
                let one = isa.splat(1.0);
                map_in_place(isa, chunk, |x| {
                    isa.div(x, isa.add(one, isa.fast_exp(isa.sub(zero, x))))
                });
            }
        });
    };
    const CHUNK: usize = 8192;
    if crate::runtime::threads() > 1 && values.len() >= 262_144 {
        crate::runtime::install(|| {
            values.par_chunks_mut(CHUNK).for_each(run_chunk);
        });
    } else {
        run_chunk(values);
    }
}

/// `F.glu(src, dim=-1)`: for each row of width `2 * half_dim`, `dst[d] = src[d] * sigmoid(src[half_dim + d])`.
pub fn glu_rows(src: &[f32], rows: usize, half_dim: usize, dst: &mut [f32]) {
    assert_eq!(src.len(), rows * 2 * half_dim, "glu_rows src shape");
    assert_eq!(dst.len(), rows * half_dim, "glu_rows dst shape");
    if rows == 0 || half_dim == 0 {
        return;
    }
    let full_dim = 2 * half_dim;
    let run_rows = |s_sub: &[f32], d_sub: &mut [f32]| {
        dispatch_float_isa!(isa => {
            unsafe {
                let lanes = lanes_of(&isa);
                let zero = isa.zero();
                let one = isa.splat(1.0);
                for (s_row, d_row) in s_sub.chunks_exact(full_dim).zip(d_sub.chunks_exact_mut(half_dim)) {
                    let ap = s_row.as_ptr();
                    let bp = s_row.as_ptr().add(half_dim);
                    let dp = d_row.as_mut_ptr();
                    let mut o = 0usize;
                    while o + lanes <= half_dim {
                        let a = isa.loadu(ap.add(o));
                        let b = isa.loadu(bp.add(o));
                        let denom = isa.add(one, isa.fast_exp(isa.sub(zero, b)));
                        isa.storeu(dp.add(o), isa.div(a, denom));
                        o += lanes;
                    }
                    for i in o..half_dim {
                        d_row[i] = s_row[i] / (1.0 + (-s_row[half_dim + i]).exp());
                    }
                }
            }
        });
    };
    if crate::runtime::threads() > 1 && rows >= 8 && rows * half_dim >= 65_536 {
        let r_chunk = rows.div_ceil(crate::runtime::threads()).max(1);
        crate::runtime::install(|| {
            src.par_chunks(r_chunk * full_dim)
                .zip(dst.par_chunks_mut(r_chunk * half_dim))
                .for_each(|(s, d)| run_rows(s, d));
        });
    } else {
        run_rows(src, dst);
    }
}

/// Bias-free PyTorch LayerNorm followed by ReLU in place: `max(0, (x - mean) / sqrt(var + eps) * weight)`.
pub fn layer_norm_no_bias_relu_in_place(
    x: &mut [f32],
    rows: usize,
    dim: usize,
    weight: &[f32],
    eps: f32,
) {
    let _profile = crate::profile::scope(crate::profile::Phase::LayerNorm);
    assert_eq!(x.len(), rows * dim, "layer_norm_no_bias input shape");
    assert_eq!(weight.len(), dim, "layer_norm_no_bias weight shape");
    if rows == 0 || dim == 0 {
        return;
    }
    let inv_dim = 1.0 / dim as f32;
    let run_rows = |x_sub: &mut [f32]| {
        dispatch_float_isa!(isa => {
            unsafe {
                let lanes = lanes_of(&isa);
                let zero = isa.zero();
                let chunks = dim / lanes;
                let wp = weight.as_ptr();
                for row in x_sub.chunks_exact_mut(dim) {
                    let mean = sum_f32(isa, row) * inv_dim;
                    let mean_v = isa.splat(mean);
                    let rp = row.as_mut_ptr();
                    let mut var_v0 = zero;
                    let mut var_v1 = zero;
                    let mut c = 0usize;
                    while c + 2 <= chunks {
                        let d0 = isa.sub(isa.loadu(rp.add(c * lanes)), mean_v);
                        let d1 = isa.sub(isa.loadu(rp.add((c + 1) * lanes)), mean_v);
                        var_v0 = isa.fmadd(d0, d0, var_v0);
                        var_v1 = isa.fmadd(d1, d1, var_v1);
                        c += 2;
                    }
                    if c < chunks {
                        let d0 = isa.sub(isa.loadu(rp.add(c * lanes)), mean_v);
                        var_v0 = isa.fmadd(d0, d0, var_v0);
                    }
                    let mut var = isa.hsum(isa.add(var_v0, var_v1));
                    for &v in &row[chunks * lanes..] {
                        let d = v - mean;
                        var += d * d;
                    }
                    let inv_std = 1.0 / (var * inv_dim + eps).sqrt();
                    let inv_std_v = isa.splat(inv_std);
                    for c in 0..chunks {
                        let o = c * lanes;
                        let normed = isa.mul(isa.mul(isa.sub(isa.loadu(rp.add(o)), mean_v), inv_std_v), isa.loadu(wp.add(o)));
                        isa.storeu(rp.add(o), isa.max(normed, zero));
                    }
                    for i in chunks * lanes..dim {
                        row[i] = ((row[i] - mean) * inv_std * weight[i]).max(0.0);
                    }
                }
            }
        });
    };
    if crate::runtime::threads() > 1 && rows >= 8 && rows * dim >= 65_536 {
        let rows_per_chunk = rows.div_ceil(crate::runtime::threads()).max(1);
        crate::runtime::install(|| {
            x.par_chunks_mut(rows_per_chunk * dim).for_each(run_rows);
        });
    } else {
        run_rows(x);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Kernel = fn(&mut [f32]);

    /// A row must get the same bits alone and at any place in a batch buffer, also for a row
    /// width that is not a multiple of a vector width (the tagger has 30,877 classes).
    #[test]
    fn activation_results_do_not_depend_on_the_element_offset() {
        let width = 13usize;
        // Deterministic values in [-12, 12).
        let mut state = 0x2545_f491u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32 * 24.0 - 12.0
        };
        let rows: Vec<Vec<f32>> = (0..256)
            .map(|_| (0..width).map(|_| next()).collect())
            .collect();
        let gelu_mul: Kernel = |values| {
            let up: Vec<f32> = values.iter().map(|x| 0.5 * x - 1.25).collect();
            gelu_mul_in_place(values, &up);
        };
        let kernels: [(&str, Kernel); 5] = [
            ("sigmoid", sigmoid_in_place),
            ("silu", silu_in_place),
            ("gelu_tanh", gelu_tanh_in_place),
            ("gelu_exact", gelu_exact_in_place),
            ("gelu_mul", gelu_mul),
        ];
        crate::simd::for_each_host_isa(|isa| {
            let mut dependent = Vec::new();
            for (name, kernel) in kernels {
                let same = rows.iter().all(|row| {
                    let mut alone = row.clone();
                    kernel(&mut alone);
                    [2usize, 3, 5].iter().all(|&count| {
                        let mut batch = row.repeat(count);
                        kernel(&mut batch);
                        batch.chunks_exact(width).all(|got| {
                            got.iter()
                                .zip(&alone)
                                .all(|(a, b)| a.to_bits() == b.to_bits())
                        })
                    })
                });
                if !same {
                    dependent.push(name);
                }
            }
            assert!(
                dependent.is_empty(),
                "isa={}: results of {dependent:?} depend on the element offset",
                isa.as_str()
            );
        });
    }
}
