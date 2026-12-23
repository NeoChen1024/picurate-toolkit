//! FP32 kernels shared by the model forwards.
//!
//! Inputs are row-major `[rows, in_dim]`; linear layers use packed AVX2/FMA panels and can split
//! output rows across the process worker pool. The model forwards keep the same contracts.

use rayon::prelude::*;
use std::cell::RefCell;

thread_local! {
    static PACKED_WEIGHT: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static PACKED_ACTIVATION: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static QUANT_WORKSPACE: RefCell<QuantWorkspace> = RefCell::new(QuantWorkspace::default());
    static ATTENTION_WORKSPACE: RefCell<AttentionWorkspace> = RefCell::new(AttentionWorkspace::default());
    static PACK_MEAN_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

#[derive(Default)]
struct QuantWorkspace {
    q_x: Vec<u8>,
    scale_a: Vec<f32>,
}

impl QuantWorkspace {
    fn resize(&mut self, rows: usize, in_dim: usize) {
        let padded_rows = rows.div_ceil(6) * 6;
        let q_len = padded_rows * in_dim;
        if self.q_x.len() < q_len {
            self.q_x.resize(q_len, 0);
        } else {
            self.q_x.truncate(q_len);
        }
        self.q_x[rows * in_dim..].fill(0);
        if self.scale_a.len() < padded_rows {
            self.scale_a.resize(padded_rows, 0.0);
        } else {
            self.scale_a.truncate(padded_rows);
        }
        self.scale_a[rows..].fill(0.0);
    }
}

/// Per-worker scratch for INT8 QK attention.
#[derive(Default)]
pub struct Int8AttentionScratch {
    q_i8: Vec<i8>,
    q_scales: Vec<f32>,
    q_sums: Vec<i32>,
    k_packed: Vec<u8>,
    k_scales: Vec<f32>,
    k_mean: Vec<f32>,
    p_u8: Vec<u8>,
    p_scales: Vec<f32>,
}

/// Per-worker scratch for packed attention and online softmax.
#[derive(Default)]
pub struct AttentionWorkspace {
    pub scratch: Vec<f32>,
    pub packed_keys: Vec<f32>,
    pub packed_values: Vec<f32>,
    pub packed_keys_u8: Vec<u8>,
    pub packed_key_scales: Vec<f32>,
    pub packed_values_i8: Vec<i8>,
    pub packed_value_scales: Vec<f32>,
    pub int8: Int8AttentionScratch,
}

/// Run `f` with the current worker's reusable attention scratch buffers.
pub fn with_attention_workspace<R>(f: impl FnOnce(&mut AttentionWorkspace) -> R) -> R {
    ATTENTION_WORKSPACE.with(|cell| f(&mut cell.borrow_mut()))
}

const PACKED_GEMM_MIN_ROWS: usize = 128;

/// Packed per-head key buffer for prepacked INT8 QK attention.
#[derive(Clone, Copy)]
pub struct Int8PackedKeys<'a> {
    pub data: &'a [u8],
    pub scales: &'a [f32],
    pub panels: usize,
}

/// Packed per-head V panels for INT8 PV attention.
#[derive(Clone, Copy)]
pub struct Int8PackedValues<'a> {
    pub data: &'a [i8],
    pub scales: &'a [f32],
    pub padded_head_dim: usize,
    pub blocks: usize,
}

/// Key representation supplied to [`attention_online_packed`].
#[derive(Clone, Copy)]
pub enum PrepackedKeys<'a> {
    Fp32 { data: &'a [f32], stride: usize },
    Int8(Int8PackedKeys<'a>),
}

/// W8A8 INT8 linear weight in AVX512 VNNI panel layout.
#[derive(Clone, Copy)]
pub struct Int8LinearWeight<'a> {
    pub packed: &'a [i8],
    pub scales: &'a [f32],
    pub colsums: &'a [f32],
    pub smooth_inv: &'a [f32],
    pub out_dim: usize,
    pub in_dim: usize,
}

/// Linear weight slice and its physical layout in blob memory.
#[derive(Clone, Copy)]
pub enum LinearWeight<'a> {
    RowMajor(&'a [f32]),
    PackedPanels16(&'a [f32]),
    Int8Vnni(Int8LinearWeight<'a>),
}

#[derive(Clone, Copy)]
struct Int8Part {
    out_dim: usize,
    packed_ptr: usize,
    scale_ptr: usize,
    colsum_ptr: usize,
    bias_ptr: usize,
    out_ptr: usize,
}

#[derive(Clone, Copy)]
struct Int8PanelRef {
    spec_index: usize,
    panel: usize,
}

/// Whether the current CPU and build support the AVX512 VNNI INT8 path.
pub fn avx512_vnni_supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// One projection of a fused linear call: `out = x @ weight^T + bias`.
pub struct LinearPart<'a> {
    pub out_dim: usize,
    pub weight: LinearWeight<'a>,
    pub bias: Option<&'a [f32]>,
    pub out: &'a mut [f32],
}

#[derive(Clone, Copy)]
struct FusedPackedPart {
    out_dim: usize,
    weight_ptr: usize,
    bias_ptr: usize,
    out_ptr: usize,
}

/// Pack `weight[out_dim, in_dim]` into `[out_dim / 16][in_dim][16]` panels for `micro_6x16`.
pub(crate) fn pack_weight_panels(
    weight: &[f32],
    out_dim: usize,
    in_dim: usize,
    packed: &mut [f32],
) {
    const NR: usize = 16;
    assert_eq!(
        out_dim % NR,
        0,
        "packed GEMM output must be a multiple of 16"
    );
    assert_eq!(weight.len(), out_dim * in_dim, "pack weight source");
    assert_eq!(packed.len(), out_dim * in_dim, "pack weight destination");
    for panel in 0..out_dim / NR {
        let base_n = panel * NR;
        let dst = &mut packed[panel * in_dim * NR..(panel + 1) * in_dim * NR];
        for k in 0..in_dim {
            let dst_row = &mut dst[k * NR..(k + 1) * NR];
            for col in 0..NR {
                dst_row[col] = weight[(base_n + col) * in_dim + k];
            }
        }
    }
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
    if crate::runtime::threads() > 1 && tokens * q_dim >= 262_144 && tokens >= 4 {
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

/// `dst += src`, elementwise. Large vectors are split across the process worker pool.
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

/// `out = x @ weight^T + bias`, with `x` `[rows, in_dim]`, `weight` `[out_dim, in_dim]`.
pub fn linear(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    weight: LinearWeight<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    if let LinearWeight::Int8Vnni(int8) = weight {
        assert_eq!(x.len(), rows * in_dim, "linear x shape");
        assert_eq!(int8.in_dim, in_dim, "INT8 linear input shape");
        assert_eq!(int8.out_dim, out_dim, "INT8 linear output shape");
        assert_eq!(
            int8.packed.len(),
            out_dim * in_dim,
            "INT8 packed weight shape"
        );
        assert_eq!(int8.scales.len(), out_dim, "INT8 weight scale shape");
        assert_eq!(int8.colsums.len(), out_dim, "INT8 colsum shape");
        assert_eq!(int8.smooth_inv.len(), in_dim, "INT8 smooth shape");
        assert_eq!(out.len(), rows * out_dim, "linear output shape");
        if let Some(bias) = bias {
            assert_eq!(bias.len(), out_dim, "linear bias shape");
        }
        if in_dim == 0 || out_dim == 0 || rows == 0 {
            return;
        }
        linear_int8_vnni(x, rows, in_dim, out_dim, int8, bias, out);
        return;
    }
    let (weight, packed_layout) = match weight {
        LinearWeight::RowMajor(data) => (data, false),
        LinearWeight::PackedPanels16(data) => (data, true),
        LinearWeight::Int8Vnni(_) => unreachable!("handled above"),
    };
    assert_eq!(x.len(), rows * in_dim, "linear x shape");
    assert_eq!(weight.len(), out_dim * in_dim, "linear weight shape");
    assert_eq!(out.len(), rows * out_dim, "linear output shape");
    if let Some(bias) = bias {
        assert_eq!(bias.len(), out_dim, "linear bias shape");
    }
    if in_dim == 0 || out_dim == 0 || rows == 0 {
        return;
    }
    if packed_layout {
        assert_eq!(
            out_dim % 16,
            0,
            "packed linear output must be a multiple of 16"
        );
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                let _profile = crate::profile::scope(crate::profile::Phase::Linear);
                let threads = crate::runtime::threads();
                let work = rows.saturating_mul(in_dim).saturating_mul(out_dim);
                if threads > 1 && rows >= 12 && work >= 8_000_000 {
                    const MR: usize = 6;
                    let groups = rows.div_ceil(MR);
                    let chunk_groups = groups.div_ceil(threads);
                    let chunk_count = groups.div_ceil(chunk_groups);
                    let xp = x.as_ptr() as usize;
                    let op = out.as_mut_ptr() as usize;
                    crate::runtime::install(move || {
                        (0..chunk_count).into_par_iter().for_each(|chunk| {
                            let start_group = chunk * chunk_groups;
                            let end_group = ((chunk + 1) * chunk_groups).min(groups);
                            if start_group >= end_group {
                                return;
                            }
                            let start_row = start_group * MR;
                            let end_row = (end_group * MR).min(rows);
                            let chunk_rows = end_row - start_row;
                            if chunk_rows == 0 {
                                return;
                            }
                            unsafe {
                                let x_chunk = std::slice::from_raw_parts(
                                    (xp as *const f32).add(start_row * in_dim),
                                    chunk_rows * in_dim,
                                );
                                let out_chunk = std::slice::from_raw_parts_mut(
                                    (op as *mut f32).add(start_row * out_dim),
                                    chunk_rows * out_dim,
                                );
                                PACKED_ACTIVATION.with(|activation_cell| {
                                    let mut packed_activation = activation_cell.borrow_mut();
                                    linear_packed_avx2(
                                        x_chunk,
                                        chunk_rows,
                                        in_dim,
                                        out_dim,
                                        weight,
                                        &mut packed_activation,
                                        bias,
                                        out_chunk,
                                    );
                                });
                            }
                        });
                    });
                } else {
                    PACKED_ACTIVATION.with(|activation_cell| {
                        let mut packed_activation = activation_cell.borrow_mut();
                        unsafe {
                            linear_packed_avx2(
                                x,
                                rows,
                                in_dim,
                                out_dim,
                                weight,
                                &mut packed_activation,
                                bias,
                                out,
                            );
                        }
                    });
                }
                return;
            }
        }
        let _profile = crate::profile::scope(crate::profile::Phase::Linear);
        linear_packed_scalar(x, rows, in_dim, out_dim, weight, bias, out);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: feature detection above guarantees AVX2+FMA and the shape assertions above checked bounds.
            if rows >= PACKED_GEMM_MIN_ROWS && out_dim % 16 == 0 {
                let full_rows = rows - rows % 6;
                PACKED_WEIGHT.with(|cell| {
                    let mut packed = cell.borrow_mut();
                    {
                        let _pack_profile =
                            crate::profile::scope(crate::profile::Phase::LinearPack);
                        packed.resize(out_dim * in_dim, 0.0);
                        pack_weight_panels(weight, out_dim, in_dim, &mut packed);
                    }
                    PACKED_ACTIVATION.with(|activation_cell| {
                        let mut packed_activation = activation_cell.borrow_mut();
                        let _profile = crate::profile::scope(crate::profile::Phase::Linear);
                        unsafe {
                            linear_packed_avx2(
                                &x[..full_rows * in_dim],
                                full_rows,
                                in_dim,
                                out_dim,
                                &packed,
                                &mut packed_activation,
                                bias,
                                &mut out[..full_rows * out_dim],
                            );
                        }
                    });
                });
                if full_rows < rows {
                    let _profile = crate::profile::scope(crate::profile::Phase::Linear);
                    unsafe {
                        linear_avx2(
                            &x[full_rows * in_dim..],
                            rows - full_rows,
                            in_dim,
                            out_dim,
                            weight,
                            bias,
                            &mut out[full_rows * out_dim..],
                        );
                    }
                }
            } else {
                let _profile = crate::profile::scope(crate::profile::Phase::Linear);
                unsafe {
                    linear_avx2(x, rows, in_dim, out_dim, weight, bias, out);
                }
            }
            return;
        }
    }
    let _profile = crate::profile::scope(crate::profile::Phase::Linear);
    linear_scalar(x, rows, in_dim, out_dim, weight, bias, out);
}

/// Evaluate several independent projections from one input in a single call.
///
/// Packed weights share one activation panel packing and one worker dispatch. Row-major weights
/// (mmap mode) fall back to [`linear`] per part so CLI/golden behavior remains unchanged.
pub fn linear_fused<'a>(x: &[f32], rows: usize, in_dim: usize, parts: &mut [LinearPart<'a>]) {
    assert_eq!(x.len(), rows * in_dim, "fused linear x shape");
    for part in parts.iter() {
        let weight_len = match part.weight {
            LinearWeight::RowMajor(data) | LinearWeight::PackedPanels16(data) => data.len(),
            LinearWeight::Int8Vnni(int8) => {
                assert_eq!(int8.out_dim, part.out_dim, "fused INT8 output shape");
                assert_eq!(int8.in_dim, in_dim, "fused INT8 input shape");
                assert_eq!(
                    int8.packed.len(),
                    part.out_dim * in_dim,
                    "fused INT8 packed shape"
                );
                assert_eq!(int8.scales.len(), part.out_dim, "fused INT8 scale shape");
                assert_eq!(int8.colsums.len(), part.out_dim, "fused INT8 colsum shape");
                assert_eq!(int8.smooth_inv.len(), in_dim, "fused INT8 smooth shape");
                int8.packed.len()
            }
        };
        assert_eq!(
            weight_len,
            part.out_dim * in_dim,
            "fused linear weight shape"
        );
        assert_eq!(
            part.out.len(),
            rows * part.out_dim,
            "fused linear output shape"
        );
        if let Some(bias) = part.bias {
            assert_eq!(bias.len(), part.out_dim, "fused linear bias shape");
        }
    }
    if parts.is_empty() || rows == 0 || in_dim == 0 {
        return;
    }
    if parts.iter().any(|part| part.out_dim == 0) {
        for part in parts.iter_mut() {
            if part.out_dim != 0 {
                let out_dim = part.out_dim;
                let weight = part.weight;
                let bias = part.bias;
                linear(x, rows, in_dim, out_dim, weight, bias, &mut *part.out);
            }
        }
        return;
    }

    let all_int8 = parts
        .iter()
        .all(|part| matches!(part.weight, LinearWeight::Int8Vnni(_)) && part.out_dim % 16 == 0);
    if all_int8 && avx512_vnni_supported() {
        let LinearWeight::Int8Vnni(first) = parts[0].weight else {
            unreachable!("all_int8 checked above");
        };
        let smooth_inv = first.smooth_inv;
        let same_smooth = parts.iter().all(|part| {
            matches!(part.weight, LinearWeight::Int8Vnni(int8) if int8.smooth_inv == smooth_inv)
        });
        if same_smooth {
            let specs: Vec<Int8Part> = parts
                .iter()
                .map(|part| {
                    let LinearWeight::Int8Vnni(int8) = part.weight else {
                        unreachable!("all_int8 checked above");
                    };
                    Int8Part {
                        out_dim: part.out_dim,
                        packed_ptr: int8.packed.as_ptr() as usize,
                        scale_ptr: int8.scales.as_ptr() as usize,
                        colsum_ptr: int8.colsums.as_ptr() as usize,
                        bias_ptr: part.bias.map_or(0, |bias| bias.as_ptr() as usize),
                        out_ptr: part.out.as_ptr() as *mut f32 as usize,
                    }
                })
                .collect();
            let threads = crate::runtime::threads();
            let _profile = crate::profile::scope(crate::profile::Phase::Linear);
            linear_int8_vnni_parts(x, rows, in_dim, smooth_inv, &specs, threads);
            return;
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        let all_packed = parts.iter().all(|part| {
            matches!(part.weight, LinearWeight::PackedPanels16(_)) && part.out_dim % 16 == 0
        });
        if all_packed && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            let specs: Vec<FusedPackedPart> = parts
                .iter()
                .map(|part| {
                    let LinearWeight::PackedPanels16(data) = part.weight else {
                        unreachable!("checked all_packed above");
                    };
                    FusedPackedPart {
                        out_dim: part.out_dim,
                        weight_ptr: data.as_ptr() as usize,
                        bias_ptr: part.bias.map_or(0, |bias| bias.as_ptr() as usize),
                        out_ptr: part.out.as_ptr() as *mut f32 as usize,
                    }
                })
                .collect();
            let total_out: usize = specs.iter().map(|spec| spec.out_dim).sum();
            let work = rows.saturating_mul(in_dim).saturating_mul(total_out);
            let threads = crate::runtime::threads();
            let _profile = crate::profile::scope(crate::profile::Phase::Linear);
            let xp = x.as_ptr() as usize;
            if threads > 1 && rows >= 12 && work >= 8_000_000 {
                const MR: usize = 6;
                let groups = rows.div_ceil(MR);
                let chunk_groups = groups.div_ceil(threads);
                let chunk_count = groups.div_ceil(chunk_groups);
                crate::runtime::install(move || {
                    (0..chunk_count).into_par_iter().for_each(|chunk| {
                        let start_group = chunk * chunk_groups;
                        let end_group = ((chunk + 1) * chunk_groups).min(groups);
                        if start_group >= end_group {
                            return;
                        }
                        let start_row = start_group * MR;
                        let end_row = (end_group * MR).min(rows);
                        let chunk_rows = end_row - start_row;
                        if chunk_rows == 0 {
                            return;
                        }
                        // SAFETY: chunks own disjoint rows, shapes were validated, and AVX2+FMA was detected.
                        unsafe {
                            linear_fused_chunk_avx2(xp, in_dim, start_row, chunk_rows, &specs);
                        }
                    });
                });
            } else {
                // SAFETY: shapes were validated and AVX2+FMA was detected.
                unsafe {
                    linear_fused_chunk_avx2(xp, in_dim, 0, rows, &specs);
                }
            }
            return;
        }
    }

    for part in parts.iter_mut() {
        let out_dim = part.out_dim;
        let weight = part.weight;
        let bias = part.bias;
        linear(x, rows, in_dim, out_dim, weight, bias, &mut *part.out);
    }
}

/// Dot product of two equal-length slices.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len(), "dot product length mismatch");
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    {
        // The package is built with an AVX2+FMA baseline (see `.cargo/config.toml`), so this path is
        // always safe to enter and inlines into the attention kernels.
        return unsafe { dot_avx2(a, b) };
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    )))]
    {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                return unsafe { dot_avx2(a, b) };
            }
        }
        let mut sum = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            sum += x * y;
        }
        sum
    }
}

/// `dst += scale * src`, elementwise, for equal-length slices.
#[inline]
pub fn axpy_scaled(dst: &mut [f32], src: &[f32], scale: f32) {
    debug_assert_eq!(dst.len(), src.len(), "axpy length mismatch");
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    {
        unsafe {
            axpy_avx2(dst, src, scale);
        }
        return;
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    )))]
    {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                unsafe {
                    axpy_avx2(dst, src, scale);
                }
                return;
            }
        }
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += scale * s;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2(dst: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps};
    unsafe {
        let count = dst.len();
        let scale_v = _mm256_set1_ps(scale);
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let chunks = count / 8;
        let mut chunk = 0usize;
        while chunk + 4 <= chunks {
            let offset = chunk * 8;
            let d0 = _mm256_loadu_ps(dst_ptr.add(offset));
            let s0 = _mm256_loadu_ps(src_ptr.add(offset));
            _mm256_storeu_ps(dst_ptr.add(offset), _mm256_fmadd_ps(scale_v, s0, d0));
            let d1 = _mm256_loadu_ps(dst_ptr.add(offset + 8));
            let s1 = _mm256_loadu_ps(src_ptr.add(offset + 8));
            _mm256_storeu_ps(dst_ptr.add(offset + 8), _mm256_fmadd_ps(scale_v, s1, d1));
            let d2 = _mm256_loadu_ps(dst_ptr.add(offset + 16));
            let s2 = _mm256_loadu_ps(src_ptr.add(offset + 16));
            _mm256_storeu_ps(dst_ptr.add(offset + 16), _mm256_fmadd_ps(scale_v, s2, d2));
            let d3 = _mm256_loadu_ps(dst_ptr.add(offset + 24));
            let s3 = _mm256_loadu_ps(src_ptr.add(offset + 24));
            _mm256_storeu_ps(dst_ptr.add(offset + 24), _mm256_fmadd_ps(scale_v, s3, d3));
            chunk += 4;
        }
        while chunk < chunks {
            let offset = chunk * 8;
            let d = _mm256_loadu_ps(dst_ptr.add(offset));
            let s = _mm256_loadu_ps(src_ptr.add(offset));
            _mm256_storeu_ps(dst_ptr.add(offset), _mm256_fmadd_ps(scale_v, s, d));
            chunk += 1;
        }
        for i in chunks * 8..count {
            *dst_ptr.add(i) += scale * *src_ptr.add(i);
        }
    }
}

/// Rotate one RoPE pair block in place: `[q0, q1] -> [q0*cos - q1*sin, q1*cos + q0*sin]`.
pub fn apply_rope_row(row: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    assert_eq!(sin.len(), half, "RoPE cos/sin length mismatch");
    assert_eq!(row.len(), 2 * half, "RoPE row length mismatch");
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                apply_rope_row_avx2(row, cos, sin);
            }
            return;
        }
    }
    for d in 0..half {
        let q0 = row[d];
        let q1 = row[d + half];
        let c = cos[d];
        let s = sin[d];
        row[d] = q0 * c - q1 * s;
        row[d + half] = q1 * c + q0 * s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_rope_row_avx2(row: &mut [f32], cos: &[f32], sin: &[f32]) {
    use std::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_storeu_ps, _mm256_sub_ps,
    };
    unsafe {
        let half = cos.len();
        let ptr = row.as_mut_ptr();
        let mut offset = 0usize;
        while offset + 8 <= half {
            let q0 = _mm256_loadu_ps(ptr.add(offset));
            let q1 = _mm256_loadu_ps(ptr.add(half + offset));
            let c = _mm256_loadu_ps(cos.as_ptr().add(offset));
            let s = _mm256_loadu_ps(sin.as_ptr().add(offset));
            let out0 = _mm256_sub_ps(_mm256_mul_ps(q0, c), _mm256_mul_ps(q1, s));
            let out1 = _mm256_fmadd_ps(q1, c, _mm256_mul_ps(q0, s));
            _mm256_storeu_ps(ptr.add(offset), out0);
            _mm256_storeu_ps(ptr.add(half + offset), out1);
            offset += 8;
        }
        for d in offset..half {
            let q0 = *ptr.add(d);
            let q1 = *ptr.add(half + d);
            let c = cos[d];
            let s = sin[d];
            *ptr.add(d) = q0 * c - q1 * s;
            *ptr.add(half + d) = q1 * c + q0 * s;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256(value: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::{
        _mm_add_ps, _mm_cvtss_f32, _mm_movehl_ps, _mm_shuffle_ps, _mm256_castps256_ps128,
        _mm256_extractf128_ps,
    };
    let low = _mm256_castps256_ps128(value);
    let high = _mm256_extractf128_ps(value, 1);
    let mut sum = _mm_add_ps(low, high);
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ps(sum, _mm_shuffle_ps(sum, sum, 1));
    _mm_cvtss_f32(sum)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hmax256(value: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::{
        _mm_cvtss_f32, _mm_max_ps, _mm_movehl_ps, _mm_shuffle_ps, _mm256_castps256_ps128,
        _mm256_extractf128_ps,
    };
    let low = _mm256_castps256_ps128(value);
    let high = _mm256_extractf128_ps(value, 1);
    let mut max = _mm_max_ps(low, high);
    max = _mm_max_ps(max, _mm_movehl_ps(max, max));
    max = _mm_max_ps(max, _mm_shuffle_ps(max, max, 1));
    _mm_cvtss_f32(max)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::{_mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps};
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let chunks = a.len() / 8;
        let mut chunk = 0usize;
        while chunk + 4 <= chunks {
            let offset = chunk * 8;
            acc0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.as_ptr().add(offset)),
                _mm256_loadu_ps(b.as_ptr().add(offset)),
                acc0,
            );
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.as_ptr().add(offset + 8)),
                _mm256_loadu_ps(b.as_ptr().add(offset + 8)),
                acc1,
            );
            acc2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.as_ptr().add(offset + 16)),
                _mm256_loadu_ps(b.as_ptr().add(offset + 16)),
                acc2,
            );
            acc3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.as_ptr().add(offset + 24)),
                _mm256_loadu_ps(b.as_ptr().add(offset + 24)),
                acc3,
            );
            chunk += 4;
        }
        while chunk < chunks {
            let offset = chunk * 8;
            acc0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.as_ptr().add(offset)),
                _mm256_loadu_ps(b.as_ptr().add(offset)),
                acc0,
            );
            chunk += 1;
        }
        let sum = hsum256(_mm256_add_ps(
            _mm256_add_ps(acc0, acc1),
            _mm256_add_ps(acc2, acc3),
        ));
        let mut total = sum;
        for i in chunks * 8..a.len() {
            total += *a.get_unchecked(i) * *b.get_unchecked(i);
        }
        total
    }
}

/// 4-token by 3-output FP32 microkernel. Accumulators are 8-wide AVX2 vectors over K.
#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn micro_4x3(
    x: *const f32,
    x_stride: usize,
    w: *const f32,
    w_stride: usize,
    in_dim: usize,
    bias: *const f32,
    bias_present: bool,
    out: *mut f32,
    out_stride: usize,
) {
    use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps};
    unsafe {
        let mut c00 = _mm256_setzero_ps();
        let mut c01 = _mm256_setzero_ps();
        let mut c02 = _mm256_setzero_ps();
        let mut c10 = _mm256_setzero_ps();
        let mut c11 = _mm256_setzero_ps();
        let mut c12 = _mm256_setzero_ps();
        let mut c20 = _mm256_setzero_ps();
        let mut c21 = _mm256_setzero_ps();
        let mut c22 = _mm256_setzero_ps();
        let mut c30 = _mm256_setzero_ps();
        let mut c31 = _mm256_setzero_ps();
        let mut c32 = _mm256_setzero_ps();
        let chunks = in_dim / 8;
        for chunk in 0..chunks {
            let offset = chunk * 8;
            let w0 = _mm256_loadu_ps(w.add(offset));
            let w1 = _mm256_loadu_ps(w.add(w_stride + offset));
            let w2 = _mm256_loadu_ps(w.add(2 * w_stride + offset));
            let a0 = _mm256_loadu_ps(x.add(offset));
            c00 = _mm256_fmadd_ps(a0, w0, c00);
            c01 = _mm256_fmadd_ps(a0, w1, c01);
            c02 = _mm256_fmadd_ps(a0, w2, c02);
            let a1 = _mm256_loadu_ps(x.add(x_stride + offset));
            c10 = _mm256_fmadd_ps(a1, w0, c10);
            c11 = _mm256_fmadd_ps(a1, w1, c11);
            c12 = _mm256_fmadd_ps(a1, w2, c12);
            let a2 = _mm256_loadu_ps(x.add(2 * x_stride + offset));
            c20 = _mm256_fmadd_ps(a2, w0, c20);
            c21 = _mm256_fmadd_ps(a2, w1, c21);
            c22 = _mm256_fmadd_ps(a2, w2, c22);
            let a3 = _mm256_loadu_ps(x.add(3 * x_stride + offset));
            c30 = _mm256_fmadd_ps(a3, w0, c30);
            c31 = _mm256_fmadd_ps(a3, w1, c31);
            c32 = _mm256_fmadd_ps(a3, w2, c32);
        }
        let b0 = if bias_present { *bias } else { 0.0 };
        let b1 = if bias_present { *bias.add(1) } else { 0.0 };
        let b2 = if bias_present { *bias.add(2) } else { 0.0 };
        let mut s00 = b0 + hsum256(c00);
        let mut s01 = b1 + hsum256(c01);
        let mut s02 = b2 + hsum256(c02);
        let mut s10 = b0 + hsum256(c10);
        let mut s11 = b1 + hsum256(c11);
        let mut s12 = b2 + hsum256(c12);
        let mut s20 = b0 + hsum256(c20);
        let mut s21 = b1 + hsum256(c21);
        let mut s22 = b2 + hsum256(c22);
        let mut s30 = b0 + hsum256(c30);
        let mut s31 = b1 + hsum256(c31);
        let mut s32 = b2 + hsum256(c32);
        for k in chunks * 8..in_dim {
            let wk0 = *w.add(k);
            let wk1 = *w.add(w_stride + k);
            let wk2 = *w.add(2 * w_stride + k);
            let a0 = *x.add(k);
            let a1 = *x.add(x_stride + k);
            let a2 = *x.add(2 * x_stride + k);
            let a3 = *x.add(3 * x_stride + k);
            s00 += a0 * wk0;
            s01 += a0 * wk1;
            s02 += a0 * wk2;
            s10 += a1 * wk0;
            s11 += a1 * wk1;
            s12 += a1 * wk2;
            s20 += a2 * wk0;
            s21 += a2 * wk1;
            s22 += a2 * wk2;
            s30 += a3 * wk0;
            s31 += a3 * wk1;
            s32 += a3 * wk2;
        }
        *out = s00;
        *out.add(1) = s01;
        *out.add(2) = s02;
        *out.add(out_stride) = s10;
        *out.add(out_stride + 1) = s11;
        *out.add(out_stride + 2) = s12;
        *out.add(2 * out_stride) = s20;
        *out.add(2 * out_stride + 1) = s21;
        *out.add(2 * out_stride + 2) = s22;
        *out.add(3 * out_stride) = s30;
        *out.add(3 * out_stride + 1) = s31;
        *out.add(3 * out_stride + 2) = s32;
    }
}

/// Compute `scores[q, k] = dot(Q[q, head_offset..], K[k, head_offset..])` for a block of queries and keys.
///
/// `q` and `k` rows are strided by `q_stride` / `k_stride`; `out` is row-major with `out_stride`.
pub fn attention_scores(
    q: &[f32],
    q_stride: usize,
    q_head_offset: usize,
    k: &[f32],
    k_stride: usize,
    k_head_offset: usize,
    head_dim: usize,
    queries: usize,
    keys: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    assert!(head_dim > 0, "attention head_dim must be positive");
    assert!(q_stride >= q_head_offset + head_dim, "attention q stride");
    assert!(k_stride >= k_head_offset + head_dim, "attention k stride");
    assert!(
        queries == 0 || q.len() >= (queries - 1) * q_stride + q_head_offset + head_dim,
        "attention q bounds"
    );
    assert!(
        keys == 0 || k.len() >= (keys - 1) * k_stride + k_head_offset + head_dim,
        "attention k bounds"
    );
    assert!(
        queries == 0 || out.len() >= (queries - 1) * out_stride + keys,
        "attention score bounds"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                attention_scores_avx2(
                    q,
                    q_stride,
                    q_head_offset,
                    k,
                    k_stride,
                    k_head_offset,
                    head_dim,
                    queries,
                    keys,
                    out,
                    out_stride,
                );
            }
            return;
        }
    }
    for qi in 0..queries {
        let q_row = &q[qi * q_stride + q_head_offset..qi * q_stride + q_head_offset + head_dim];
        for kj in 0..keys {
            let k_row = &k[kj * k_stride + k_head_offset..kj * k_stride + k_head_offset + head_dim];
            let mut sum = 0.0f32;
            for d in 0..head_dim {
                sum += q_row[d] * k_row[d];
            }
            out[qi * out_stride + kj] = sum;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn attention_scores_avx2(
    q: &[f32],
    q_stride: usize,
    q_head_offset: usize,
    k: &[f32],
    k_stride: usize,
    k_head_offset: usize,
    head_dim: usize,
    queries: usize,
    keys: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    unsafe {
        let q_ptr = q.as_ptr().add(q_head_offset);
        let k_ptr = k.as_ptr().add(k_head_offset);
        let out_ptr = out.as_mut_ptr();
        let mut qi = 0usize;
        while qi + 4 <= queries {
            let mut kj = 0usize;
            while kj + 3 <= keys {
                micro_4x3(
                    q_ptr.add(qi * q_stride),
                    q_stride,
                    k_ptr.add(kj * k_stride),
                    k_stride,
                    head_dim,
                    std::ptr::null(),
                    false,
                    out_ptr.add(qi * out_stride + kj),
                    out_stride,
                );
                kj += 3;
            }
            while kj < keys {
                for r in 0..4 {
                    let q_row =
                        std::slice::from_raw_parts(q_ptr.add((qi + r) * q_stride), head_dim);
                    let k_row = std::slice::from_raw_parts(k_ptr.add(kj * k_stride), head_dim);
                    *out_ptr.add((qi + r) * out_stride + kj) = dot_avx2(q_row, k_row);
                }
                kj += 1;
            }
            qi += 4;
        }
        while qi < queries {
            let q_row = std::slice::from_raw_parts(q_ptr.add(qi * q_stride), head_dim);
            for kj in 0..keys {
                let k_row = std::slice::from_raw_parts(k_ptr.add(kj * k_stride), head_dim);
                *out_ptr.add(qi * out_stride + kj) = dot_avx2(q_row, k_row);
            }
            qi += 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn attention_scores_packed(
    q: &[f32],
    q_stride: usize,
    q_head_offset: usize,
    k: &[f32],
    k_stride: usize,
    k_head_offset: usize,
    head_dim: usize,
    queries: usize,
    keys: usize,
    out: &mut [f32],
    out_stride: usize,
    k_transposed: &mut [f32],
) {
    let padded_keys = keys.next_multiple_of(16);
    let packed_len = head_dim * padded_keys;
    assert!(
        k_transposed.len() >= packed_len,
        "packed key scratch too small"
    );
    let packed = &mut k_transposed[..packed_len];
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                attention_scores_packed_avx2(
                    q,
                    q_stride,
                    q_head_offset,
                    k,
                    k_stride,
                    k_head_offset,
                    head_dim,
                    queries,
                    keys,
                    padded_keys,
                    out,
                    out_stride,
                    packed,
                );
            }
            return;
        }
    }
    for d in 0..head_dim {
        for kj in 0..keys {
            packed[d * padded_keys + kj] = k[kj * k_stride + k_head_offset + d];
        }
        for kj in keys..padded_keys {
            packed[d * padded_keys + kj] = 0.0;
        }
    }
    for qi in 0..queries {
        let q_row = &q[qi * q_stride + q_head_offset..qi * q_stride + q_head_offset + head_dim];
        for kj in 0..keys {
            let mut sum = 0.0f32;
            for d in 0..head_dim {
                sum += q_row[d] * packed[d * padded_keys + kj];
            }
            out[qi * out_stride + kj] = sum;
        }
    }
}

pub fn padded_attention_keys(keys: usize) -> usize {
    keys.next_multiple_of(16) + 16
}

/// Transpose `keys x head_dim` keys into the `[head_dim][padded_keys]` packed layout.
pub fn pack_attention_keys(
    k: &[f32],
    k_stride: usize,
    k_head_offset: usize,
    head_dim: usize,
    keys: usize,
    padded_keys: usize,
    out: &mut [f32],
) {
    assert!(padded_keys >= keys, "packed key column count");
    assert!(out.len() >= head_dim * padded_keys, "packed key output");
    assert!(
        keys == 0 || k.len() >= (keys - 1) * k_stride + k_head_offset + head_dim,
        "pack key bounds"
    );
    out[..head_dim * padded_keys].fill(0.0);
    for kj in 0..keys {
        let src = &k[kj * k_stride + k_head_offset..kj * k_stride + k_head_offset + head_dim];
        for (d, &value) in src.iter().enumerate() {
            out[d * padded_keys + kj] = value;
        }
    }
}

/// Number of 16-key panels needed for `keys` attention positions.
#[inline]
pub fn attention_key_panels(keys: usize) -> usize {
    keys.div_ceil(16)
}

/// Number of 32-key blocks used by INT8 PV values for `keys` positions.
#[inline]
pub fn attention_value_blocks(keys: usize) -> usize {
    keys.div_ceil(32)
}

#[inline]
fn attention_key_panel_bytes(head_dim: usize) -> usize {
    head_dim * 16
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
        if valid.is_some_and(|mask| mask[j] == 0) {
            continue;
        }
        let row = &k[j * k_stride + k_head_offset..j * k_stride + k_head_offset + head_dim];
        for (dst, &value) in mean.iter_mut().zip(row.iter()) {
            *dst += value;
        }
        count += 1;
    }
    if count == 0 {
        return false;
    }
    let inv = 1.0 / count as f32;
    for value in mean.iter_mut() {
        *value *= inv;
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn pack_key_panel_with_mean(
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
    if avx512_vnni_supported() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            pack_key_panel_avx512(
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
        #[cfg(not(target_arch = "x86_64"))]
        unreachable!("avx512_vnni_supported is false on non-x86_64");
        return;
    }
    dst.fill(128);
    let start = panel * 16;
    let end = (start + 16).min(keys);
    let mut max_abs = 0.0f32;
    for j in start..end {
        if valid.is_some_and(|mask| mask[j] == 0) {
            continue;
        }
        let row = &k[j * k_stride + k_head_offset..j * k_stride + k_head_offset + head_dim];
        for d in 0..head_dim {
            max_abs = max_abs.max((row[d] - mean[d]).abs());
        }
    }
    let scale = (max_abs / 127.0).max(1e-12);
    *scale_out = scale;
    let inv = 1.0 / scale;
    for j in start..end {
        if valid.is_some_and(|mask| mask[j] == 0) {
            continue;
        }
        let lane = j - start;
        let row = &k[j * k_stride + k_head_offset..j * k_stride + k_head_offset + head_dim];
        for d in 0..head_dim {
            let value = (row[d] - mean[d]) * inv;
            let quantized = value.round_ties_even().clamp(-127.0, 127.0) as i32;
            let group = d / 4;
            let offset = group * 16 * 4 + lane * 4 + (d % 4);
            dst[offset] = (quantized + 128) as u8;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_key_panels_with_mean(
    k: &[f32],
    k_stride: usize,
    k_head_offset: usize,
    head_dim: usize,
    keys: usize,
    valid: Option<&[u8]>,
    mean: &[f32],
    panels: usize,
    out: &mut [u8],
    scales: &mut [f32],
) {
    let panel_bytes = attention_key_panel_bytes(head_dim);
    assert!(panels * 16 >= keys, "INT8 key panels too small");
    assert!(out.len() >= panels * panel_bytes, "INT8 packed key bounds");
    assert!(scales.len() >= panels, "INT8 key scale bounds");
    for panel in 0..panels {
        pack_key_panel_with_mean(
            k,
            k_stride,
            k_head_offset,
            head_dim,
            keys,
            valid,
            mean,
            panel,
            &mut out[panel * panel_bytes..(panel + 1) * panel_bytes],
            &mut scales[panel],
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_key_panel_avx512(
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
    use std::arch::x86_64::{
        __m128i, __mmask16, _mm_storeu_si128, _mm512_abs_ps, _mm512_add_epi32, _mm512_cvtps_epi32,
        _mm512_cvtusepi32_epi8, _mm512_loadu_ps, _mm512_maskz_loadu_ps, _mm512_max_ps,
        _mm512_min_ps, _mm512_mul_ps, _mm512_roundscale_ps, _mm512_set1_epi32, _mm512_set1_ps,
        _mm512_setzero_ps, _mm512_storeu_ps, _mm512_sub_ps,
    };
    unsafe {
        dst.fill(128);
        let start = panel * 16;
        let end = (start + 16).min(keys);
        let zero = _mm512_setzero_ps();
        let chunks = head_dim / 16;
        let tail = head_dim % 16;
        let tail_mask: __mmask16 = if tail == 0 {
            0
        } else {
            ((1u32 << tail) - 1) as __mmask16
        };
        let mut max_vec = zero;
        for j in start..end {
            if valid.is_some_and(|mask| mask[j] == 0) {
                continue;
            }
            let row = k.as_ptr().add(j * k_stride + k_head_offset);
            let mean_ptr = mean.as_ptr();
            for chunk in 0..chunks {
                let offset = chunk * 16;
                let v = _mm512_sub_ps(
                    _mm512_loadu_ps(row.add(offset)),
                    _mm512_loadu_ps(mean_ptr.add(offset)),
                );
                max_vec = _mm512_max_ps(max_vec, _mm512_abs_ps(v));
            }
            if tail > 0 {
                let offset = chunks * 16;
                let v = _mm512_sub_ps(
                    _mm512_maskz_loadu_ps(tail_mask, row.add(offset)),
                    _mm512_maskz_loadu_ps(tail_mask, mean_ptr.add(offset)),
                );
                max_vec = _mm512_max_ps(max_vec, _mm512_abs_ps(v));
            }
        }
        let mut lanes = [0.0f32; 16];
        _mm512_storeu_ps(lanes.as_mut_ptr(), max_vec);
        let mut max_abs = 0.0f32;
        for value in lanes {
            if value > max_abs {
                max_abs = value;
            }
        }
        let scale = (max_abs / 127.0).max(1e-12);
        *scale_out = scale;
        let inv = _mm512_set1_ps(1.0 / scale);
        let min_q = _mm512_set1_ps(-127.0);
        let max_q = _mm512_set1_ps(127.0);
        let offset128 = _mm512_set1_epi32(128);
        let mut bytes_tmp = [0u8; 16];
        for j in start..end {
            if valid.is_some_and(|mask| mask[j] == 0) {
                continue;
            }
            let lane = j - start;
            let row = k.as_ptr().add(j * k_stride + k_head_offset);
            let mean_ptr = mean.as_ptr();
            for chunk in 0..chunks {
                let offset = chunk * 16;
                let v = _mm512_mul_ps(
                    _mm512_sub_ps(
                        _mm512_loadu_ps(row.add(offset)),
                        _mm512_loadu_ps(mean_ptr.add(offset)),
                    ),
                    inv,
                );
                let clamped = _mm512_min_ps(_mm512_max_ps(v, min_q), max_q);
                let rounded = _mm512_roundscale_ps::<8>(clamped);
                let q = _mm512_add_epi32(_mm512_cvtps_epi32(rounded), offset128);
                let bytes: __m128i = _mm512_cvtusepi32_epi8(q);
                _mm_storeu_si128(bytes_tmp.as_mut_ptr() as *mut __m128i, bytes);
                let d0 = chunk * 16;
                for group in 0..4 {
                    let dst_offset = ((d0 / 4) + group) * 64 + lane * 4;
                    std::ptr::copy_nonoverlapping(
                        bytes_tmp.as_ptr().add(group * 4),
                        dst.as_mut_ptr().add(dst_offset),
                        4,
                    );
                }
            }
            if tail > 0 {
                let offset = chunks * 16;
                let v = _mm512_mul_ps(
                    _mm512_sub_ps(
                        _mm512_maskz_loadu_ps(tail_mask, row.add(offset)),
                        _mm512_maskz_loadu_ps(tail_mask, mean_ptr.add(offset)),
                    ),
                    inv,
                );
                let clamped = _mm512_min_ps(_mm512_max_ps(v, min_q), max_q);
                let rounded = _mm512_roundscale_ps::<8>(clamped);
                let q = _mm512_add_epi32(_mm512_cvtps_epi32(rounded), offset128);
                let bytes: __m128i = _mm512_cvtusepi32_epi8(q);
                _mm_storeu_si128(bytes_tmp.as_mut_ptr() as *mut __m128i, bytes);
                let d0 = chunks * 16;
                let groups = tail / 4;
                for group in 0..groups {
                    let dst_offset = ((d0 / 4) + group) * 64 + lane * 4;
                    std::ptr::copy_nonoverlapping(
                        bytes_tmp.as_ptr().add(group * 4),
                        dst.as_mut_ptr().add(dst_offset),
                        4,
                    );
                }
            }
        }
    }
}

/// Pack one head's keys into unsigned INT8 panels (`[panel][head_dim/4][16][4]`)
/// plus one FP32 scale per 16-key panel. The per-head mean is subtracted first
/// (SageAttention `smooth_k`), which leaves softmax outputs unchanged.
#[allow(clippy::too_many_arguments)]
pub fn pack_attention_keys_u8(
    k: &[f32],
    k_stride: usize,
    k_head_offset: usize,
    head_dim: usize,
    keys: usize,
    valid: Option<&[u8]>,
    panels: usize,
    out: &mut [u8],
    scales: &mut [f32],
    parallel_panels: bool,
) {
    let _profile = crate::profile::scope(crate::profile::Phase::AttentionQuant);
    assert!(
        head_dim > 0 && head_dim % 4 == 0,
        "INT8 attention head_dim % 4"
    );
    assert!(panels * 16 >= keys, "INT8 key panels too small");
    assert!(
        out.len() >= panels * attention_key_panel_bytes(head_dim),
        "INT8 packed key bounds"
    );
    assert!(scales.len() >= panels, "INT8 key scale bounds");
    assert!(k_stride >= k_head_offset + head_dim, "INT8 key stride");
    assert!(
        keys == 0 || k.len() >= (keys - 1) * k_stride + k_head_offset + head_dim,
        "INT8 key bounds"
    );
    assert!(
        valid.is_none_or(|mask| mask.len() >= keys),
        "INT8 key mask bounds"
    );
    PACK_MEAN_SCRATCH.with(|cell| {
        let mut mean = cell.borrow_mut();
        if mean.len() < head_dim {
            mean.resize(head_dim, 0.0);
        }
        if !compute_key_mean(k, k_stride, k_head_offset, head_dim, keys, valid, &mut mean) {
            out[..panels * attention_key_panel_bytes(head_dim)].fill(128);
            scales[..panels].fill(1e-12);
            return;
        }
        let mean_slice = &mean[..head_dim];
        if parallel_panels && crate::runtime::threads() > 1 && panels > 1 {
            let panel_bytes = attention_key_panel_bytes(head_dim);
            crate::runtime::install(|| {
                out[..panels * panel_bytes]
                    .par_chunks_mut(panel_bytes)
                    .zip(scales[..panels].par_iter_mut())
                    .enumerate()
                    .for_each(|(panel, (dst, scale))| {
                        pack_key_panel_with_mean(
                            k,
                            k_stride,
                            k_head_offset,
                            head_dim,
                            keys,
                            valid,
                            mean_slice,
                            panel,
                            dst,
                            scale,
                        );
                    });
            });
        } else {
            pack_key_panels_with_mean(
                k,
                k_stride,
                k_head_offset,
                head_dim,
                keys,
                valid,
                mean_slice,
                panels,
                out,
                scales,
            );
        }
    });
}

fn quantize_attention_queries(
    q: &[f32],
    q_stride: usize,
    q_head_offset: usize,
    head_dim: usize,
    queries: usize,
    scratch: &mut Int8AttentionScratch,
) {
    let padded = queries.next_multiple_of(8);
    scratch.q_i8.resize(padded * head_dim, 0);
    scratch.q_scales.resize(padded, 0.0);
    scratch.q_sums.resize(padded, 0);
    if avx512_vnni_supported() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            quantize_attention_queries_avx512(
                q,
                q_stride,
                q_head_offset,
                head_dim,
                queries,
                scratch,
            );
        }
    } else {
        for qi in 0..queries {
            let row = &q[qi * q_stride + q_head_offset..qi * q_stride + q_head_offset + head_dim];
            let max_abs = row.iter().fold(0.0f32, |acc, &value| acc.max(value.abs()));
            let scale = (max_abs / 127.0).max(1e-12);
            let inv = 1.0 / scale;
            let dst = &mut scratch.q_i8[qi * head_dim..(qi + 1) * head_dim];
            let mut sum = 0i32;
            for (slot, &value) in dst.iter_mut().zip(row.iter()) {
                let quantized = (value * inv).round_ties_even().clamp(-127.0, 127.0) as i32;
                *slot = quantized as i8;
                sum += quantized;
            }
            scratch.q_scales[qi] = scale;
            scratch.q_sums[qi] = sum;
        }
    }
    scratch.q_i8[queries * head_dim..padded * head_dim].fill(0);
    scratch.q_scales[queries..padded].fill(0.0);
    scratch.q_sums[queries..padded].fill(0);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn quantize_attention_queries_avx512(
    q: &[f32],
    q_stride: usize,
    q_head_offset: usize,
    head_dim: usize,
    queries: usize,
    scratch: &mut Int8AttentionScratch,
) {
    use std::arch::x86_64::{
        __m128i, __m512i, __mmask16, _mm_set1_epi8, _mm_storeu_si128, _mm_xor_si128, _mm512_abs_ps,
        _mm512_add_epi32, _mm512_cvtps_epi32, _mm512_cvtusepi32_epi8, _mm512_loadu_ps,
        _mm512_maskz_loadu_ps, _mm512_max_ps, _mm512_min_ps, _mm512_mul_ps, _mm512_roundscale_ps,
        _mm512_set1_epi32, _mm512_set1_ps, _mm512_setzero_ps, _mm512_setzero_si512,
        _mm512_storeu_ps, _mm512_storeu_si512,
    };
    unsafe {
        let chunks = head_dim / 16;
        let tail = head_dim % 16;
        let tail_mask: __mmask16 = if tail == 0 {
            0
        } else {
            ((1u32 << tail) - 1) as __mmask16
        };
        let sign_bit = _mm_set1_epi8(-128i8);
        let zero = _mm512_setzero_ps();
        let min_q = _mm512_set1_ps(-127.0);
        let max_q = _mm512_set1_ps(127.0);
        let offset128 = _mm512_set1_epi32(128);
        for qi in 0..queries {
            let row_ptr = q.as_ptr().add(qi * q_stride + q_head_offset);
            let mut max_vec = zero;
            for chunk in 0..chunks {
                let v = _mm512_loadu_ps(row_ptr.add(chunk * 16));
                max_vec = _mm512_max_ps(max_vec, _mm512_abs_ps(v));
            }
            if tail > 0 {
                let v = _mm512_maskz_loadu_ps(tail_mask, row_ptr.add(chunks * 16));
                max_vec = _mm512_max_ps(max_vec, _mm512_abs_ps(v));
            }
            let mut lanes = [0.0f32; 16];
            _mm512_storeu_ps(lanes.as_mut_ptr(), max_vec);
            let max_abs = lanes.iter().copied().fold(0.0f32, f32::max);
            let scale = (max_abs / 127.0).max(1e-12);
            scratch.q_scales[qi] = scale;
            let inv = 1.0f32 / scale;
            let inv_vec = _mm512_set1_ps(inv);
            let dst = scratch.q_i8.as_mut_ptr().add(qi * head_dim);
            let mut sum_vec = _mm512_setzero_si512();
            for chunk in 0..chunks {
                let offset = chunk * 16;
                let v = _mm512_mul_ps(_mm512_loadu_ps(row_ptr.add(offset)), inv_vec);
                let clamped = _mm512_min_ps(_mm512_max_ps(v, min_q), max_q);
                let rounded = _mm512_roundscale_ps::<8>(clamped);
                let q_i32 = _mm512_cvtps_epi32(rounded);
                sum_vec = _mm512_add_epi32(sum_vec, q_i32);
                let unsigned = _mm512_add_epi32(q_i32, offset128);
                let bytes: __m128i = _mm512_cvtusepi32_epi8(unsigned);
                let signed = _mm_xor_si128(bytes, sign_bit);
                _mm_storeu_si128(dst.add(offset) as *mut __m128i, signed);
            }
            let mut sum_lanes = [0i32; 16];
            _mm512_storeu_si512(sum_lanes.as_mut_ptr() as *mut __m512i, sum_vec);
            let mut sum: i32 = sum_lanes.iter().sum();
            for d in chunks * 16..head_dim {
                let value = *q.as_ptr().add(qi * q_stride + q_head_offset + d) * inv;
                let quantized = value.round_ties_even().clamp(-127.0, 127.0) as i32;
                *dst.add(d) = quantized as i8;
                sum += quantized;
            }
            scratch.q_sums[qi] = sum;
        }
    }
}

fn prepare_probability_quant_buffers(queries: usize, scratch: &mut Int8AttentionScratch) {
    let padded_queries = queries.next_multiple_of(6);
    scratch.p_u8.resize(padded_queries * 32, 0);
    scratch.p_scales.resize(padded_queries, 0.0);
    scratch.p_u8.fill(0);
    scratch.p_scales.fill(0.0);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn fast_exp_avx512(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::{
        _mm512_add_epi32, _mm512_castsi512_ps, _mm512_cvtepi32_ps, _mm512_cvtps_epi32,
        _mm512_fmadd_ps, _mm512_max_ps, _mm512_min_ps, _mm512_mul_ps, _mm512_set1_epi32,
        _mm512_set1_ps, _mm512_slli_epi32, _mm512_sub_ps,
    };
    let x = _mm512_min_ps(x, _mm512_set1_ps(88.0));
    let x = _mm512_max_ps(x, _mm512_set1_ps(-87.0));
    let n = _mm512_cvtps_epi32(_mm512_mul_ps(x, _mm512_set1_ps(1.442_695_040_888_963_4)));
    let n_f = _mm512_cvtepi32_ps(n);
    let ln2_hi = _mm512_set1_ps(0.693_359_375_f32);
    let ln2_lo = _mm512_set1_ps(-2.121_944_4e-4_f32);
    let r = _mm512_sub_ps(
        _mm512_sub_ps(x, _mm512_mul_ps(n_f, ln2_hi)),
        _mm512_mul_ps(n_f, ln2_lo),
    );
    let mut p = _mm512_set1_ps(1.987_569_1e-4_f32);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.398_199_9e-3_f32));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.333_452e-3_f32));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.041_665_795_f32));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.166_666_65_f32));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5_f32));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0_f32));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0_f32));
    let exponent = _mm512_slli_epi32(_mm512_add_epi32(n, _mm512_set1_epi32(127)), 23);
    _mm512_mul_ps(p, _mm512_castsi512_ps(exponent))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn exp_rows_quant_u8_avx512(
    values: &[f32],
    rows: usize,
    cols: usize,
    shifts: &[f32],
    block_maxes: &[f32],
    active: &[bool],
    p_u8: &mut [u8],
    p_scales: &mut [f32],
    sums: &mut [f32],
) {
    use std::arch::x86_64::{
        __m128i, _CMP_EQ_OQ, _mm_storeu_si128, _mm512_add_ps, _mm512_cmp_ps_mask,
        _mm512_cvtps_epi32, _mm512_cvtusepi32_epi8, _mm512_loadu_ps, _mm512_mask_blend_ps,
        _mm512_max_ps, _mm512_min_ps, _mm512_mul_ps, _mm512_roundscale_ps, _mm512_set1_ps,
        _mm512_setzero_ps, _mm512_storeu_ps, _mm512_sub_ps,
    };
    unsafe {
        let neg_inf = _mm512_set1_ps(f32::NEG_INFINITY);
        let sentinel = _mm512_set1_ps(-1.0e30f32);
        let zero = _mm512_setzero_ps();
        let min_q = _mm512_set1_ps(0.0);
        let max_q = _mm512_set1_ps(255.0);
        let chunks = cols / 16;
        for qi in 0..rows {
            let dst = &mut p_u8[qi * 32..(qi + 1) * 32];
            dst.fill(0);
            if !active[qi] {
                p_scales[qi] = 0.0;
                sums[qi] = 0.0;
                continue;
            }
            let shift = shifts[qi];
            let max_p = (block_maxes[qi] - shift).exp();
            let scale = (max_p / 255.0).max(1e-12);
            p_scales[qi] = scale;
            let inv = 1.0 / scale;
            let inv_vec = _mm512_set1_ps(inv);
            let shift_vec = _mm512_set1_ps(shift);
            let row_ptr = values.as_ptr().add(qi * cols);
            let mut sum_vec = zero;
            for chunk in 0..chunks {
                let offset = chunk * 16;
                let raw = _mm512_loadu_ps(row_ptr.add(offset));
                let is_masked = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(raw, neg_inf);
                let raw = _mm512_mask_blend_ps(is_masked, raw, sentinel);
                let e = fast_exp_avx512(_mm512_sub_ps(raw, shift_vec));
                let e = _mm512_mask_blend_ps(is_masked, e, zero);
                sum_vec = _mm512_add_ps(sum_vec, e);
                let qf = _mm512_mul_ps(e, inv_vec);
                let clamped = _mm512_min_ps(_mm512_max_ps(qf, min_q), max_q);
                let rounded = _mm512_roundscale_ps::<8>(clamped);
                let q_i32 = _mm512_cvtps_epi32(rounded);
                let bytes: __m128i = _mm512_cvtusepi32_epi8(q_i32);
                _mm_storeu_si128(dst.as_mut_ptr().add(offset) as *mut __m128i, bytes);
            }
            let mut sum_lanes = [0.0f32; 16];
            _mm512_storeu_ps(sum_lanes.as_mut_ptr(), sum_vec);
            let mut sum: f32 = sum_lanes.iter().sum();
            for j in chunks * 16..cols {
                let raw = *row_ptr.add(j);
                let e = if raw == f32::NEG_INFINITY {
                    0.0
                } else {
                    (raw - shift).exp()
                };
                sum += e;
                dst[j] = (e * inv).round_ties_even().clamp(0.0, 255.0) as u8;
            }
            sums[qi] = sum;
        }
    }
}

/// Copy one head's V rows into contiguous `[keys][head_dim]` layout.
pub fn pack_attention_values(
    v: &[f32],
    v_stride: usize,
    v_head_offset: usize,
    head_dim: usize,
    keys: usize,
    out: &mut [f32],
) {
    assert!(out.len() >= keys * head_dim, "packed value output");
    assert!(
        keys == 0 || v.len() >= (keys - 1) * v_stride + v_head_offset + head_dim,
        "pack value bounds"
    );
    for kj in 0..keys {
        let src = &v[kj * v_stride + v_head_offset..kj * v_stride + v_head_offset + head_dim];
        out[kj * head_dim..(kj + 1) * head_dim].copy_from_slice(src);
    }
}

/// Pack one head's V into INT8 VNNI panels grouped by 32-key blocks.
///
/// Layout per block: `[panel][key_group][16 output dims][4 keys]` signed i8, where
/// `panel` covers 16 padded output dims and `key_group` covers 4 keys. Scales are
/// one f32 per output dim per block.
#[allow(clippy::too_many_arguments)]
pub fn pack_attention_values_i8(
    v: &[f32],
    v_stride: usize,
    v_head_offset: usize,
    head_dim: usize,
    keys: usize,
    valid: Option<&[u8]>,
    blocks: usize,
    out: &mut [i8],
    scales: &mut [f32],
    parallel_blocks: bool,
) {
    let _profile = crate::profile::scope(crate::profile::Phase::AttentionQuant);
    assert!(head_dim > 0, "INT8 PV head_dim");
    let padded_head_dim = head_dim.next_multiple_of(16);
    let block_bytes = 32 * padded_head_dim;
    assert!(blocks * 32 >= keys, "INT8 V blocks too small");
    assert!(out.len() >= blocks * block_bytes, "INT8 V packed bounds");
    assert!(
        scales.len() >= blocks * padded_head_dim,
        "INT8 V scale bounds"
    );
    assert!(v_stride >= v_head_offset + head_dim, "INT8 V stride");
    assert!(
        keys == 0 || v.len() >= (keys - 1) * v_stride + v_head_offset + head_dim,
        "INT8 V bounds"
    );
    assert!(
        valid.is_none_or(|mask| mask.len() >= keys),
        "INT8 V mask bounds"
    );
    if avx512_vnni_supported() {
        #[cfg(target_arch = "x86_64")]
        {
            let pack_block = |block: usize, out_block: &mut [i8], scale_block: &mut [f32]| unsafe {
                pack_value_block_avx512(
                    v,
                    v_stride,
                    v_head_offset,
                    head_dim,
                    keys,
                    valid,
                    block,
                    padded_head_dim,
                    out_block,
                    scale_block,
                );
            };
            if parallel_blocks && crate::runtime::threads() > 1 && blocks > 1 {
                crate::runtime::install(|| {
                    out[..blocks * block_bytes]
                        .par_chunks_mut(block_bytes)
                        .zip(scales[..blocks * padded_head_dim].par_chunks_mut(padded_head_dim))
                        .enumerate()
                        .for_each(|(block, (out_block, scale_block))| {
                            pack_block(block, out_block, scale_block);
                        });
                });
            } else {
                for block in 0..blocks {
                    pack_block(
                        block,
                        &mut out[block * block_bytes..(block + 1) * block_bytes],
                        &mut scales[block * padded_head_dim..(block + 1) * padded_head_dim],
                    );
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        unreachable!("avx512_vnni_supported is false on non-x86_64");
    } else {
        for block in 0..blocks {
            pack_value_block_scalar(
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
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_value_block_scalar(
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
) {
    out.fill(0);
    let block_start = block * 32;
    let count = keys.saturating_sub(block_start).min(32);
    let panels = padded_head_dim / 16;
    let valid_key =
        |local: usize| local < count && !valid.is_some_and(|mask| mask[block_start + local] == 0);
    for panel in 0..panels {
        let dim_start = panel * 16;
        for lane in 0..16 {
            let d = dim_start + lane;
            if d >= head_dim {
                scales[panel * 16 + lane] = 1e-12;
                continue;
            }
            let mut max_abs = 0.0f32;
            for local in 0..count {
                if !valid_key(local) {
                    continue;
                }
                max_abs =
                    max_abs.max(v[(block_start + local) * v_stride + v_head_offset + d].abs());
            }
            let scale = (max_abs / 127.0).max(1e-12);
            scales[panel * 16 + lane] = scale;
            let inv = 1.0 / scale;
            for group in 0..8 {
                for lane_key in 0..4 {
                    let local = group * 4 + lane_key;
                    if !valid_key(local) {
                        continue;
                    }
                    let value = v[(block_start + local) * v_stride + v_head_offset + d] * inv;
                    let q = value.round_ties_even().clamp(-127.0, 127.0) as i8;
                    out[panel * 512 + group * 64 + lane * 4 + lane_key] = q;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_value_block_avx512(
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
) {
    use std::arch::x86_64::{
        __m128i, __mmask16, _mm_set1_epi8, _mm_setzero_si128, _mm_storeu_si128, _mm_unpackhi_epi8,
        _mm_unpackhi_epi16, _mm_unpacklo_epi8, _mm_unpacklo_epi16, _mm_xor_si128, _mm512_abs_ps,
        _mm512_add_epi32, _mm512_cvtps_epi32, _mm512_cvtusepi32_epi8, _mm512_div_ps,
        _mm512_maskz_loadu_ps, _mm512_max_ps, _mm512_min_ps, _mm512_mul_ps, _mm512_roundscale_ps,
        _mm512_set1_epi32, _mm512_set1_ps, _mm512_setzero_ps, _mm512_storeu_ps,
    };
    unsafe {
        out.fill(0);
        let block_start = block * 32;
        let count = keys.saturating_sub(block_start).min(32);
        let panels = padded_head_dim / 16;
        let valid_key = |local: usize| {
            local < count && !valid.is_some_and(|mask| mask[block_start + local] == 0)
        };
        let zero_ps = _mm512_setzero_ps();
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
            let mut max_vec = zero_ps;
            for local in 0..count {
                if !valid_key(local) {
                    continue;
                }
                let row = v
                    .as_ptr()
                    .add((block_start + local) * v_stride + v_head_offset + dim_start);
                let x = _mm512_maskz_loadu_ps(dim_mask, row);
                max_vec = _mm512_max_ps(max_vec, _mm512_abs_ps(x));
            }
            let scale_vec = _mm512_max_ps(
                _mm512_mul_ps(max_vec, _mm512_set1_ps(1.0 / 127.0)),
                _mm512_set1_ps(1e-12),
            );
            _mm512_storeu_ps(scales.as_mut_ptr().add(panel * 16), scale_vec);
            let inv_vec = _mm512_div_ps(_mm512_set1_ps(1.0), scale_vec);
            for group in 0..8 {
                let mut rows = [_mm_setzero_si128(); 4];
                for (lane_key, row_bytes) in rows.iter_mut().enumerate() {
                    let local = group * 4 + lane_key;
                    if !valid_key(local) {
                        continue;
                    }
                    let row = v
                        .as_ptr()
                        .add((block_start + local) * v_stride + v_head_offset + dim_start);
                    let x = _mm512_maskz_loadu_ps(dim_mask, row);
                    let scaled = _mm512_mul_ps(x, inv_vec);
                    let clamped = _mm512_min_ps(_mm512_max_ps(scaled, min_q), max_q);
                    let rounded = _mm512_roundscale_ps::<8>(clamped);
                    let q_i32 = _mm512_cvtps_epi32(rounded);
                    let unsigned = _mm512_add_epi32(q_i32, offset128);
                    let bytes: __m128i = _mm512_cvtusepi32_epi8(unsigned);
                    *row_bytes = _mm_xor_si128(bytes, sign_bit);
                }
                let lo01 = _mm_unpacklo_epi8(rows[0], rows[1]);
                let hi01 = _mm_unpackhi_epi8(rows[0], rows[1]);
                let lo23 = _mm_unpacklo_epi8(rows[2], rows[3]);
                let hi23 = _mm_unpackhi_epi8(rows[2], rows[3]);
                let out0 = _mm_unpacklo_epi16(lo01, lo23);
                let out1 = _mm_unpackhi_epi16(lo01, lo23);
                let out2 = _mm_unpacklo_epi16(hi01, hi23);
                let out3 = _mm_unpackhi_epi16(hi01, hi23);
                let dst = out.as_mut_ptr().add(panel * 512 + group * 64);
                _mm_storeu_si128(dst as *mut __m128i, out0);
                _mm_storeu_si128(dst.add(16) as *mut __m128i, out1);
                _mm_storeu_si128(dst.add(32) as *mut __m128i, out2);
                _mm_storeu_si128(dst.add(48) as *mut __m128i, out3);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn qk_scores_prepacked_avx2(
    q: &[f32],
    q_stride: usize,
    q_head_offset: usize,
    packed: &[f32],
    key_start: usize,
    packed_stride: usize,
    head_dim: usize,
    queries: usize,
    keys: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    unsafe {
        let q_ptr = q.as_ptr().add(q_head_offset);
        let packed_ptr = packed.as_ptr().add(key_start);
        let out_ptr = out.as_mut_ptr();
        let mut qi = 0usize;
        while qi + 4 <= queries {
            let mut kj = 0usize;
            while kj + 16 <= keys {
                qk_4x16(
                    q_ptr.add(qi * q_stride),
                    q_stride,
                    packed_ptr.add(kj),
                    packed_stride,
                    head_dim,
                    out_ptr.add(qi * out_stride + kj),
                    out_stride,
                );
                kj += 16;
            }
            if kj < keys {
                let remaining = keys - kj;
                qk_4x_tail(
                    q_ptr.add(qi * q_stride),
                    q_stride,
                    packed_ptr.add(kj),
                    packed_stride,
                    head_dim,
                    out_ptr.add(qi * out_stride + kj),
                    out_stride,
                    remaining,
                );
            }
            qi += 4;
        }
        while qi < queries {
            let mut kj = 0usize;
            while kj + 16 <= keys {
                qk_1x16(
                    q_ptr.add(qi * q_stride),
                    packed_ptr.add(kj),
                    packed_stride,
                    head_dim,
                    out_ptr.add(qi * out_stride + kj),
                );
                kj += 16;
            }
            if kj < keys {
                let remaining = keys - kj;
                qk_1x_tail(
                    q_ptr.add(qi * q_stride),
                    packed_ptr.add(kj),
                    packed_stride,
                    head_dim,
                    out_ptr.add(qi * out_stride + kj),
                    remaining,
                );
            }
            qi += 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn attention_scores_prepacked(
    q: &[f32],
    q_stride: usize,
    q_head_offset: usize,
    packed: &[f32],
    key_start: usize,
    packed_stride: usize,
    head_dim: usize,
    queries: usize,
    keys: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    assert!(
        packed.len() >= head_dim * packed_stride,
        "packed key bounds"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                qk_scores_prepacked_avx2(
                    q,
                    q_stride,
                    q_head_offset,
                    packed,
                    key_start,
                    packed_stride,
                    head_dim,
                    queries,
                    keys,
                    out,
                    out_stride,
                );
            }
            return;
        }
    }
    for qi in 0..queries {
        let q_row = &q[qi * q_stride + q_head_offset..qi * q_stride + q_head_offset + head_dim];
        for kj in 0..keys {
            let mut sum = 0.0f32;
            for d in 0..head_dim {
                sum += q_row[d] * packed[d * packed_stride + key_start + kj];
            }
            out[qi * out_stride + kj] = sum;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn attention_scores_int8_panels(
    q_i8: &[i8],
    q_stride: usize,
    q_scales: &[f32],
    q_sums: &[i32],
    k_panels: &[u8],
    k_scales: &[f32],
    panel_offset: usize,
    head_dim: usize,
    queries: usize,
    keys: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    let panels = keys.div_ceil(16);
    let panel_bytes = attention_key_panel_bytes(head_dim);
    let data_start = panel_offset * panel_bytes;
    assert!(
        k_panels.len() >= data_start + panels * panel_bytes,
        "INT8 attention packed key bounds"
    );
    assert!(
        k_scales.len() >= panel_offset + panels,
        "INT8 attention key scale bounds"
    );
    let panel_data = &k_panels[data_start..data_start + panels * panel_bytes];
    let panel_scales = &k_scales[panel_offset..panel_offset + panels];
    #[cfg(target_arch = "x86_64")]
    {
        if avx512_vnni_supported() {
            unsafe {
                attention_scores_int8_vnni(
                    q_i8,
                    q_stride,
                    q_scales,
                    q_sums,
                    panel_data,
                    panel_scales,
                    head_dim,
                    queries,
                    keys,
                    out,
                    out_stride,
                );
            }
            return;
        }
    }
    for panel in 0..panels {
        let scale_k = panel_scales[panel];
        let base = panel * panel_bytes;
        let cols = (keys - panel * 16).min(16);
        for qi in 0..queries {
            let q_row = &q_i8[qi * q_stride..qi * q_stride + head_dim];
            let q_scale = q_scales[qi];
            for col in 0..cols {
                let mut acc = 0i32;
                for d in 0..head_dim {
                    let unsigned = panel_data[base + (d / 4) * 64 + col * 4 + (d % 4)] as i32;
                    acc += (unsigned - 128) * i32::from(q_row[d]);
                }
                out[qi * out_stride + panel * 16 + col] = acc as f32 * q_scale * scale_k;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn attention_scores_int8_vnni(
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
    use std::arch::x86_64::{
        _mm512_cvtepi32_ps, _mm512_dpbusd_epi32, _mm512_loadu_si512, _mm512_mul_ps,
        _mm512_set1_epi32, _mm512_set1_ps, _mm512_setzero_si512, _mm512_storeu_ps, _mm512_sub_ps,
    };
    unsafe {
        let panels = keys.div_ceil(16);
        let panel_bytes = attention_key_panel_bytes(head_dim);
        let d4 = head_dim / 4;
        let q_ptr = q_i8.as_ptr();
        let k_ptr = k_panels.as_ptr();
        for panel in 0..panels {
            let panel_ptr = k_ptr.add(panel * panel_bytes);
            let k_scale = *k_scales.get_unchecked(panel);
            let cols = (keys - panel * 16).min(16);
            let mut qi = 0usize;
            while qi < queries {
                let rows = (queries - qi).min(8);
                let q0_ptr = q_ptr.add(qi * q_stride);
                let q1_ptr = q0_ptr.add(q_stride);
                let q2_ptr = q1_ptr.add(q_stride);
                let q3_ptr = q2_ptr.add(q_stride);
                let q4_ptr = q3_ptr.add(q_stride);
                let q5_ptr = q4_ptr.add(q_stride);
                let q6_ptr = q5_ptr.add(q_stride);
                let q7_ptr = q6_ptr.add(q_stride);
                let mut c0 = _mm512_setzero_si512();
                let mut c1 = _mm512_setzero_si512();
                let mut c2 = _mm512_setzero_si512();
                let mut c3 = _mm512_setzero_si512();
                let mut c4 = _mm512_setzero_si512();
                let mut c5 = _mm512_setzero_si512();
                let mut c6 = _mm512_setzero_si512();
                let mut c7 = _mm512_setzero_si512();
                for dg in 0..d4 {
                    let kvec = _mm512_loadu_si512(
                        panel_ptr.add(dg * 64) as *const std::arch::x86_64::__m512i
                    );
                    let qb0 = _mm512_set1_epi32(std::ptr::read_unaligned(
                        q0_ptr.add(dg * 4) as *const u32
                    ) as i32);
                    let qb1 = _mm512_set1_epi32(std::ptr::read_unaligned(
                        q1_ptr.add(dg * 4) as *const u32
                    ) as i32);
                    let qb2 = _mm512_set1_epi32(std::ptr::read_unaligned(
                        q2_ptr.add(dg * 4) as *const u32
                    ) as i32);
                    let qb3 = _mm512_set1_epi32(std::ptr::read_unaligned(
                        q3_ptr.add(dg * 4) as *const u32
                    ) as i32);
                    let qb4 = _mm512_set1_epi32(std::ptr::read_unaligned(
                        q4_ptr.add(dg * 4) as *const u32
                    ) as i32);
                    let qb5 = _mm512_set1_epi32(std::ptr::read_unaligned(
                        q5_ptr.add(dg * 4) as *const u32
                    ) as i32);
                    let qb6 = _mm512_set1_epi32(std::ptr::read_unaligned(
                        q6_ptr.add(dg * 4) as *const u32
                    ) as i32);
                    let qb7 = _mm512_set1_epi32(std::ptr::read_unaligned(
                        q7_ptr.add(dg * 4) as *const u32
                    ) as i32);
                    c0 = _mm512_dpbusd_epi32(c0, kvec, qb0);
                    c1 = _mm512_dpbusd_epi32(c1, kvec, qb1);
                    c2 = _mm512_dpbusd_epi32(c2, kvec, qb2);
                    c3 = _mm512_dpbusd_epi32(c3, kvec, qb3);
                    c4 = _mm512_dpbusd_epi32(c4, kvec, qb4);
                    c5 = _mm512_dpbusd_epi32(c5, kvec, qb5);
                    c6 = _mm512_dpbusd_epi32(c6, kvec, qb6);
                    c7 = _mm512_dpbusd_epi32(c7, kvec, qb7);
                }
                let accumulators = [c0, c1, c2, c3, c4, c5, c6, c7];
                for r in 0..rows {
                    let row_index = qi + r;
                    let correction =
                        _mm512_set1_ps((*q_sums.get_unchecked(row_index) as f32) * 128.0);
                    let scale = _mm512_set1_ps(*q_scales.get_unchecked(row_index) * k_scale);
                    let values = _mm512_mul_ps(
                        _mm512_sub_ps(
                            _mm512_cvtepi32_ps(*accumulators.get_unchecked(r)),
                            correction,
                        ),
                        scale,
                    );
                    let out_row = out.as_mut_ptr().add(row_index * out_stride + panel * 16);
                    if cols == 16 {
                        _mm512_storeu_ps(out_row, values);
                    } else {
                        let mut temporary = [0.0f32; 16];
                        _mm512_storeu_ps(temporary.as_mut_ptr(), values);
                        std::ptr::copy_nonoverlapping(temporary.as_ptr(), out_row, cols);
                    }
                }
                qi += 8;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn attention_scores_packed_avx2(
    q: &[f32],
    q_stride: usize,
    q_head_offset: usize,
    k: &[f32],
    k_stride: usize,
    k_head_offset: usize,
    head_dim: usize,
    queries: usize,
    keys: usize,
    padded_keys: usize,
    out: &mut [f32],
    out_stride: usize,
    packed: &mut [f32],
) {
    unsafe {
        for d in 0..head_dim {
            for kj in 0..keys {
                *packed.get_unchecked_mut(d * padded_keys + kj) =
                    *k.get_unchecked(kj * k_stride + k_head_offset + d);
            }
            for kj in keys..padded_keys {
                *packed.get_unchecked_mut(d * padded_keys + kj) = 0.0;
            }
        }
        qk_scores_prepacked_avx2(
            q,
            q_stride,
            q_head_offset,
            packed,
            0,
            padded_keys,
            head_dim,
            queries,
            keys,
            out,
            out_stride,
        );
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn qk_4x16(
    q: *const f32,
    q_stride: usize,
    k_packed: *const f32,
    k_stride: usize,
    head_dim: usize,
    out: *mut f32,
    out_stride: usize,
) {
    use std::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };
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
        _mm256_storeu_ps(out, c00);
        _mm256_storeu_ps(out.add(8), c01);
        _mm256_storeu_ps(out.add(out_stride), c10);
        _mm256_storeu_ps(out.add(out_stride + 8), c11);
        _mm256_storeu_ps(out.add(2 * out_stride), c20);
        _mm256_storeu_ps(out.add(2 * out_stride + 8), c21);
        _mm256_storeu_ps(out.add(3 * out_stride), c30);
        _mm256_storeu_ps(out.add(3 * out_stride + 8), c31);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn qk_4x_tail(
    q: *const f32,
    q_stride: usize,
    k_packed: *const f32,
    k_stride: usize,
    head_dim: usize,
    out: *mut f32,
    out_stride: usize,
    columns: usize,
) {
    use std::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };
    unsafe {
        let mut buf = [0.0f32; 16];
        for row in 0..4 {
            let mut c0 = _mm256_setzero_ps();
            let mut c1 = _mm256_setzero_ps();
            for d in 0..head_dim {
                let k0 = _mm256_loadu_ps(k_packed.add(d * k_stride));
                let k1 = _mm256_loadu_ps(k_packed.add(d * k_stride + 8));
                let qv = _mm256_set1_ps(*q.add(row * q_stride + d));
                c0 = _mm256_fmadd_ps(qv, k0, c0);
                c1 = _mm256_fmadd_ps(qv, k1, c1);
            }
            _mm256_storeu_ps(buf.as_mut_ptr(), c0);
            _mm256_storeu_ps(buf.as_mut_ptr().add(8), c1);
            for (kj, &value) in buf[..columns].iter().enumerate() {
                *out.add(row * out_stride + kj) = value;
            }
        }
    }
}

#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn qk_1x16(
    q: *const f32,
    k_packed: *const f32,
    k_stride: usize,
    head_dim: usize,
    out: *mut f32,
) {
    use std::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };
    unsafe {
        let mut c0 = _mm256_setzero_ps();
        let mut c1 = _mm256_setzero_ps();
        for d in 0..head_dim {
            let k0 = _mm256_loadu_ps(k_packed.add(d * k_stride));
            let k1 = _mm256_loadu_ps(k_packed.add(d * k_stride + 8));
            let qv = _mm256_set1_ps(*q.add(d));
            c0 = _mm256_fmadd_ps(qv, k0, c0);
            c1 = _mm256_fmadd_ps(qv, k1, c1);
        }
        _mm256_storeu_ps(out, c0);
        _mm256_storeu_ps(out.add(8), c1);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn qk_1x_tail(
    q: *const f32,
    k_packed: *const f32,
    k_stride: usize,
    head_dim: usize,
    out: *mut f32,
    columns: usize,
) {
    use std::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };
    unsafe {
        let mut c0 = _mm256_setzero_ps();
        let mut c1 = _mm256_setzero_ps();
        for d in 0..head_dim {
            let k0 = _mm256_loadu_ps(k_packed.add(d * k_stride));
            let k1 = _mm256_loadu_ps(k_packed.add(d * k_stride + 8));
            let qv = _mm256_set1_ps(*q.add(d));
            c0 = _mm256_fmadd_ps(qv, k0, c0);
            c1 = _mm256_fmadd_ps(qv, k1, c1);
        }
        let mut buf = [0.0f32; 16];
        _mm256_storeu_ps(buf.as_mut_ptr(), c0);
        _mm256_storeu_ps(buf.as_mut_ptr().add(8), c1);
        for (kj, &value) in buf[..columns].iter().enumerate() {
            *out.add(kj) = value;
        }
    }
}

/// Compute `out[q, d] = sum_k probabilities[q, k] * V[k, d]` for a block of queries.
///
/// `out` is overwritten (not accumulated) and is strided by `out_stride` starting at `out_head_offset`.
pub fn attention_values(
    probabilities: &[f32],
    probability_stride: usize,
    v: &[f32],
    v_stride: usize,
    v_head_offset: usize,
    head_dim: usize,
    queries: usize,
    keys: usize,
    out: &mut [f32],
    out_stride: usize,
    out_head_offset: usize,
) {
    assert!(head_dim > 0, "attention head_dim must be positive");
    assert!(v_stride >= v_head_offset + head_dim, "attention v stride");
    assert!(
        out_stride >= out_head_offset + head_dim,
        "attention out stride"
    );
    assert!(
        queries == 0 || probabilities.len() >= (queries - 1) * probability_stride + keys,
        "attention probability bounds"
    );
    assert!(
        keys == 0 || v.len() >= (keys - 1) * v_stride + v_head_offset + head_dim,
        "attention v bounds"
    );
    assert!(
        queries == 0 || out.len() >= (queries - 1) * out_stride + out_head_offset + head_dim,
        "attention output bounds"
    );
    attention_values_impl(
        probabilities,
        probability_stride,
        v,
        v_stride,
        v_head_offset,
        head_dim,
        queries,
        keys,
        out,
        out_stride,
        out_head_offset,
        false,
    );
}

/// Accumulate `out[q, d] += sum_k probabilities[q, k] * V[k, d]` into an existing block.
pub fn attention_values_add(
    probabilities: &[f32],
    probability_stride: usize,
    v: &[f32],
    v_stride: usize,
    v_head_offset: usize,
    head_dim: usize,
    queries: usize,
    keys: usize,
    out: &mut [f32],
    out_stride: usize,
    out_head_offset: usize,
) {
    assert!(head_dim > 0, "attention head_dim must be positive");
    assert!(v_stride >= v_head_offset + head_dim, "attention v stride");
    assert!(
        out_stride >= out_head_offset + head_dim,
        "attention out stride"
    );
    assert!(
        queries == 0 || probabilities.len() >= (queries - 1) * probability_stride + keys,
        "attention probability bounds"
    );
    assert!(
        keys == 0 || v.len() >= (keys - 1) * v_stride + v_head_offset + head_dim,
        "attention v bounds"
    );
    assert!(
        queries == 0 || out.len() >= (queries - 1) * out_stride + out_head_offset + head_dim,
        "attention output bounds"
    );
    attention_values_impl(
        probabilities,
        probability_stride,
        v,
        v_stride,
        v_head_offset,
        head_dim,
        queries,
        keys,
        out,
        out_stride,
        out_head_offset,
        true,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn attention_values_int8_add(
    p_u8: &[u8],
    p_scales: &[f32],
    row_alphas: &[f32],
    values: Int8PackedValues<'_>,
    block_index: usize,
    head_dim: usize,
    queries: usize,
    key_count: usize,
    out: &mut [f32],
    out_stride: usize,
    out_head_offset: usize,
) {
    let padded_head_dim = values.padded_head_dim;
    assert!(
        head_dim > 0 && head_dim <= padded_head_dim,
        "INT8 PV head_dim"
    );
    assert_eq!(padded_head_dim % 16, 0, "INT8 PV padded head_dim");
    let block_bytes = 32 * padded_head_dim;
    assert!(block_index < values.blocks, "INT8 PV block index");
    assert!(
        values.data.len() >= (block_index + 1) * block_bytes,
        "INT8 PV data bounds"
    );
    assert!(
        values.scales.len() >= (block_index + 1) * padded_head_dim,
        "INT8 PV scale bounds"
    );
    assert!(
        p_u8.len() >= queries.next_multiple_of(6) * 32,
        "INT8 PV probability bounds"
    );
    assert!(
        p_scales.len() >= queries.next_multiple_of(6),
        "INT8 PV probability scale bounds"
    );
    assert!(row_alphas.len() >= queries, "INT8 PV alpha bounds");
    assert!(
        out.len() >= (queries - 1) * out_stride + out_head_offset + head_dim,
        "INT8 PV output bounds"
    );
    if avx512_vnni_supported() {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            attention_values_int8_vnni(
                p_u8,
                p_scales,
                row_alphas,
                values,
                block_index,
                head_dim,
                queries,
                key_count,
                out,
                out_stride,
                out_head_offset,
            );
        }
        return;
    }
    let block_base = block_index * block_bytes;
    let scale_base = block_index * padded_head_dim;
    for qi in 0..queries {
        let p_row = &p_u8[qi * 32..qi * 32 + key_count];
        let p_scale = p_scales[qi];
        for d in 0..head_dim {
            let panel = d / 16;
            let lane = d % 16;
            let mut acc = 0i32;
            for (k, &p) in p_row.iter().enumerate() {
                let group = k / 4;
                let lane_key = k % 4;
                let v = values.data[block_base + panel * 512 + group * 64 + lane * 4 + lane_key];
                acc += i32::from(p) * i32::from(v);
            }
            out[qi * out_stride + out_head_offset + d] = out[qi * out_stride + out_head_offset + d]
                * row_alphas[qi]
                + acc as f32 * p_scale * values.scales[scale_base + d];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn attention_values_int8_vnni(
    p_u8: &[u8],
    p_scales: &[f32],
    row_alphas: &[f32],
    values: Int8PackedValues<'_>,
    block_index: usize,
    head_dim: usize,
    queries: usize,
    key_count: usize,
    out: &mut [f32],
    out_stride: usize,
    out_head_offset: usize,
) {
    unsafe {
        let padded_head_dim = values.padded_head_dim;
        let panels = padded_head_dim / 16;
        let block_bytes = 32 * padded_head_dim;
        let block_base = block_index * block_bytes;
        let scale_base = block_index * padded_head_dim;
        let key_groups = key_count.div_ceil(4);
        let mut q_start = 0usize;
        while q_start < queries {
            let rows = (queries - q_start).min(6);
            let p_ptr = p_u8.as_ptr().add(q_start * 32);
            let p_scales_ptr = p_scales.as_ptr().add(q_start);
            let alpha_ptr = row_alphas.as_ptr().add(q_start);
            let out_base = out.as_mut_ptr().add(q_start * out_stride + out_head_offset);
            let mut panel = 0usize;
            while panel + 2 <= panels && (panel + 2) * 16 <= head_dim {
                micro_6x32_vnni_pv(
                    p_ptr,
                    p_scales_ptr,
                    alpha_ptr,
                    values.data.as_ptr().add(block_base + panel * 512),
                    values.scales.as_ptr().add(scale_base + panel * 16),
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
                    p_scales_ptr,
                    alpha_ptr,
                    values.data.as_ptr().add(block_base + panel * 512),
                    values.scales.as_ptr().add(scale_base + panel * 16),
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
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
    use std::arch::x86_64::{
        _mm512_cvtepi32_ps, _mm512_dpbusd_epi32, _mm512_fmadd_ps, _mm512_loadu_ps,
        _mm512_loadu_si512, _mm512_mul_ps, _mm512_set1_epi32, _mm512_set1_ps, _mm512_setzero_si512,
        _mm512_storeu_ps,
    };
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
            let v0 = _mm512_loadu_si512(vp as *const std::arch::x86_64::__m512i);
            let v1 = _mm512_loadu_si512(vp.add(512) as *const std::arch::x86_64::__m512i);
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
        let scale0 = _mm512_loadu_ps(scale_v);
        let scale1 = _mm512_loadu_ps(scale_v.add(16));
        let finish =
            |acc0: std::arch::x86_64::__m512i, acc1: std::arch::x86_64::__m512i, row: usize| {
                if row >= valid_rows {
                    return;
                }
                let sp = _mm512_set1_ps(*p_scales.add(row));
                let alpha = _mm512_set1_ps(*row_alphas.add(row));
                let val0 = _mm512_mul_ps(_mm512_cvtepi32_ps(acc0), _mm512_mul_ps(scale0, sp));
                let val1 = _mm512_mul_ps(_mm512_cvtepi32_ps(acc1), _mm512_mul_ps(scale1, sp));
                let dst0 = out.add(row * out_stride);
                let dst1 = dst0.add(16);
                let old0 = _mm512_loadu_ps(dst0);
                let old1 = _mm512_loadu_ps(dst1);
                _mm512_storeu_ps(dst0, _mm512_fmadd_ps(old0, alpha, val0));
                _mm512_storeu_ps(dst1, _mm512_fmadd_ps(old1, alpha, val1));
            };
        finish(a00, a01, 0);
        finish(a10, a11, 1);
        finish(a20, a21, 2);
        finish(a30, a31, 3);
        finish(a40, a41, 4);
        finish(a50, a51, 5);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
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
    use std::arch::x86_64::{
        _mm512_cvtepi32_ps, _mm512_dpbusd_epi32, _mm512_fmadd_ps, _mm512_loadu_ps,
        _mm512_loadu_si512, _mm512_mask_storeu_ps, _mm512_maskz_loadu_ps, _mm512_mul_ps,
        _mm512_set1_epi32, _mm512_set1_ps, _mm512_setzero_si512, _mm512_storeu_ps,
    };
    unsafe {
        assert!(
            valid_cols > 0 && valid_cols <= 16,
            "INT8 PV output tail width"
        );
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
            let v = _mm512_loadu_si512(vp as *const std::arch::x86_64::__m512i);
            vp = vp.add(64);
            let a0 = _mm512_set1_epi32(std::ptr::read_unaligned(p0 as *const u32) as i32);
            let a1 = _mm512_set1_epi32(std::ptr::read_unaligned(p1 as *const u32) as i32);
            let a2 = _mm512_set1_epi32(std::ptr::read_unaligned(p2 as *const u32) as i32);
            let a3 = _mm512_set1_epi32(std::ptr::read_unaligned(p3 as *const u32) as i32);
            let a4 = _mm512_set1_epi32(std::ptr::read_unaligned(p4 as *const u32) as i32);
            let a5 = _mm512_set1_epi32(std::ptr::read_unaligned(p5 as *const u32) as i32);
            p0 = p0.add(4);
            p1 = p1.add(4);
            p2 = p2.add(4);
            p3 = p3.add(4);
            p4 = p4.add(4);
            p5 = p5.add(4);
            c0 = _mm512_dpbusd_epi32(c0, a0, v);
            c1 = _mm512_dpbusd_epi32(c1, a1, v);
            c2 = _mm512_dpbusd_epi32(c2, a2, v);
            c3 = _mm512_dpbusd_epi32(c3, a3, v);
            c4 = _mm512_dpbusd_epi32(c4, a4, v);
            c5 = _mm512_dpbusd_epi32(c5, a5, v);
        }
        let scale_v_vec = _mm512_loadu_ps(scale_v);
        let mask = if valid_cols == 16 {
            u16::MAX
        } else {
            ((1u32 << valid_cols) - 1) as u16
        };
        let finish = |acc: std::arch::x86_64::__m512i, row: usize| {
            if row >= valid_rows {
                return;
            }
            let scale_p = *p_scales.add(row);
            let values = _mm512_mul_ps(
                _mm512_cvtepi32_ps(acc),
                _mm512_mul_ps(scale_v_vec, _mm512_set1_ps(scale_p)),
            );
            let alpha = _mm512_set1_ps(*row_alphas.add(row));
            let dst = out.add(row * out_stride);
            let existing = if valid_cols == 16 {
                _mm512_loadu_ps(dst)
            } else {
                _mm512_maskz_loadu_ps(mask, dst)
            };
            let sum = _mm512_fmadd_ps(existing, alpha, values);
            if valid_cols == 16 {
                _mm512_storeu_ps(dst, sum);
            } else {
                _mm512_mask_storeu_ps(dst, mask, sum);
            }
        };
        finish(c0, 0);
        finish(c1, 1);
        finish(c2, 2);
        finish(c3, 3);
        finish(c4, 4);
        finish(c5, 5);
    }
}

#[allow(clippy::too_many_arguments)]
fn attention_values_impl(
    probabilities: &[f32],
    probability_stride: usize,
    v: &[f32],
    v_stride: usize,
    v_head_offset: usize,
    head_dim: usize,
    queries: usize,
    keys: usize,
    out: &mut [f32],
    out_stride: usize,
    out_head_offset: usize,
    accumulate: bool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx512_vnni_supported() {
            unsafe {
                attention_values_avx512(
                    probabilities,
                    probability_stride,
                    v,
                    v_stride,
                    v_head_offset,
                    head_dim,
                    queries,
                    keys,
                    out,
                    out_stride,
                    out_head_offset,
                    accumulate,
                );
            }
            return;
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                attention_values_avx2(
                    probabilities,
                    probability_stride,
                    v,
                    v_stride,
                    v_head_offset,
                    head_dim,
                    queries,
                    keys,
                    out,
                    out_stride,
                    out_head_offset,
                    accumulate,
                );
            }
            return;
        }
    }
    for qi in 0..queries {
        let out_row = &mut out
            [qi * out_stride + out_head_offset..qi * out_stride + out_head_offset + head_dim];
        if !accumulate {
            out_row.fill(0.0);
        }
        for kj in 0..keys {
            let probability = probabilities[qi * probability_stride + kj];
            if probability == 0.0 {
                continue;
            }
            let v_row = &v[kj * v_stride + v_head_offset..kj * v_stride + v_head_offset + head_dim];
            for d in 0..head_dim {
                out_row[d] += probability * v_row[d];
            }
        }
    }
}

/// Optional mask information for [`attention_online`].
///
/// `valid` is indexed by key row; `q_positions` / `k_positions` are indexed by query / key row and are
/// used with `window` for the sliding-window mask.
#[derive(Clone, Copy)]
pub struct AttentionMask<'a> {
    pub valid: Option<&'a [u8]>,
    pub q_positions: Option<&'a [usize]>,
    pub k_positions: Option<&'a [usize]>,
    pub window: Option<usize>,
    pub int8_qk: bool,
}

/// Scratch length required by [`attention_online`] for a query block and head dimension.
pub fn attention_scratch_len(queries: usize, head_dim: usize) -> usize {
    const KEY_BLOCK: usize = 32;
    queries * KEY_BLOCK + head_dim * KEY_BLOCK
}

impl AttentionMask<'_> {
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

/// Per-row maxima for a row-major block.
pub fn row_maxes(values: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    assert_eq!(values.len(), rows * cols, "row maxima shape");
    assert!(out.len() >= rows, "row maxima output");
    if rows == 0 || cols == 0 {
        out[..rows].fill(f32::NEG_INFINITY);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                row_maxes_avx2(values, rows, cols, out);
            }
            return;
        }
    }
    for qi in 0..rows {
        let row = &values[qi * cols..(qi + 1) * cols];
        out[qi] = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn row_maxes_avx2(values: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    use std::arch::x86_64::{_mm256_loadu_ps, _mm256_max_ps, _mm256_set1_ps};
    unsafe {
        let chunks = cols / 8;
        for qi in 0..rows {
            let row = &values[qi * cols..(qi + 1) * cols];
            let ptr = row.as_ptr();
            let mut best = _mm256_set1_ps(f32::NEG_INFINITY);
            for chunk in 0..chunks {
                best = _mm256_max_ps(best, _mm256_loadu_ps(ptr.add(chunk * 8)));
            }
            let mut max = hmax256(best);
            for &value in &row[chunks * 8..] {
                max = max.max(value);
            }
            *out.get_unchecked_mut(qi) = max;
        }
    }
}

/// Flash-style single-pass attention over one query block using an online softmax.
///
/// This avoids materializing a full `queries × keys` score matrix and processes keys in cache-sized
/// blocks, reusing the K/V blocks across the query block. `scratch` must hold at least
/// `queries * key_block` floats where `key_block` is at most 32.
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
        scale,
        mask,
        out,
        out_stride,
        out_head_offset,
        scratch,
        int8_scratch,
    );
}

/// Like [`attention_online`], but reads K from a full-sequence transpose-pack shared across
/// query blocks (`packed_keys` stride equals the padded key count).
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
    scale: f32,
    mask: AttentionMask<'_>,
    out: &mut [f32],
    out_stride: usize,
    out_head_offset: usize,
    scratch: &mut [f32],
    int8_scratch: &mut Int8AttentionScratch,
) {
    const MAX_QUERY_BLOCK: usize = 32;
    assert!(head_dim > 0, "attention head_dim must be positive");
    assert!(
        queries <= MAX_QUERY_BLOCK,
        "attention query block too large"
    );
    if queries == 0 || keys == 0 {
        return;
    }
    if let Some(valid) = mask.valid {
        assert!(valid.len() >= keys, "attention valid mask bounds");
    }
    if let Some(window) = mask.window {
        assert!(window > 0, "attention window must be positive");
        assert!(
            mask.q_positions
                .is_some_and(|positions| positions.len() >= queries),
            "attention sliding q positions"
        );
        assert!(
            mask.k_positions
                .is_some_and(|positions| positions.len() >= keys),
            "attention sliding k positions"
        );
    }
    assert!(q_stride >= q_head_offset + head_dim, "attention q stride");
    assert!(
        queries == 0 || q.len() >= (queries - 1) * q_stride + q_head_offset + head_dim,
        "attention q bounds"
    );
    assert!(k_stride >= k_head_offset + head_dim, "attention k stride");
    assert!(v_stride >= v_head_offset + head_dim, "attention v stride");
    assert!(
        keys == 0 || k.len() >= (keys - 1) * k_stride + k_head_offset + head_dim,
        "attention k bounds"
    );
    assert!(
        keys == 0 || v.len() >= (keys - 1) * v_stride + v_head_offset + head_dim,
        "attention v bounds"
    );
    assert!(
        out_stride >= out_head_offset + head_dim,
        "attention out stride"
    );
    assert!(
        out.len() >= (queries - 1) * out_stride + out_head_offset + head_dim,
        "attention output bounds"
    );

    // A 32-key tile keeps K+V in L2 for the widest (512-dim) head; smaller heads also benefit
    // from the lower per-block call/accumulation overhead.
    let key_block = 32usize;
    let score_scratch_len = queries * key_block;
    assert!(
        scratch.len() >= score_scratch_len + head_dim * key_block,
        "online attention scratch too small: need {}, got {}",
        score_scratch_len + head_dim * key_block,
        scratch.len()
    );
    let use_int8 = mask.int8_qk && avx512_vnni_supported() && head_dim % 4 == 0;
    let prepacked_fp32 = match prepacked_keys {
        Some(PrepackedKeys::Fp32 { data, stride }) => Some((data, stride)),
        _ => None,
    };
    let prepacked_int8 = match prepacked_keys {
        Some(PrepackedKeys::Int8(keys)) if use_int8 => Some(keys),
        _ => None,
    };
    let prepacked_values = prepacked_values.filter(|_| use_int8);
    let use_int8_pv = prepacked_values.is_some();
    if use_int8 {
        let _profile = crate::profile::scope(crate::profile::Phase::AttentionQuant);
        quantize_attention_queries(q, q_stride, q_head_offset, head_dim, queries, int8_scratch);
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
    let mut row_max = [f32::NEG_INFINITY; MAX_QUERY_BLOCK];
    let mut row_sum = [0.0f32; MAX_QUERY_BLOCK];
    let mut row_alpha = [1.0f32; MAX_QUERY_BLOCK];
    let mut exp_shifts = [0.0f32; MAX_QUERY_BLOCK];
    let mut exp_active = [false; MAX_QUERY_BLOCK];
    let mut block_sums = [0.0f32; MAX_QUERY_BLOCK];
    let mut block_maxes = [f32::NEG_INFINITY; MAX_QUERY_BLOCK];
    let (q_min_position, q_max_position) = if mask.window.is_some() {
        let q_positions = mask.q_positions.expect("sliding mask q positions");
        let mut low = q_positions[0];
        let mut high = q_positions[0];
        for &position in &q_positions[1..queries] {
            low = low.min(position);
            high = high.max(position);
        }
        (low, high)
    } else {
        (0usize, 0usize)
    };

    let mut key_start = 0usize;
    while key_start < keys {
        let key_count = (keys - key_start).min(key_block);
        let valid_keys = mask
            .valid
            .map(|valid| &valid[key_start..key_start + key_count]);
        let valid_any = valid_keys.is_none_or(|valid| valid.iter().any(|&value| value != 0));
        if !valid_any {
            key_start += key_count;
            continue;
        }
        let valid_all = valid_keys.is_none_or(|valid| valid.iter().all(|&value| value != 0));
        let mut window_all = true;
        if let Some(window) = mask.window {
            let k_positions = mask.k_positions.expect("sliding mask k positions");
            let mut k_min = k_positions[key_start];
            let mut k_max = k_min;
            for &position in &k_positions[key_start + 1..key_start + key_count] {
                k_min = k_min.min(position);
                k_max = k_max.max(position);
            }
            let max_distance = q_max_position
                .saturating_sub(k_min)
                .max(k_max.saturating_sub(q_min_position));
            if max_distance > window {
                let min_distance = if q_max_position < k_min {
                    k_min - q_max_position
                } else if k_max < q_min_position {
                    q_min_position - k_max
                } else {
                    0
                };
                if min_distance > window {
                    key_start += key_count;
                    continue;
                }
                window_all = false;
            }
        }
        let need_mask = !valid_all || !window_all;
        if use_int8 && prepacked_int8.is_none() {
            let _profile = crate::profile::scope(crate::profile::Phase::AttentionQuant);
            let panels = attention_key_panels(key_count);
            let bytes = panels * attention_key_panel_bytes(head_dim);
            int8_scratch.k_packed.resize(bytes, 128);
            int8_scratch.k_scales.resize(panels, 0.0);
            let k_block = &k[key_start * k_stride..];
            let Int8AttentionScratch {
                k_packed,
                k_scales,
                k_mean,
                ..
            } = &mut *int8_scratch;
            pack_key_panels_with_mean(
                k_block,
                k_stride,
                k_head_offset,
                head_dim,
                key_count,
                valid_keys,
                &k_mean[..head_dim],
                panels,
                &mut k_packed[..bytes],
                &mut k_scales[..panels],
            );
        }
        let (score_scratch, k_scratch) = scratch.split_at_mut(score_scratch_len);
        let score_block = &mut score_scratch[..queries * key_count];
        {
            let _profile = crate::profile::scope(crate::profile::Phase::AttentionScores);
            if use_int8 {
                if let Some(keys8) = prepacked_int8 {
                    assert_eq!(key_start % 16, 0, "INT8 prepacked key alignment");
                    let panel_offset = key_start / 16;
                    attention_scores_int8_panels(
                        &int8_scratch.q_i8,
                        head_dim,
                        &int8_scratch.q_scales,
                        &int8_scratch.q_sums,
                        keys8.data,
                        keys8.scales,
                        panel_offset,
                        head_dim,
                        queries,
                        key_count,
                        score_block,
                        key_count,
                    );
                } else {
                    attention_scores_int8_panels(
                        &int8_scratch.q_i8,
                        head_dim,
                        &int8_scratch.q_scales,
                        &int8_scratch.q_sums,
                        &int8_scratch.k_packed,
                        &int8_scratch.k_scales,
                        0,
                        head_dim,
                        queries,
                        key_count,
                        score_block,
                        key_count,
                    );
                }
            } else if let Some((packed_keys, packed_key_stride)) = prepacked_fp32 {
                attention_scores_prepacked(
                    q,
                    q_stride,
                    q_head_offset,
                    packed_keys,
                    key_start,
                    packed_key_stride,
                    head_dim,
                    queries,
                    key_count,
                    score_block,
                    key_count,
                );
            } else {
                attention_scores_packed(
                    q,
                    q_stride,
                    q_head_offset,
                    &k[key_start * k_stride..],
                    k_stride,
                    k_head_offset,
                    head_dim,
                    queries,
                    key_count,
                    score_block,
                    key_count,
                    k_scratch,
                );
            }
        }

        if !need_mask {
            if scale != 1.0 {
                for score in score_block.iter_mut() {
                    *score *= scale;
                }
            }
            row_maxes(score_block, queries, key_count, &mut block_maxes[..queries]);
        }
        for qi in 0..queries {
            let mut block_max = block_maxes[qi];
            if need_mask {
                let score_row = &mut score_block[qi * key_count..(qi + 1) * key_count];
                block_max = f32::NEG_INFINITY;
                for (kj, score) in score_row.iter_mut().enumerate() {
                    if mask.allows(qi, key_start + kj) {
                        if scale != 1.0 {
                            *score *= scale;
                        }
                        block_max = block_max.max(*score);
                    } else {
                        *score = f32::NEG_INFINITY;
                    }
                }
            }
            block_maxes[qi] = block_max;
            exp_active[qi] = block_max != f32::NEG_INFINITY;
            if !exp_active[qi] {
                row_alpha[qi] = 1.0;
                continue;
            }
            let old_max = row_max[qi];
            let new_max = if old_max == f32::NEG_INFINITY {
                block_max
            } else {
                old_max.max(block_max)
            };
            let alpha = if old_max == f32::NEG_INFINITY {
                0.0
            } else if old_max == new_max {
                1.0
            } else {
                (old_max - new_max).exp()
            };
            row_alpha[qi] = alpha;
            row_max[qi] = new_max;
            exp_shifts[qi] = new_max;
        }
        {
            let _profile = crate::profile::scope(crate::profile::Phase::AttentionSoftmax);
            if use_int8_pv {
                prepare_probability_quant_buffers(queries, int8_scratch);
                let Int8AttentionScratch { p_u8, p_scales, .. } = &mut *int8_scratch;
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    exp_rows_quant_u8_avx512(
                        score_block,
                        queries,
                        key_count,
                        &exp_shifts[..queries],
                        &block_maxes[..queries],
                        &exp_active[..queries],
                        p_u8,
                        p_scales,
                        &mut block_sums[..queries],
                    );
                }
                #[cfg(not(target_arch = "x86_64"))]
                unreachable!("use_int8_pv requires AVX512 VNNI");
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
                }

                for qi in 0..queries {
                    let alpha = row_alpha[qi];
                    if alpha != 1.0 && alpha != 0.0 {
                        let row = &mut out[qi * out_stride + out_head_offset
                            ..qi * out_stride + out_head_offset + head_dim];
                        for value in row.iter_mut() {
                            *value *= alpha;
                        }
                    }
                }
            }
        }
        {
            let _profile = crate::profile::scope(crate::profile::Phase::AttentionValues);
            if use_int8_pv {
                let values = prepacked_values.expect("prepacked INT8 values");
                attention_values_int8_add(
                    &int8_scratch.p_u8,
                    &int8_scratch.p_scales,
                    &row_alpha[..queries],
                    values,
                    key_start / 32,
                    head_dim,
                    queries,
                    key_count,
                    out,
                    out_stride,
                    out_head_offset,
                );
            } else {
                attention_values_add(
                    score_block,
                    key_count,
                    &v[key_start * v_stride..(key_start + key_count) * v_stride],
                    v_stride,
                    v_head_offset,
                    head_dim,
                    queries,
                    key_count,
                    out,
                    out_stride,
                    out_head_offset,
                );
            }
        }
        key_start += key_count;
    }

    for qi in 0..queries {
        let row = &mut out
            [qi * out_stride + out_head_offset..qi * out_stride + out_head_offset + head_dim];
        let sum = row_sum[qi];
        if sum > 0.0 && sum.is_finite() {
            let inv = 1.0 / sum;
            for value in row.iter_mut() {
                *value *= inv;
            }
        } else {
            row.fill(0.0);
        }
    }
}

/// Vectorized exp and row sums for a block of score rows.
///
/// `active[qi] == false` means the row had no allowed keys in this block; its values are zeroed
/// and its sum is zero. Masked `-inf` entries contribute exactly zero.
pub fn exp_rows_in_place(
    values: &mut [f32],
    rows: usize,
    cols: usize,
    shifts: &[f32],
    active: &[bool],
    sums: &mut [f32],
) {
    assert_eq!(values.len(), rows * cols, "exp rows shape");
    assert!(shifts.len() >= rows, "exp row shifts");
    assert!(active.len() >= rows, "exp row active");
    assert!(sums.len() >= rows, "exp row sums");
    if rows == 0 || cols == 0 {
        sums[..rows].fill(0.0);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                exp_rows_avx2(values, rows, cols, shifts, active, sums);
            }
            return;
        }
    }
    for qi in 0..rows {
        let row = &mut values[qi * cols..(qi + 1) * cols];
        if !active[qi] {
            row.fill(0.0);
            sums[qi] = 0.0;
            continue;
        }
        let shift = shifts[qi];
        let mut sum = 0.0f32;
        for value in row.iter_mut() {
            if *value == f32::NEG_INFINITY {
                *value = 0.0;
            } else {
                *value = (*value - shift).exp();
                sum += *value;
            }
        }
        sums[qi] = sum;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_rows_avx2(
    values: &mut [f32],
    rows: usize,
    cols: usize,
    shifts: &[f32],
    active: &[bool],
    sums: &mut [f32],
) {
    use std::arch::x86_64::{
        _CMP_EQ_OQ, _mm256_add_ps, _mm256_blendv_ps, _mm256_cmp_ps, _mm256_loadu_ps,
        _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps, _mm256_sub_ps,
    };
    unsafe {
        let sentinel = _mm256_set1_ps(-1.0e30f32);
        let neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
        let zero = _mm256_setzero_ps();
        for qi in 0..rows {
            let row = &mut values[qi * cols..(qi + 1) * cols];
            if !active[qi] {
                row.fill(0.0);
                sums[qi] = 0.0;
                continue;
            }
            let ptr = row.as_mut_ptr();
            let shift = _mm256_set1_ps(shifts[qi]);
            let mut sum_v = zero;
            let chunks = cols / 8;
            for chunk in 0..chunks {
                let offset = chunk * 8;
                let x = _mm256_loadu_ps(ptr.add(offset));
                let is_masked = _mm256_cmp_ps(x, neg_inf, _CMP_EQ_OQ);
                let x = _mm256_blendv_ps(x, sentinel, is_masked);
                let e = fast_exp_avx2(_mm256_sub_ps(x, shift));
                let e = _mm256_blendv_ps(e, zero, is_masked);
                _mm256_storeu_ps(ptr.add(offset), e);
                sum_v = _mm256_add_ps(sum_v, e);
            }
            let mut sum = hsum256(sum_v);
            let shift_scalar = shifts[qi];
            for value in row[chunks * 8..].iter_mut() {
                if *value == f32::NEG_INFINITY {
                    *value = 0.0;
                } else {
                    *value = (*value - shift_scalar).exp();
                    sum += *value;
                }
            }
            sums[qi] = sum;
        }
    }
}

/// In-place `values[i] = exp(values[i] - subtract)`, treating `-inf` as masked (zero).
pub fn exp_in_place(values: &mut [f32], subtract: f32) {
    if values.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                exp_in_place_avx2(values, subtract);
            }
            return;
        }
    }
    for value in values.iter_mut() {
        if *value == f32::NEG_INFINITY {
            *value = 0.0;
        } else {
            *value = (*value - subtract).exp();
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_in_place_avx2(values: &mut [f32], subtract: f32) {
    use std::arch::x86_64::{_mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps, _mm256_sub_ps};
    unsafe {
        let count = values.len();
        let ptr = values.as_mut_ptr();
        let shift = _mm256_set1_ps(subtract);
        let masked = _mm256_set1_ps(-1.0e30f32);
        let chunks = count / 8;
        let mut chunk = 0usize;
        while chunk < chunks {
            let offset = chunk * 8;
            let mut x = _mm256_loadu_ps(ptr.add(offset));
            // Replace masked (-inf) lanes with a finite sentinel before exp; they underflow to zero.
            let is_masked = {
                use std::arch::x86_64::{_CMP_EQ_OQ, _mm256_cmp_ps};
                _mm256_cmp_ps(x, _mm256_set1_ps(f32::NEG_INFINITY), _CMP_EQ_OQ)
            };
            x = {
                use std::arch::x86_64::_mm256_blendv_ps;
                _mm256_blendv_ps(x, masked, is_masked)
            };
            let x = _mm256_sub_ps(x, shift);
            _mm256_storeu_ps(ptr.add(offset), fast_exp_avx2(x));
            chunk += 1;
        }
        for i in chunks * 8..count {
            let value = *ptr.add(i);
            *ptr.add(i) = if value == f32::NEG_INFINITY {
                0.0
            } else {
                (value - subtract).exp()
            };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
unsafe fn attention_values_avx512(
    probabilities: &[f32],
    probability_stride: usize,
    v: &[f32],
    v_stride: usize,
    v_head_offset: usize,
    head_dim: usize,
    queries: usize,
    keys: usize,
    out: &mut [f32],
    out_stride: usize,
    out_head_offset: usize,
    accumulate: bool,
) {
    unsafe {
        let probs_ptr = probabilities.as_ptr();
        let v_ptr = v.as_ptr().add(v_head_offset);
        let out_ptr = out.as_mut_ptr();
        let mut qi = 0usize;
        while qi < queries {
            let rows = (queries - qi).min(8);
            let p0 = probs_ptr.add(qi * probability_stride);
            let p1 = if rows > 1 {
                probs_ptr.add((qi + 1) * probability_stride)
            } else {
                p0
            };
            let p2 = if rows > 2 {
                probs_ptr.add((qi + 2) * probability_stride)
            } else {
                p0
            };
            let p3 = if rows > 3 {
                probs_ptr.add((qi + 3) * probability_stride)
            } else {
                p0
            };
            let p4 = if rows > 4 {
                probs_ptr.add((qi + 4) * probability_stride)
            } else {
                p0
            };
            let p5 = if rows > 5 {
                probs_ptr.add((qi + 5) * probability_stride)
            } else {
                p0
            };
            let p6 = if rows > 6 {
                probs_ptr.add((qi + 6) * probability_stride)
            } else {
                p0
            };
            let p7 = if rows > 7 {
                probs_ptr.add((qi + 7) * probability_stride)
            } else {
                p0
            };
            let mut d = 0usize;
            while d + 32 <= head_dim {
                pv_8x32_avx512(
                    p0,
                    p1,
                    p2,
                    p3,
                    p4,
                    p5,
                    p6,
                    p7,
                    v_ptr.add(d),
                    v_stride,
                    keys,
                    out_ptr.add(qi * out_stride + out_head_offset + d),
                    out_stride,
                    accumulate,
                    rows,
                );
                d += 32;
            }
            if d + 16 <= head_dim {
                pv_8x16_avx512(
                    p0,
                    p1,
                    p2,
                    p3,
                    p4,
                    p5,
                    p6,
                    p7,
                    v_ptr.add(d),
                    v_stride,
                    keys,
                    out_ptr.add(qi * out_stride + out_head_offset + d),
                    out_stride,
                    accumulate,
                    rows,
                    16,
                );
                d += 16;
            }
            if d < head_dim {
                pv_8x16_avx512(
                    p0,
                    p1,
                    p2,
                    p3,
                    p4,
                    p5,
                    p6,
                    p7,
                    v_ptr.add(d),
                    v_stride,
                    keys,
                    out_ptr.add(qi * out_stride + out_head_offset + d),
                    out_stride,
                    accumulate,
                    rows,
                    head_dim - d,
                );
            }
            qi += 8;
        }
    }
}

#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn pv_8x32_avx512(
    p0: *const f32,
    p1: *const f32,
    p2: *const f32,
    p3: *const f32,
    p4: *const f32,
    p5: *const f32,
    p6: *const f32,
    p7: *const f32,
    v: *const f32,
    v_stride: usize,
    keys: usize,
    out: *mut f32,
    out_stride: usize,
    accumulate: bool,
    valid_rows: usize,
) {
    use std::arch::x86_64::{
        _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_set1_ps, _mm512_setzero_ps, _mm512_storeu_ps,
    };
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
            let q0 = _mm512_set1_ps(*p0.add(kj));
            a00 = _mm512_fmadd_ps(q0, v0, a00);
            a01 = _mm512_fmadd_ps(q0, v1, a01);
            let q1 = _mm512_set1_ps(*p1.add(kj));
            a10 = _mm512_fmadd_ps(q1, v0, a10);
            a11 = _mm512_fmadd_ps(q1, v1, a11);
            let q2 = _mm512_set1_ps(*p2.add(kj));
            a20 = _mm512_fmadd_ps(q2, v0, a20);
            a21 = _mm512_fmadd_ps(q2, v1, a21);
            let q3 = _mm512_set1_ps(*p3.add(kj));
            a30 = _mm512_fmadd_ps(q3, v0, a30);
            a31 = _mm512_fmadd_ps(q3, v1, a31);
            let q4 = _mm512_set1_ps(*p4.add(kj));
            a40 = _mm512_fmadd_ps(q4, v0, a40);
            a41 = _mm512_fmadd_ps(q4, v1, a41);
            let q5 = _mm512_set1_ps(*p5.add(kj));
            a50 = _mm512_fmadd_ps(q5, v0, a50);
            a51 = _mm512_fmadd_ps(q5, v1, a51);
            let q6 = _mm512_set1_ps(*p6.add(kj));
            a60 = _mm512_fmadd_ps(q6, v0, a60);
            a61 = _mm512_fmadd_ps(q6, v1, a61);
            let q7 = _mm512_set1_ps(*p7.add(kj));
            a70 = _mm512_fmadd_ps(q7, v0, a70);
            a71 = _mm512_fmadd_ps(q7, v1, a71);
        }
        macro_rules! store_row {
            ($r:expr, $a0:ident, $a1:ident) => {
                if valid_rows > $r {
                    _mm512_storeu_ps(out.add($r * out_stride), $a0);
                    _mm512_storeu_ps(out.add($r * out_stride + 16), $a1);
                }
            };
        }
        store_row!(0, a00, a01);
        store_row!(1, a10, a11);
        store_row!(2, a20, a21);
        store_row!(3, a30, a31);
        store_row!(4, a40, a41);
        store_row!(5, a50, a51);
        store_row!(6, a60, a61);
        store_row!(7, a70, a71);
    }
}

#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn pv_8x16_avx512(
    p0: *const f32,
    p1: *const f32,
    p2: *const f32,
    p3: *const f32,
    p4: *const f32,
    p5: *const f32,
    p6: *const f32,
    p7: *const f32,
    v: *const f32,
    v_stride: usize,
    keys: usize,
    out: *mut f32,
    out_stride: usize,
    accumulate: bool,
    valid_rows: usize,
    cols: usize,
) {
    use std::arch::x86_64::{
        __mmask16, _mm512_fmadd_ps, _mm512_mask_storeu_ps, _mm512_maskz_loadu_ps, _mm512_set1_ps,
        _mm512_setzero_ps,
    };
    unsafe {
        assert!(cols > 0 && cols <= 16, "AVX512 PV tail width");
        let mask: __mmask16 = if cols == 16 {
            u16::MAX
        } else {
            ((1u32 << cols) - 1) as u16
        };
        let zero = _mm512_setzero_ps();
        macro_rules! init_row {
            ($r:expr, $a:ident) => {
                let mut $a = if accumulate && valid_rows > $r {
                    _mm512_maskz_loadu_ps(mask, out.add($r * out_stride))
                } else {
                    zero
                };
            };
        }
        init_row!(0, a0);
        init_row!(1, a1);
        init_row!(2, a2);
        init_row!(3, a3);
        init_row!(4, a4);
        init_row!(5, a5);
        init_row!(6, a6);
        init_row!(7, a7);
        let mut vp = v;
        for kj in 0..keys {
            let v0 = _mm512_maskz_loadu_ps(mask, vp);
            vp = vp.add(v_stride);
            let q0 = _mm512_set1_ps(*p0.add(kj));
            a0 = _mm512_fmadd_ps(q0, v0, a0);
            let q1 = _mm512_set1_ps(*p1.add(kj));
            a1 = _mm512_fmadd_ps(q1, v0, a1);
            let q2 = _mm512_set1_ps(*p2.add(kj));
            a2 = _mm512_fmadd_ps(q2, v0, a2);
            let q3 = _mm512_set1_ps(*p3.add(kj));
            a3 = _mm512_fmadd_ps(q3, v0, a3);
            let q4 = _mm512_set1_ps(*p4.add(kj));
            a4 = _mm512_fmadd_ps(q4, v0, a4);
            let q5 = _mm512_set1_ps(*p5.add(kj));
            a5 = _mm512_fmadd_ps(q5, v0, a5);
            let q6 = _mm512_set1_ps(*p6.add(kj));
            a6 = _mm512_fmadd_ps(q6, v0, a6);
            let q7 = _mm512_set1_ps(*p7.add(kj));
            a7 = _mm512_fmadd_ps(q7, v0, a7);
        }
        macro_rules! store_row {
            ($r:expr, $a:ident) => {
                if valid_rows > $r {
                    _mm512_mask_storeu_ps(out.add($r * out_stride), mask, $a);
                }
            };
        }
        store_row!(0, a0);
        store_row!(1, a1);
        store_row!(2, a2);
        store_row!(3, a3);
        store_row!(4, a4);
        store_row!(5, a5);
        store_row!(6, a6);
        store_row!(7, a7);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn attention_values_avx2(
    probabilities: &[f32],
    probability_stride: usize,
    v: &[f32],
    v_stride: usize,
    v_head_offset: usize,
    head_dim: usize,
    queries: usize,
    keys: usize,
    out: &mut [f32],
    out_stride: usize,
    out_head_offset: usize,
    accumulate: bool,
) {
    unsafe {
        let probs_ptr = probabilities.as_ptr();
        let v_ptr = v.as_ptr().add(v_head_offset);
        let out_ptr = out.as_mut_ptr();
        let mut qi = 0usize;
        while qi + 4 <= queries {
            let mut d = 0usize;
            while d + 16 <= head_dim {
                pv_4x16(
                    probs_ptr.add(qi * probability_stride),
                    probability_stride,
                    v_ptr.add(d),
                    v_stride,
                    keys,
                    out_ptr.add(qi * out_stride + out_head_offset + d),
                    out_stride,
                    accumulate,
                );
                d += 16;
            }
            if d + 8 <= head_dim {
                pv_4x8(
                    probs_ptr.add(qi * probability_stride),
                    probability_stride,
                    v_ptr.add(d),
                    v_stride,
                    keys,
                    out_ptr.add(qi * out_stride + out_head_offset + d),
                    out_stride,
                    accumulate,
                );
                d += 8;
            }
            while d < head_dim {
                for r in 0..4 {
                    let dst = (qi + r) * out_stride + out_head_offset + d;
                    let mut sum = if accumulate {
                        *out_ptr.add(dst)
                    } else {
                        0.0f32
                    };
                    for kj in 0..keys {
                        sum += *probs_ptr.add((qi + r) * probability_stride + kj)
                            * *v_ptr.add(kj * v_stride + d);
                    }
                    *out_ptr.add(dst) = sum;
                }
                d += 1;
            }
            qi += 4;
        }
        while qi < queries {
            let out_row = std::slice::from_raw_parts_mut(
                out_ptr.add(qi * out_stride + out_head_offset),
                head_dim,
            );
            if !accumulate {
                out_row.fill(0.0);
            }
            for kj in 0..keys {
                let probability = *probs_ptr.add(qi * probability_stride + kj);
                if probability == 0.0 {
                    continue;
                }
                let v_row = std::slice::from_raw_parts(v_ptr.add(kj * v_stride), head_dim);
                axpy_avx2(out_row, v_row, probability);
            }
            qi += 1;
        }
    }
}

#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pv_4x16(
    probabilities: *const f32,
    probability_stride: usize,
    v: *const f32,
    v_stride: usize,
    keys: usize,
    out: *mut f32,
    out_stride: usize,
    accumulate: bool,
) {
    use std::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };
    unsafe {
        let mut a00 = if accumulate {
            _mm256_loadu_ps(out)
        } else {
            _mm256_setzero_ps()
        };
        let mut a01 = if accumulate {
            _mm256_loadu_ps(out.add(8))
        } else {
            _mm256_setzero_ps()
        };
        let mut a10 = if accumulate {
            _mm256_loadu_ps(out.add(out_stride))
        } else {
            _mm256_setzero_ps()
        };
        let mut a11 = if accumulate {
            _mm256_loadu_ps(out.add(out_stride + 8))
        } else {
            _mm256_setzero_ps()
        };
        let mut a20 = if accumulate {
            _mm256_loadu_ps(out.add(2 * out_stride))
        } else {
            _mm256_setzero_ps()
        };
        let mut a21 = if accumulate {
            _mm256_loadu_ps(out.add(2 * out_stride + 8))
        } else {
            _mm256_setzero_ps()
        };
        let mut a30 = if accumulate {
            _mm256_loadu_ps(out.add(3 * out_stride))
        } else {
            _mm256_setzero_ps()
        };
        let mut a31 = if accumulate {
            _mm256_loadu_ps(out.add(3 * out_stride + 8))
        } else {
            _mm256_setzero_ps()
        };
        let p_row0 = probabilities;
        let p_row1 = probabilities.add(probability_stride);
        let p_row2 = probabilities.add(2 * probability_stride);
        let p_row3 = probabilities.add(3 * probability_stride);
        let mut vp = v;
        for kj in 0..keys {
            let v0 = _mm256_loadu_ps(vp);
            let v1 = _mm256_loadu_ps(vp.add(8));
            vp = vp.add(v_stride);
            let p0 = _mm256_set1_ps(*p_row0.add(kj));
            a00 = _mm256_fmadd_ps(p0, v0, a00);
            a01 = _mm256_fmadd_ps(p0, v1, a01);
            let p1 = _mm256_set1_ps(*p_row1.add(kj));
            a10 = _mm256_fmadd_ps(p1, v0, a10);
            a11 = _mm256_fmadd_ps(p1, v1, a11);
            let p2 = _mm256_set1_ps(*p_row2.add(kj));
            a20 = _mm256_fmadd_ps(p2, v0, a20);
            a21 = _mm256_fmadd_ps(p2, v1, a21);
            let p3 = _mm256_set1_ps(*p_row3.add(kj));
            a30 = _mm256_fmadd_ps(p3, v0, a30);
            a31 = _mm256_fmadd_ps(p3, v1, a31);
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

#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pv_4x8(
    probabilities: *const f32,
    probability_stride: usize,
    v: *const f32,
    v_stride: usize,
    keys: usize,
    out: *mut f32,
    out_stride: usize,
    accumulate: bool,
) {
    use std::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };
    unsafe {
        let mut a0 = if accumulate {
            _mm256_loadu_ps(out)
        } else {
            _mm256_setzero_ps()
        };
        let mut a1 = if accumulate {
            _mm256_loadu_ps(out.add(out_stride))
        } else {
            _mm256_setzero_ps()
        };
        let mut a2 = if accumulate {
            _mm256_loadu_ps(out.add(2 * out_stride))
        } else {
            _mm256_setzero_ps()
        };
        let mut a3 = if accumulate {
            _mm256_loadu_ps(out.add(3 * out_stride))
        } else {
            _mm256_setzero_ps()
        };
        for kj in 0..keys {
            let v0 = _mm256_loadu_ps(v.add(kj * v_stride));
            let p0 = _mm256_set1_ps(*probabilities.add(kj));
            a0 = _mm256_fmadd_ps(p0, v0, a0);
            let p1 = _mm256_set1_ps(*probabilities.add(probability_stride + kj));
            a1 = _mm256_fmadd_ps(p1, v0, a1);
            let p2 = _mm256_set1_ps(*probabilities.add(2 * probability_stride + kj));
            a2 = _mm256_fmadd_ps(p2, v0, a2);
            let p3 = _mm256_set1_ps(*probabilities.add(3 * probability_stride + kj));
            a3 = _mm256_fmadd_ps(p3, v0, a3);
        }
        _mm256_storeu_ps(out, a0);
        _mm256_storeu_ps(out.add(out_stride), a1);
        _mm256_storeu_ps(out.add(2 * out_stride), a2);
        _mm256_storeu_ps(out.add(3 * out_stride), a3);
    }
}

#[inline]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn finish_6x16_row(
    c0: std::arch::x86_64::__m256,
    c1: std::arch::x86_64::__m256,
    out: *mut f32,
    bias: *const f32,
    bias_present: bool,
    accumulate: bool,
) {
    use std::arch::x86_64::{_mm256_add_ps, _mm256_loadu_ps, _mm256_storeu_ps};
    unsafe {
        let mut v0 = c0;
        let mut v1 = c1;
        if accumulate {
            v0 = _mm256_add_ps(v0, _mm256_loadu_ps(out));
            v1 = _mm256_add_ps(v1, _mm256_loadu_ps(out.add(8)));
        } else if bias_present {
            v0 = _mm256_add_ps(v0, _mm256_loadu_ps(bias));
            v1 = _mm256_add_ps(v1, _mm256_loadu_ps(bias.add(8)));
        }
        _mm256_storeu_ps(out, v0);
        _mm256_storeu_ps(out.add(8), v1);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn quantize_activation_rows(
    x: *const f32,
    start_row: usize,
    end_row: usize,
    in_dim: usize,
    smooth_inv: *const f32,
    q_x: *mut u8,
    scale_a: *mut f32,
) {
    use std::arch::x86_64::{
        _mm_storeu_si128, _mm512_abs_ps, _mm512_add_epi32, _mm512_cvtps_epi32,
        _mm512_cvtusepi32_epi8, _mm512_loadu_ps, _mm512_max_ps, _mm512_min_ps, _mm512_mul_ps,
        _mm512_roundscale_ps, _mm512_set1_epi32, _mm512_set1_ps, _mm512_storeu_ps,
    };
    unsafe {
        let zero = _mm512_set1_ps(0.0);
        let min_q = _mm512_set1_ps(-127.0);
        let max_q = _mm512_set1_ps(127.0);
        let offset128 = _mm512_set1_epi32(128);
        for row in start_row..end_row {
            let x_row = x.add(row * in_dim);
            let mut max_vec = zero;
            let mut j = 0usize;
            while j + 16 <= in_dim {
                let xv = _mm512_loadu_ps(x_row.add(j));
                let sv = _mm512_loadu_ps(smooth_inv.add(j));
                let v = _mm512_mul_ps(xv, sv);
                max_vec = _mm512_max_ps(max_vec, _mm512_abs_ps(v));
                j += 16;
            }
            let mut lanes = [0.0f32; 16];
            _mm512_storeu_ps(lanes.as_mut_ptr(), max_vec);
            let mut max_abs = 0.0f32;
            for value in lanes {
                if value > max_abs {
                    max_abs = value;
                }
            }
            while j < in_dim {
                let abs = (*x_row.add(j) * *smooth_inv.add(j)).abs();
                if abs > max_abs {
                    max_abs = abs;
                }
                j += 1;
            }
            let scale = (max_abs / 127.0).max(1e-12);
            let inv = 1.0 / scale;
            *scale_a.add(row) = scale;
            let inv_vec = _mm512_set1_ps(inv);
            let dst = q_x.add(row * in_dim);
            let mut j = 0usize;
            while j + 16 <= in_dim {
                let xv = _mm512_loadu_ps(x_row.add(j));
                let sv = _mm512_loadu_ps(smooth_inv.add(j));
                let v = _mm512_mul_ps(_mm512_mul_ps(xv, sv), inv_vec);
                let clamped = _mm512_min_ps(_mm512_max_ps(v, min_q), max_q);
                let rounded = _mm512_roundscale_ps::<8>(clamped);
                let q = _mm512_add_epi32(_mm512_cvtps_epi32(rounded), offset128);
                let bytes = _mm512_cvtusepi32_epi8(q);
                _mm_storeu_si128(dst.add(j) as *mut std::arch::x86_64::__m128i, bytes);
                j += 16;
            }
            while j < in_dim {
                let value = (*x_row.add(j) * *smooth_inv.add(j) * inv).round_ties_even();
                let quantized = value.clamp(-127.0, 127.0) as i32;
                *dst.add(j) = (quantized + 128) as u8;
                j += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn linear_int8_vnni_panel(
    q_x: *const u8,
    scale_a: *const f32,
    in_dim: usize,
    start_row: usize,
    end_row: usize,
    spec: &Int8Part,
    panel: usize,
) {
    unsafe {
        let n = panel * 16;
        let packed = spec.packed_ptr as *const i8;
        let scales = spec.scale_ptr as *const f32;
        let colsums = spec.colsum_ptr as *const f32;
        let bias_ptr = if spec.bias_ptr == 0 {
            std::ptr::null()
        } else {
            (spec.bias_ptr as *const f32).add(n)
        };
        let out = (spec.out_ptr as *mut f32).add(start_row * spec.out_dim + n);
        let panel_ptr = packed.add(panel * in_dim * 16);
        let mut row = start_row;
        while row < end_row {
            let valid_rows = (end_row - row).min(6);
            micro_6x16_vnni(
                q_x.add(row * in_dim),
                in_dim,
                panel_ptr,
                in_dim,
                out.add((row - start_row) * spec.out_dim),
                spec.out_dim,
                valid_rows,
                scales.add(n),
                colsums.add(n),
                scale_a.add(row),
                bias_ptr,
                spec.bias_ptr != 0,
            );
            row += 6;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn micro_6x16_vnni(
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
    use std::arch::x86_64::{
        _mm512_add_ps, _mm512_cvtepi32_ps, _mm512_dpbusd_epi32, _mm512_loadu_ps,
        _mm512_loadu_si512, _mm512_mul_ps, _mm512_set1_epi32, _mm512_set1_ps, _mm512_setzero_ps,
        _mm512_setzero_si512, _mm512_storeu_ps, _mm512_sub_ps,
    };
    unsafe {
        let mut c0 = _mm512_setzero_si512();
        let mut c1 = _mm512_setzero_si512();
        let mut c2 = _mm512_setzero_si512();
        let mut c3 = _mm512_setzero_si512();
        let mut c4 = _mm512_setzero_si512();
        let mut c5 = _mm512_setzero_si512();
        let row0 = qx;
        let row1 = qx.add(x_stride);
        let row2 = row1.add(x_stride);
        let row3 = row2.add(x_stride);
        let row4 = row3.add(x_stride);
        let row5 = row4.add(x_stride);
        let mut bp = weight;
        let mut kk = 0usize;
        while kk < k_len {
            let w = _mm512_loadu_si512(bp as *const std::arch::x86_64::__m512i);
            let a0 = _mm512_set1_epi32(std::ptr::read_unaligned(row0.add(kk) as *const u32) as i32);
            let a1 = _mm512_set1_epi32(std::ptr::read_unaligned(row1.add(kk) as *const u32) as i32);
            let a2 = _mm512_set1_epi32(std::ptr::read_unaligned(row2.add(kk) as *const u32) as i32);
            let a3 = _mm512_set1_epi32(std::ptr::read_unaligned(row3.add(kk) as *const u32) as i32);
            let a4 = _mm512_set1_epi32(std::ptr::read_unaligned(row4.add(kk) as *const u32) as i32);
            let a5 = _mm512_set1_epi32(std::ptr::read_unaligned(row5.add(kk) as *const u32) as i32);
            c0 = _mm512_dpbusd_epi32(c0, a0, w);
            c1 = _mm512_dpbusd_epi32(c1, a1, w);
            c2 = _mm512_dpbusd_epi32(c2, a2, w);
            c3 = _mm512_dpbusd_epi32(c3, a3, w);
            c4 = _mm512_dpbusd_epi32(c4, a4, w);
            c5 = _mm512_dpbusd_epi32(c5, a5, w);
            bp = bp.add(64);
            kk += 4;
        }
        let sw = _mm512_loadu_ps(scale_w);
        let cs = _mm512_loadu_ps(colsum);
        let corr = _mm512_mul_ps(cs, _mm512_set1_ps(128.0));
        let bias_vec = if bias_present {
            _mm512_loadu_ps(bias)
        } else {
            _mm512_setzero_ps()
        };
        let finish = |acc: std::arch::x86_64::__m512i, row: usize| {
            let mut value = _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(acc), corr), sw);
            value = _mm512_mul_ps(value, _mm512_set1_ps(*scale_a.add(row)));
            if bias_present {
                value = _mm512_add_ps(value, bias_vec);
            }
            _mm512_storeu_ps(out.add(row * out_stride), value);
        };
        if valid_rows > 0 {
            finish(c0, 0);
        }
        if valid_rows > 1 {
            finish(c1, 1);
        }
        if valid_rows > 2 {
            finish(c2, 2);
        }
        if valid_rows > 3 {
            finish(c3, 3);
        }
        if valid_rows > 4 {
            finish(c4, 4);
        }
        if valid_rows > 5 {
            finish(c5, 5);
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn linear_int8_vnni_parts(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    smooth_inv: &[f32],
    specs: &[Int8Part],
    threads: usize,
) {
    const MR: usize = 6;
    let mut panels = Vec::new();
    for (spec_index, spec) in specs.iter().enumerate() {
        assert_eq!(spec.out_dim % 16, 0, "INT8 output must be a multiple of 16");
        for panel in 0..spec.out_dim / 16 {
            panels.push(Int8PanelRef { spec_index, panel });
        }
    }
    let total_out: usize = specs.iter().map(|spec| spec.out_dim).sum();
    let work = rows.saturating_mul(in_dim).saturating_mul(total_out);
    let groups = rows.div_ceil(MR);
    let parallel = threads > 1 && rows >= 12 && work >= 8_000_000;
    let max_rows_band = (768 * 1024 / in_dim.max(1)).max(MR * 2);
    let cache_bands = rows.div_ceil(max_rows_band).clamp(1, groups.max(1));
    let (row_bands, n_chunks) = if parallel {
        let r_min = cache_bands;
        let r_max = groups.min(cache_bands.max(threads * 4));
        let c_max = panels.len().min(threads).max(1);
        let mut best: Option<(f64, u64, usize, usize)> = None;
        for r in r_min..=r_max {
            for c in 1..=c_max {
                let tasks = r * c;
                if tasks < threads || tasks > threads * 8 {
                    continue;
                }
                let waves = tasks.div_ceil(threads);
                let traffic = (c as u64) * (rows as u64) + (r as u64) * (total_out as u64);
                let efficiency = ((waves * threads) as f64 / tasks as f64).max(1.0);
                let score = traffic as f64 * efficiency;
                let candidate = (score, traffic, r, c);
                if best.is_none_or(|current| {
                    score < current.0 - 1e-9
                        || ((score - current.0).abs() <= 1e-9 && traffic < current.1)
                }) {
                    best = Some(candidate);
                }
            }
        }
        best.map_or((cache_bands, 1), |(_, _, r, c)| (r, c))
    } else {
        (1, 1)
    };
    QUANT_WORKSPACE.with(|cell| {
        let mut workspace = cell.borrow_mut();
        workspace.resize(rows, in_dim);
        let qx_ptr = workspace.q_x.as_ptr() as usize;
        let scale_ptr = workspace.scale_a.as_ptr() as usize;
        let x_ptr = x.as_ptr() as usize;
        let smooth_ptr = smooth_inv.as_ptr() as usize;
        if parallel {
            crate::runtime::install(move || {
                {
                    let _quant_profile = crate::profile::scope(crate::profile::Phase::Quantization);
                    let q_groups = rows.div_ceil(MR);
                    let q_band_groups = q_groups.div_ceil(threads).max(1);
                    let q_task_count = q_groups.div_ceil(q_band_groups);
                    (0..q_task_count).into_par_iter().for_each(|task| {
                        let start_group = task * q_band_groups;
                        let end_group = ((task + 1) * q_band_groups).min(q_groups);
                        if start_group >= end_group {
                            return;
                        }
                        let start_row = start_group * MR;
                        let end_row = (end_group * MR).min(rows);
                        // SAFETY: activation rows and output quantization buffers are disjoint.
                        unsafe {
                            quantize_activation_rows(
                                x_ptr as *const f32,
                                start_row,
                                end_row,
                                in_dim,
                                smooth_ptr as *const f32,
                                qx_ptr as *mut u8,
                                scale_ptr as *mut f32,
                            );
                        }
                    });
                }
                let task_count = row_bands * n_chunks;
                (0..task_count).into_par_iter().for_each(|task| {
                    let band = task / n_chunks;
                    let n_chunk = task % n_chunks;
                    let start_group = band * groups / row_bands;
                    let end_group = (band + 1) * groups / row_bands;
                    if start_group >= end_group {
                        return;
                    }
                    let start_row = start_group * MR;
                    let end_row = (end_group * MR).min(rows);
                    let panel_total = panels.len();
                    let start_panel = n_chunk * panel_total / n_chunks;
                    let end_panel = (n_chunk + 1) * panel_total / n_chunks;
                    for panel in &panels[start_panel..end_panel] {
                        let spec = specs[panel.spec_index];
                        // SAFETY: activation buffer is padded to whole MR blocks and remains
                        // borrowed for the duration of install; output panels and row bands are
                        // disjoint.
                        unsafe {
                            linear_int8_vnni_panel(
                                qx_ptr as *const u8,
                                scale_ptr as *const f32,
                                in_dim,
                                start_row,
                                end_row,
                                &spec,
                                panel.panel,
                            );
                        }
                    }
                });
            });
        } else {
            {
                let _quant_profile = crate::profile::scope(crate::profile::Phase::Quantization);
                // SAFETY: validated dimensions and buffers are owned by this call.
                unsafe {
                    quantize_activation_rows(
                        x_ptr as *const f32,
                        0,
                        rows,
                        in_dim,
                        smooth_ptr as *const f32,
                        qx_ptr as *mut u8,
                        scale_ptr as *mut f32,
                    );
                }
            }
            for panel in panels {
                let spec = specs[panel.spec_index];
                // SAFETY: activation buffer is padded to whole MR blocks and output panels are
                // disjoint.
                unsafe {
                    linear_int8_vnni_panel(
                        qx_ptr as *const u8,
                        scale_ptr as *const f32,
                        in_dim,
                        0,
                        rows,
                        &spec,
                        panel.panel,
                    );
                }
            }
        }
    });
}

fn linear_int8_vnni(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    int8: Int8LinearWeight<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    if !avx512_vnni_supported() {
        panic!("INT8 weights require AVX512 VNNI support");
    }
    assert!(
        in_dim % 4 == 0,
        "INT8 input dimension must be divisible by 4"
    );
    assert_eq!(out_dim % 16, 0, "INT8 output must be a multiple of 16");
    #[cfg(target_arch = "x86_64")]
    {
        let spec = Int8Part {
            out_dim,
            packed_ptr: int8.packed.as_ptr() as usize,
            scale_ptr: int8.scales.as_ptr() as usize,
            colsum_ptr: int8.colsums.as_ptr() as usize,
            bias_ptr: bias.map_or(0, |values| values.as_ptr() as usize),
            out_ptr: out.as_ptr() as *mut f32 as usize,
        };
        let threads = crate::runtime::threads();
        let _profile = crate::profile::scope(crate::profile::Phase::Linear);
        let specs = [spec];
        linear_int8_vnni_parts(x, rows, in_dim, int8.smooth_inv, &specs, threads);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (x, rows, in_dim, out_dim, int8, bias, out);
    }
}

#[inline(never)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn micro_6x16(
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
    use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps};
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
        for _ in 0..k_len {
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
        }
        if valid_rows > 0 {
            finish_6x16_row(c00, c01, out, bias, bias_present, accumulate);
        }
        if valid_rows > 1 {
            finish_6x16_row(
                c10,
                c11,
                out.add(out_stride),
                bias,
                bias_present,
                accumulate,
            );
        }
        if valid_rows > 2 {
            finish_6x16_row(
                c20,
                c21,
                out.add(2 * out_stride),
                bias,
                bias_present,
                accumulate,
            );
        }
        if valid_rows > 3 {
            finish_6x16_row(
                c30,
                c31,
                out.add(3 * out_stride),
                bias,
                bias_present,
                accumulate,
            );
        }
        if valid_rows > 4 {
            finish_6x16_row(
                c40,
                c41,
                out.add(4 * out_stride),
                bias,
                bias_present,
                accumulate,
            );
        }
        if valid_rows > 5 {
            finish_6x16_row(
                c50,
                c51,
                out.add(5 * out_stride),
                bias,
                bias_present,
                accumulate,
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pack_activation_panels(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    packed_activation: &mut Vec<f32>,
) {
    const MR: usize = 6;
    assert_eq!(x.len(), rows * in_dim, "packed GEMM x shape");
    let full_groups = rows / MR;
    let tail_rows = rows % MR;
    let groups_total = full_groups + usize::from(tail_rows != 0);
    packed_activation.resize(groups_total * in_dim * MR, 0.0);
    unsafe {
        let xp = x.as_ptr();
        let ap = packed_activation.as_mut_ptr();
        for group in 0..full_groups {
            let mut dst = ap.add(group * in_dim * MR);
            let base_row = group * MR;
            let src0 = xp.add(base_row * in_dim);
            let src1 = src0.add(in_dim);
            let src2 = src1.add(in_dim);
            let src3 = src2.add(in_dim);
            let src4 = src3.add(in_dim);
            let src5 = src4.add(in_dim);
            for kk in 0..in_dim {
                *dst = *src0.add(kk);
                *dst.add(1) = *src1.add(kk);
                *dst.add(2) = *src2.add(kk);
                *dst.add(3) = *src3.add(kk);
                *dst.add(4) = *src4.add(kk);
                *dst.add(5) = *src5.add(kk);
                dst = dst.add(MR);
            }
        }
        if tail_rows != 0 {
            let group = full_groups;
            let mut dst = ap.add(group * in_dim * MR);
            let base_row = group * MR;
            let mut src = [std::ptr::null::<f32>(); MR];
            for (row, item) in src.iter_mut().enumerate().take(tail_rows) {
                *item = xp.add((base_row + row) * in_dim);
            }
            for kk in 0..in_dim {
                for (row, &source) in src.iter().enumerate() {
                    *dst.add(row) = if row < tail_rows {
                        *source.add(kk)
                    } else {
                        0.0
                    };
                }
                dst = dst.add(MR);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn linear_fused_chunk_avx2(
    xp: usize,
    in_dim: usize,
    start_row: usize,
    chunk_rows: usize,
    specs: &[FusedPackedPart],
) {
    let x_chunk = unsafe {
        std::slice::from_raw_parts(
            (xp as *const f32).add(start_row * in_dim),
            chunk_rows * in_dim,
        )
    };
    PACKED_ACTIVATION.with(|activation_cell| {
        let mut packed_activation = activation_cell.borrow_mut();
        unsafe {
            pack_activation_panels(x_chunk, chunk_rows, in_dim, &mut packed_activation);
        }
        for spec in specs {
            let weight = unsafe {
                std::slice::from_raw_parts(spec.weight_ptr as *const f32, spec.out_dim * in_dim)
            };
            let bias = (spec.bias_ptr != 0).then(|| unsafe {
                std::slice::from_raw_parts(spec.bias_ptr as *const f32, spec.out_dim)
            });
            let out = unsafe {
                std::slice::from_raw_parts_mut(
                    (spec.out_ptr as *mut f32).add(start_row * spec.out_dim),
                    chunk_rows * spec.out_dim,
                )
            };
            unsafe {
                linear_packed_avx2_with_activation(
                    chunk_rows,
                    in_dim,
                    spec.out_dim,
                    weight,
                    &packed_activation,
                    bias,
                    out,
                );
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn linear_packed_avx2(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    packed: &[f32],
    packed_activation: &mut Vec<f32>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    const NR: usize = 16;
    assert_eq!(
        out_dim % NR,
        0,
        "packed GEMM output must be a multiple of 16"
    );
    assert_eq!(x.len(), rows * in_dim, "packed GEMM x shape");
    assert_eq!(out.len(), rows * out_dim, "packed GEMM output shape");
    assert_eq!(packed.len(), out_dim * in_dim, "packed GEMM weight shape");
    unsafe {
        pack_activation_panels(x, rows, in_dim, packed_activation);
        linear_packed_avx2_with_activation(
            rows,
            in_dim,
            out_dim,
            packed,
            packed_activation,
            bias,
            out,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn linear_packed_avx2_with_activation(
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    packed: &[f32],
    packed_activation: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    const MR: usize = 6;
    const NR: usize = 16;
    const NC: usize = 128;
    const KC: usize = 256;
    const MC: usize = 48;
    assert_eq!(
        out_dim % NR,
        0,
        "packed GEMM output must be a multiple of 16"
    );
    assert_eq!(MC % MR, 0, "packed GEMM MC must be a multiple of 6");
    assert_eq!(out.len(), rows * out_dim, "packed GEMM output shape");
    assert_eq!(packed.len(), out_dim * in_dim, "packed GEMM weight shape");
    let groups_total = rows.div_ceil(MR);
    assert_eq!(
        packed_activation.len(),
        groups_total * in_dim * MR,
        "packed GEMM activation shape"
    );
    unsafe {
        let bp = packed.as_ptr();
        let op = out.as_mut_ptr();
        let biasp = bias.map(|values| values.as_ptr());
        let ap = packed_activation.as_ptr();
        let mut jc = 0usize;
        while jc < out_dim {
            let n_end = (jc + NC).min(out_dim);
            let mut pc = 0usize;
            while pc < in_dim {
                let k_end = (pc + KC).min(in_dim);
                let k_len = k_end - pc;
                let accumulate = pc > 0;
                let mut ic = 0usize;
                while ic < rows {
                    let m_end = (ic + MC).min(rows);
                    let groups = (m_end - ic + MR - 1) / MR;
                    let mut n = jc;
                    while n < n_end {
                        let panel_offset = (n / NR) * in_dim * NR + pc * NR;
                        let bptr = bp.add(panel_offset);
                        for group in 0..groups {
                            let r = ic + group * MR;
                            let global_group = ic / MR + group;
                            let valid_rows = (m_end - r).min(MR);
                            micro_6x16(
                                ap.add((global_group * in_dim + pc) * MR),
                                bptr,
                                k_len,
                                op.add(r * out_dim + n),
                                out_dim,
                                valid_rows,
                                biasp.map_or(std::ptr::null(), |ptr| ptr.add(n)),
                                biasp.is_some(),
                                accumulate,
                            );
                        }
                        n += NR;
                    }
                    ic += MC;
                }
                pc += KC;
            }
            jc += NC;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn linear_avx2(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    const MR: usize = 4;
    const NR: usize = 3;
    unsafe {
        let weight_ptr = weight.as_ptr();
        let x_ptr = x.as_ptr();
        let bias_ptr = bias.map(|bias| bias.as_ptr());
        let out_ptr = out.as_mut_ptr();
        // Keep the working weight and activation panels near the per-core L2 cache; these are guides, not
        // hard requirements, and the microkernel is valid for any K/rows/out_dim combination.
        let n_block = ((256 * 1024) / (4 * in_dim)).max(NR).min(96) / NR * NR;
        let m_block = ((128 * 1024) / (4 * in_dim)).max(MR).min(128) / MR * MR;
        let mut n0 = 0usize;
        while n0 < out_dim {
            let n1 = (n0 + n_block).min(out_dim);
            let mut m0 = 0usize;
            while m0 < rows {
                let m1 = (m0 + m_block).min(rows);
                let mut n = n0;
                while n + NR <= n1 {
                    let mut r = m0;
                    while r + MR <= m1 {
                        micro_4x3(
                            x_ptr.add(r * in_dim),
                            in_dim,
                            weight_ptr.add(n * in_dim),
                            in_dim,
                            in_dim,
                            bias_ptr.map_or(std::ptr::null(), |ptr| ptr.add(n)),
                            bias_ptr.is_some(),
                            out_ptr.add(r * out_dim + n),
                            out_dim,
                        );
                        r += MR;
                    }
                    while r < m1 {
                        let row = std::slice::from_raw_parts(x_ptr.add(r * in_dim), in_dim);
                        for o in n..n + NR {
                            let w = std::slice::from_raw_parts(weight_ptr.add(o * in_dim), in_dim);
                            let base = bias_ptr.map_or(0.0, |ptr| *ptr.add(o));
                            *out_ptr.add(r * out_dim + o) = base + dot_avx2(row, w);
                        }
                        r += 1;
                    }
                    n += NR;
                }
                while n < n1 {
                    let mut r = m0;
                    while r < m1 {
                        let row = std::slice::from_raw_parts(x_ptr.add(r * in_dim), in_dim);
                        let w = std::slice::from_raw_parts(weight_ptr.add(n * in_dim), in_dim);
                        let base = bias_ptr.map_or(0.0, |ptr| *ptr.add(n));
                        *out_ptr.add(r * out_dim + n) = base + dot_avx2(row, w);
                        r += 1;
                    }
                    n += 1;
                }
                m0 = m1;
            }
            n0 = n1;
        }
    }
}

/// Scalar fallback for packed linear weights.
fn linear_packed_scalar(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    packed: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    assert_eq!(x.len(), rows * in_dim, "linear x shape");
    assert_eq!(packed.len(), out_dim * in_dim, "linear weight shape");
    assert_eq!(out.len(), rows * out_dim, "linear output shape");
    assert_eq!(
        out_dim % 16,
        0,
        "packed linear output must be a multiple of 16"
    );
    for row in 0..rows {
        let x_row = &x[row * in_dim..(row + 1) * in_dim];
        for n in 0..out_dim {
            let panel = (n / 16) * in_dim * 16;
            let column = n % 16;
            let mut sum = bias.map_or(0.0, |values| values[n]);
            for k in 0..in_dim {
                sum += x_row[k] * packed[panel + k * 16 + column];
            }
            out[row * out_dim + n] = sum;
        }
    }
}

fn linear_scalar(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    assert_eq!(x.len(), rows * in_dim, "linear x shape");
    assert_eq!(weight.len(), out_dim * in_dim, "linear weight shape");
    assert_eq!(out.len(), rows * out_dim, "linear output shape");
    if let Some(bias) = bias {
        assert_eq!(bias.len(), out_dim, "linear bias shape");
    }
    assert!(in_dim % 2 == 0, "R1 linear dimensions must be even");

    let mut r0 = 0;
    while r0 + 4 <= rows {
        let x0 = &x[r0 * in_dim..(r0 + 1) * in_dim];
        let x1 = &x[(r0 + 1) * in_dim..(r0 + 2) * in_dim];
        let x2 = &x[(r0 + 2) * in_dim..(r0 + 3) * in_dim];
        let x3 = &x[(r0 + 3) * in_dim..(r0 + 4) * in_dim];
        for o in 0..out_dim {
            let w = &weight[o * in_dim..(o + 1) * in_dim];
            let base = bias.map_or(0.0, |bias| bias[o]);
            let (mut a0, mut b0) = (base, 0.0f32);
            let (mut a1, mut b1) = (base, 0.0f32);
            let (mut a2, mut b2) = (base, 0.0f32);
            let (mut a3, mut b3) = (base, 0.0f32);
            let mut w_chunks = w.chunks_exact(2);
            let mut x0_chunks = x0.chunks_exact(2);
            let mut x1_chunks = x1.chunks_exact(2);
            let mut x2_chunks = x2.chunks_exact(2);
            let mut x3_chunks = x3.chunks_exact(2);
            for ((((wp, p0), p1), p2), p3) in w_chunks
                .by_ref()
                .zip(x0_chunks.by_ref())
                .zip(x1_chunks.by_ref())
                .zip(x2_chunks.by_ref())
                .zip(x3_chunks.by_ref())
            {
                let (w_even, w_odd) = (wp[0], wp[1]);
                a0 += p0[0] * w_even;
                b0 += p0[1] * w_odd;
                a1 += p1[0] * w_even;
                b1 += p1[1] * w_odd;
                a2 += p2[0] * w_even;
                b2 += p2[1] * w_odd;
                a3 += p3[0] * w_even;
                b3 += p3[1] * w_odd;
            }
            out[(r0 + 0) * out_dim + o] = a0 + b0;
            out[(r0 + 1) * out_dim + o] = a1 + b1;
            out[(r0 + 2) * out_dim + o] = a2 + b2;
            out[(r0 + 3) * out_dim + o] = a3 + b3;
        }
        r0 += 4;
    }

    while r0 < rows {
        let xr = &x[r0 * in_dim..(r0 + 1) * in_dim];
        for o in 0..out_dim {
            let w = &weight[o * in_dim..(o + 1) * in_dim];
            let base = bias.map_or(0.0, |bias| bias[o]);
            let (mut even, mut odd) = (base, 0.0f32);
            let mut w_chunks = w.chunks_exact(2);
            let mut xr_chunks = xr.chunks_exact(2);
            for (wp, xp) in w_chunks.by_ref().zip(xr_chunks.by_ref()) {
                even += xp[0] * wp[0];
                odd += xp[1] * wp[1];
            }
            out[r0 * out_dim + o] = even + odd;
        }
        r0 += 1;
    }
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
    let inv_dim = 1.0 / dim as f32;
    let process_row = |r: usize, out_row: &mut [f32]| {
        let row = &x[r * dim..(r + 1) * dim];
        let mut sum = 0.0f32;
        for &value in row {
            sum += value;
        }
        let mean = sum * inv_dim;
        let mut variance = 0.0f32;
        for &value in row {
            let delta = value - mean;
            variance += delta * delta;
        }
        let inv_std = 1.0 / (variance * inv_dim + eps).sqrt();
        for i in 0..dim {
            out_row[i] = (row[i] - mean) * inv_std * weight[i] + bias[i];
        }
    };
    if crate::runtime::threads() > 1 && rows >= 8 && rows * dim >= 131_072 {
        crate::runtime::install(|| {
            out.par_chunks_mut(dim)
                .enumerate()
                .for_each(|(r, out_row)| process_row(r, out_row));
        });
    } else {
        for (r, out_row) in out.chunks_exact_mut(dim).enumerate() {
            process_row(r, out_row);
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
    if let Some(weight) = weight {
        assert_eq!(weight.len(), dim, "rms_norm weight shape");
    }
    let inv_dim = 1.0 / dim as f32;
    let process_row = |row_index: usize, out_row: &mut [f32]| {
        let row = &x[row_index * dim..(row_index + 1) * dim];
        let mut sum_squares = 0.0f32;
        for &value in row {
            sum_squares += value * value;
        }
        let inv_scale = (sum_squares * inv_dim + eps).powf(-0.5);
        match weight {
            Some(weight) => {
                for i in 0..dim {
                    out_row[i] = row[i] * inv_scale * weight[i];
                }
            }
            None => {
                for i in 0..dim {
                    out_row[i] = row[i] * inv_scale;
                }
            }
        }
    };
    if crate::runtime::threads() > 1 && rows >= 8 && rows * dim >= 131_072 {
        crate::runtime::install(|| {
            out.par_chunks_mut(dim)
                .enumerate()
                .for_each(|(row_index, out_row)| process_row(row_index, out_row));
        });
    } else {
        for (row_index, out_row) in out.chunks_exact_mut(dim).enumerate() {
            process_row(row_index, out_row);
        }
    }
}

/// In-place RMSNorm matching [`rms_norm`].
pub fn rms_norm_in_place(x: &mut [f32], rows: usize, dim: usize, weight: Option<&[f32]>, eps: f32) {
    let _profile = crate::profile::scope(crate::profile::Phase::RmsNorm);
    assert_eq!(x.len(), rows * dim, "rms_norm input shape");
    if let Some(weight) = weight {
        assert_eq!(weight.len(), dim, "rms_norm weight shape");
    }
    let inv_dim = 1.0 / dim as f32;
    let process_row = |row: &mut [f32]| {
        let mut sum_squares = 0.0f32;
        for &value in row.iter() {
            sum_squares += value * value;
        }
        let inv_scale = (sum_squares * inv_dim + eps).powf(-0.5);
        match weight {
            Some(weight) => {
                for i in 0..dim {
                    row[i] = row[i] * inv_scale * weight[i];
                }
            }
            None => {
                for value in row.iter_mut() {
                    *value *= inv_scale;
                }
            }
        }
    };
    if crate::runtime::threads() > 1 && rows >= 8 && rows * dim >= 131_072 {
        crate::runtime::install(|| {
            x.par_chunks_mut(dim).for_each(process_row);
        });
    } else {
        for row in x.chunks_exact_mut(dim) {
            process_row(row);
        }
    }
}

/// Fuse RMSNorm with a residual update: `residual += rms_norm(src) * scale`.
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
    if let Some(weight) = weight {
        assert_eq!(weight.len(), dim, "rms_norm_add weight shape");
    }
    let inv_dim = 1.0 / dim as f32;
    let process_row = |row_index: usize, target: &mut [f32]| {
        let source = &src[row_index * dim..(row_index + 1) * dim];
        let mut sum_squares = 0.0f32;
        for &value in source {
            sum_squares += value * value;
        }
        let inv_scale = (sum_squares * inv_dim + eps).powf(-0.5);
        match weight {
            Some(weight) => {
                for i in 0..dim {
                    target[i] = (target[i] + source[i] * inv_scale * weight[i]) * scale;
                }
            }
            None => {
                for i in 0..dim {
                    target[i] = (target[i] + source[i] * inv_scale) * scale;
                }
            }
        }
    };
    if crate::runtime::threads() > 1 && rows >= 8 && rows * dim >= 131_072 {
        crate::runtime::install(|| {
            residual
                .par_chunks_mut(dim)
                .enumerate()
                .for_each(|(row_index, target)| process_row(row_index, target));
        });
    } else {
        for (row_index, target) in residual.chunks_exact_mut(dim).enumerate() {
            process_row(row_index, target);
        }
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
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            const CHUNK: usize = 8192;
            if crate::runtime::threads() > 1 && values.len() >= 500_000 {
                crate::runtime::install(|| {
                    values.par_chunks_mut(CHUNK).for_each(|chunk| unsafe {
                        gelu_tanh_avx2(chunk);
                    });
                });
            } else {
                unsafe {
                    gelu_tanh_avx2(values);
                }
            }
            return;
        }
    }
    gelu_tanh_scalar(values);
}

/// Fused `gate[i] = gelu(gate[i]) * up[i]` pass.
pub fn gelu_mul_in_place(gate: &mut [f32], up: &[f32]) {
    let _profile = crate::profile::scope(crate::profile::Phase::Gelu);
    assert_eq!(gate.len(), up.len(), "gelu_mul shape mismatch");
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            const CHUNK: usize = 8192;
            if crate::runtime::threads() > 1 && gate.len() >= 500_000 {
                crate::runtime::install(|| {
                    gate.par_chunks_mut(CHUNK)
                        .zip(up.par_chunks(CHUNK))
                        .for_each(|(gate, up)| unsafe {
                            gelu_mul_avx2(gate, up);
                        });
                });
            } else {
                unsafe {
                    gelu_mul_avx2(gate, up);
                }
            }
            return;
        }
    }
    for (value, &other) in gate.iter_mut().zip(up) {
        *value = gelu_scalar_value(*value) * other;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gelu_mul_avx2(gate: &mut [f32], up: &[f32]) {
    use std::arch::x86_64::{_mm256_loadu_ps, _mm256_mul_ps, _mm256_storeu_ps};
    unsafe {
        let count = gate.len();
        let out = gate.as_mut_ptr();
        let other = up.as_ptr();
        let mut offset = 0usize;
        while offset + 8 <= count {
            let g = _mm256_loadu_ps(out.add(offset));
            let u = _mm256_loadu_ps(other.add(offset));
            let result = _mm256_mul_ps(gelu_vector_avx2(g), u);
            _mm256_storeu_ps(out.add(offset), result);
            offset += 8;
        }
        for i in offset..count {
            *out.add(i) = gelu_scalar_value(*out.add(i)) * *other.add(i);
        }
    }
}

fn gelu_scalar_value(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608028654;
    const CUBIC: f32 = 0.044715;
    let inner = SQRT_2_OVER_PI * (x + CUBIC * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

fn gelu_tanh_scalar(values: &mut [f32]) {
    for value in values {
        *value = gelu_scalar_value(*value);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gelu_vector_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_div_ps, _mm256_fmadd_ps, _mm256_mul_ps, _mm256_set1_ps,
        _mm256_setzero_ps, _mm256_sub_ps,
    };
    const SQRT_2_OVER_PI: f32 = 0.7978845608028654;
    const CUBIC: f32 = 0.044715;
    let sqrt_2_pi = _mm256_set1_ps(SQRT_2_OVER_PI);
    let cubic = _mm256_set1_ps(CUBIC);
    let one = _mm256_set1_ps(1.0);
    let two = _mm256_set1_ps(2.0);
    let x2 = _mm256_mul_ps(x, x);
    let poly = _mm256_fmadd_ps(cubic, x2, one);
    let inner = _mm256_mul_ps(_mm256_mul_ps(sqrt_2_pi, x), poly);
    let neg_two_inner = _mm256_sub_ps(_mm256_setzero_ps(), _mm256_mul_ps(two, inner));
    let denom = unsafe { _mm256_add_ps(one, fast_exp_avx2(neg_two_inner)) };
    _mm256_div_ps(x, denom)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gelu_tanh_avx2(values: &mut [f32]) {
    use std::arch::x86_64::{_mm256_loadu_ps, _mm256_storeu_ps};
    unsafe {
        let count = values.len();
        let ptr = values.as_mut_ptr();
        let mut offset = 0usize;
        while offset + 8 <= count {
            let x = _mm256_loadu_ps(ptr.add(offset));
            _mm256_storeu_ps(ptr.add(offset), gelu_vector_avx2(x));
            offset += 8;
        }
        if offset < count {
            let mut tail = [0.0f32; 8];
            for (index, item) in tail.iter_mut().enumerate() {
                *item = *ptr.add(offset + index);
            }
            let result = gelu_vector_avx2(_mm256_loadu_ps(tail.as_ptr()));
            _mm256_storeu_ps(tail.as_mut_ptr(), result);
            let remaining = count - offset;
            for index in 0..remaining {
                *ptr.add(offset + index) = tail[index];
            }
        }
    }
}

/// In-place numerically stable softmax over one row. `-inf` entries become zero.
pub fn softmax_in_place(values: &mut [f32]) {
    if values.is_empty() {
        return;
    }
    let max_score = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max_score == f32::NEG_INFINITY {
        values.fill(0.0);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                softmax_avx2(values, max_score);
            }
            return;
        }
    }
    let mut sum = 0.0f32;
    for value in values.iter_mut() {
        if *value == f32::NEG_INFINITY {
            *value = 0.0;
        } else {
            *value = (*value - max_score).exp();
            sum += *value;
        }
    }
    if sum > 0.0 {
        let inv_sum = 1.0 / sum;
        for value in values.iter_mut() {
            *value *= inv_sum;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_avx2(values: &mut [f32], max_score: f32) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_storeu_ps, _mm256_sub_ps,
    };
    unsafe {
        let count = values.len();
        let ptr = values.as_mut_ptr();
        let max_v = _mm256_set1_ps(max_score);
        let mut sum_v = _mm256_setzero_ps();
        let chunks = count / 8;
        let mut chunk = 0usize;
        while chunk + 2 <= chunks {
            let offset = chunk * 8;
            let x0 = _mm256_sub_ps(_mm256_loadu_ps(ptr.add(offset)), max_v);
            let e0 = fast_exp_avx2(x0);
            _mm256_storeu_ps(ptr.add(offset), e0);
            sum_v = _mm256_add_ps(sum_v, e0);
            let x1 = _mm256_sub_ps(_mm256_loadu_ps(ptr.add(offset + 8)), max_v);
            let e1 = fast_exp_avx2(x1);
            _mm256_storeu_ps(ptr.add(offset + 8), e1);
            sum_v = _mm256_add_ps(sum_v, e1);
            chunk += 2;
        }
        while chunk < chunks {
            let offset = chunk * 8;
            let x0 = _mm256_sub_ps(_mm256_loadu_ps(ptr.add(offset)), max_v);
            let e0 = fast_exp_avx2(x0);
            _mm256_storeu_ps(ptr.add(offset), e0);
            sum_v = _mm256_add_ps(sum_v, e0);
            chunk += 1;
        }
        let mut sum = hsum256(sum_v);
        for i in chunks * 8..count {
            let value = *ptr.add(i);
            if value == f32::NEG_INFINITY {
                *ptr.add(i) = 0.0;
            } else {
                let e = (value - max_score).exp();
                *ptr.add(i) = e;
                sum += e;
            }
        }
        if sum > 0.0 {
            let inv_v = _mm256_set1_ps(1.0 / sum);
            let mut chunk = 0usize;
            while chunk + 4 <= chunks {
                let offset = chunk * 8;
                _mm256_storeu_ps(
                    ptr.add(offset),
                    _mm256_mul_ps(_mm256_loadu_ps(ptr.add(offset)), inv_v),
                );
                _mm256_storeu_ps(
                    ptr.add(offset + 8),
                    _mm256_mul_ps(_mm256_loadu_ps(ptr.add(offset + 8)), inv_v),
                );
                _mm256_storeu_ps(
                    ptr.add(offset + 16),
                    _mm256_mul_ps(_mm256_loadu_ps(ptr.add(offset + 16)), inv_v),
                );
                _mm256_storeu_ps(
                    ptr.add(offset + 24),
                    _mm256_mul_ps(_mm256_loadu_ps(ptr.add(offset + 24)), inv_v),
                );
                chunk += 4;
            }
            while chunk < chunks {
                let offset = chunk * 8;
                _mm256_storeu_ps(
                    ptr.add(offset),
                    _mm256_mul_ps(_mm256_loadu_ps(ptr.add(offset)), inv_v),
                );
                chunk += 1;
            }
            let inv_sum = 1.0 / sum;
            for i in chunks * 8..count {
                *ptr.add(i) *= inv_sum;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fast_exp_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::{
        _mm256_add_epi32, _mm256_castsi256_ps, _mm256_cvtepi32_ps, _mm256_cvtps_epi32,
        _mm256_fmadd_ps, _mm256_max_ps, _mm256_min_ps, _mm256_mul_ps, _mm256_set1_epi32,
        _mm256_set1_ps, _mm256_slli_epi32, _mm256_sub_ps,
    };
    // Cephes-style expf: range reduction to r in [-ln2/2, ln2/2], degree-5 polynomial, and exact 2^n scaling.
    // Keep the reduced exponent in the normal binary32 range (n in [-126, 127]); values below
    // exp(-87) are negligible in softmax sums and underflow safely to a tiny positive value.
    let x = _mm256_min_ps(x, _mm256_set1_ps(88.0));
    let x = _mm256_max_ps(x, _mm256_set1_ps(-87.0));
    let n = _mm256_cvtps_epi32(_mm256_mul_ps(x, _mm256_set1_ps(1.442_695_040_888_963_4)));
    let n_f = _mm256_cvtepi32_ps(n);
    let ln2_hi = _mm256_set1_ps(0.693_359_375_f32);
    let ln2_lo = _mm256_set1_ps(-2.121_944_4e-4_f32);
    let r = _mm256_sub_ps(
        _mm256_sub_ps(x, _mm256_mul_ps(n_f, ln2_hi)),
        _mm256_mul_ps(n_f, ln2_lo),
    );
    let mut p = _mm256_set1_ps(1.987_569_1e-4_f32);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.398_199_9e-3_f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.333_452e-3_f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.041_665_795_f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.166_666_65_f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5_f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0_f32));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0_f32));
    let exponent = _mm256_slli_epi32(_mm256_add_epi32(n, _mm256_set1_epi32(127)), 23);
    _mm256_mul_ps(p, _mm256_castsi256_ps(exponent))
}

/// FP32 multi-head self attention over `[batch, seq, hidden]`, no mask.
pub fn self_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch: usize,
    seq: usize,
    hidden: usize,
    heads: usize,
    out: &mut [f32],
) {
    assert_eq!(
        hidden % heads,
        0,
        "attention hidden size must divide by heads"
    );
    assert_eq!(q.len(), batch * seq * hidden, "attention q shape");
    assert_eq!(k.len(), batch * seq * hidden, "attention k shape");
    assert_eq!(v.len(), batch * seq * hidden, "attention v shape");
    assert_eq!(out.len(), batch * seq * hidden, "attention output shape");
    if batch == 0 || seq == 0 || hidden == 0 {
        return;
    }
    let head_dim = hidden / heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let tokens = batch * seq;
    let mut head_out = vec![0.0f32; heads * tokens * head_dim];
    let process_head = |head: usize, out_chunk: &mut [f32]| {
        with_attention_workspace(|workspace| {
            workspace.scratch.resize(seq, 0.0);
            let score_row = &mut workspace.scratch[..seq];
            let head_offset = head * head_dim;
            for b in 0..batch {
                let batch_base = b * seq * hidden;
                let out_batch_base = b * seq * head_dim;
                for i in 0..seq {
                    let q_base = batch_base + i * hidden + head_offset;
                    for j in 0..seq {
                        let k_base = batch_base + j * hidden + head_offset;
                        score_row[j] =
                            dot(&q[q_base..q_base + head_dim], &k[k_base..k_base + head_dim])
                                * scale;
                    }
                    softmax_in_place(score_row);
                    let out_base = out_batch_base + i * head_dim;
                    out_chunk[out_base..out_base + head_dim].fill(0.0);
                    for j in 0..seq {
                        let probability = score_row[j];
                        let v_base = batch_base + j * hidden + head_offset;
                        axpy_scaled(
                            &mut out_chunk[out_base..out_base + head_dim],
                            &v[v_base..v_base + head_dim],
                            probability,
                        );
                    }
                }
            }
        });
    };
    let chunk_len = tokens * head_dim;
    if crate::runtime::threads() > 1 && batch * heads >= 2 && seq >= 8 {
        crate::runtime::install(|| {
            head_out
                .par_chunks_mut(chunk_len)
                .enumerate()
                .for_each(|(head, chunk)| process_head(head, chunk));
        });
    } else {
        for (head, chunk) in head_out.chunks_exact_mut(chunk_len).enumerate() {
            process_head(head, chunk);
        }
    }
    scatter_heads_row_major(&head_out, heads, tokens, head_dim, out);
}

/// L2-normalize each row of length `dim` in place.
pub fn l2_normalize_rows(values: &mut [f32], dim: usize) {
    assert_eq!(values.len() % dim, 0, "normalization row width");
    let process_row = |row: &mut [f32]| {
        let mut sum_squares = 0.0f32;
        for &value in row.iter() {
            sum_squares += value * value;
        }
        let inv_norm = 1.0 / sum_squares.sqrt();
        for value in row.iter_mut() {
            *value *= inv_norm;
        }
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
    let mut out = Vec::with_capacity(rows * out_dim);
    for row in values.chunks_exact(full_dim) {
        let prefix = &row[..out_dim];
        let mut sum_squares = 0.0f32;
        for &value in prefix {
            sum_squares += value * value;
        }
        let inv_norm = 1.0 / sum_squares.sqrt();
        out.extend(prefix.iter().map(|&value| value * inv_norm));
    }
    out
}
