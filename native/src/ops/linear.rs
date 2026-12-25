//! Unified 2D cache-blocked linear GEMM and fused multi-projection scheduler.
//!
//! Both FP32 (`[out/16, in, 16]`) and W8A8 INT8 (`[out/16, in/4, 16, 4]`) share the same 2D
//! `(row_bands x n_chunks)` panel partitioning so short queries (`rows < 12`) also parallelize
//! across output N-panels instead of falling back to single-threaded execution.

use crate::arena::{ArenaPool, active_or_fallback_pool};
use crate::model_dir::{Int8LinearWeight, LinearWeight};
use crate::simd::float::FloatIsa;
use crate::simd::int8::Int8Isa;
use crate::{dispatch_float_isa, dispatch_int8_isa};
use rayon::prelude::*;
use std::sync::{Arc, Mutex};

struct Fp32WorkspaceGuard {
    buf: Vec<f32>,
    owner: Arc<Mutex<ArenaPool>>,
}

impl Fp32WorkspaceGuard {
    fn take() -> Self {
        let owner = active_or_fallback_pool();
        let buf = owner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take_fp32_workspace();
        Self { buf, owner }
    }
}

impl Drop for Fp32WorkspaceGuard {
    fn drop(&mut self) {
        let buf = std::mem::take(&mut self.buf);
        if buf.capacity() > 0 {
            self.owner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .put_fp32_workspace(buf);
        }
    }
}

struct QuantWorkspaceGuard {
    ws: QuantWorkspace,
    owner: Arc<Mutex<ArenaPool>>,
}

impl QuantWorkspaceGuard {
    fn take() -> Self {
        let owner = active_or_fallback_pool();
        let ws = owner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take_quant_workspace();
        Self { ws, owner }
    }
}

impl Drop for QuantWorkspaceGuard {
    fn drop(&mut self) {
        let ws = std::mem::take(&mut self.ws);
        if ws.capacity_bytes() > 0 {
            self.owner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .put_quant_workspace(ws);
        }
    }
}

#[derive(Default)]
pub(crate) struct QuantWorkspace {
    q_x: Vec<u8>,
    abs_x: Vec<u8>,
    scale_a: Vec<f32>,
}

impl QuantWorkspace {
    pub(crate) fn capacity_bytes(&self) -> usize {
        self.q_x
            .capacity()
            .saturating_add(self.abs_x.capacity())
            .saturating_add(self.scale_a.capacity().saturating_mul(size_of::<f32>()))
    }

    fn resize(&mut self, rows: usize, mr: usize, in_dim: usize) {
        let padded_rows = rows.div_ceil(mr) * mr;
        let q_len = padded_rows * in_dim;
        if self.q_x.len() < q_len {
            self.q_x.resize(q_len, 0);
        } else {
            self.q_x.truncate(q_len);
        }
        self.q_x[rows * in_dim..].fill(0);
        if self.abs_x.len() < q_len {
            self.abs_x.resize(q_len, 0);
        } else {
            self.abs_x.truncate(q_len);
        }
        self.abs_x[rows * in_dim..].fill(0);
        if self.scale_a.len() < padded_rows {
            self.scale_a.resize(padded_rows, 0.0);
        } else {
            self.scale_a.truncate(padded_rows);
        }
        self.scale_a[rows..].fill(0.0);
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
struct Fp32Spec {
    out_dim: usize,
    weight_ptr: usize,
    bias_ptr: usize,
    out_ptr: usize,
}

#[derive(Clone, Copy)]
struct Int8Spec {
    out_dim: usize,
    packed_ptr: usize,
    scale_ptr: usize,
    colsum_ptr: usize,
    bias_ptr: usize,
    out_ptr: usize,
}

/// Smallest task of a GEMM, in multiply-adds.
const MIN_TASK_WORK: usize = 1 << 20;

/// Choose a balanced `(row_bands, n_chunks)` 2D task grid over `groups` M-blocks and `total_panels` N-panels.
///
/// The grid has about `runtime::task_slots()` tasks, and fewer if the tasks would be smaller than
/// `MIN_TASK_WORK`. It has at least one task for each thread.
fn select_2d_grid(
    rows: usize,
    mr: usize,
    in_dim: usize,
    total_panels: usize,
    total_out: usize,
    threads: usize,
    elem_bytes: usize,
) -> (bool, usize, usize) {
    let work = rows.saturating_mul(in_dim).saturating_mul(total_out);
    if threads <= 1 || total_panels == 0 || rows == 0 || work < 524_288 {
        return (false, 1, 1);
    }
    let slots = (work / MIN_TASK_WORK).clamp(threads, crate::runtime::task_slots().max(threads));
    let groups = rows.div_ceil(mr).max(1);
    let max_rows_band = (768 * 1024 / (in_dim.max(1) * elem_bytes)).max(mr * 2);
    let cache_bands = rows.div_ceil(max_rows_band).clamp(1, groups);
    let r_min = cache_bands;
    let r_max = groups.min(cache_bands.max(slots * 4));
    let c_max = total_panels.min(slots * 2).max(1);
    let mut best: Option<(f64, u64, usize, usize)> = None;
    // A grid has `tasks_min..=tasks_max` tasks. The column range of each `r` follows from that,
    // so the search does not visit the grids outside the range.
    let tasks_min = slots.min(groups * total_panels);
    let tasks_max = slots * 8;
    for r in r_min..=r_max {
        for c in tasks_min.div_ceil(r).max(1)..=c_max.min(tasks_max / r) {
            let tasks = r * c;
            let waves = tasks.div_ceil(slots);
            let traffic = (c as u64) * (rows as u64) + (r as u64) * (total_out as u64);
            let efficiency = ((waves * slots) as f64 / tasks as f64).max(1.0);
            let score = traffic as f64 * efficiency;
            if best.is_none_or(|cur| {
                score < cur.0 - 1e-9 || ((score - cur.0).abs() <= 1e-9 && traffic < cur.1)
            }) {
                best = Some((score, traffic, r, c));
            }
        }
    }
    let (r, c) = best.map_or(
        (
            groups.min(slots),
            (slots / groups.max(1)).clamp(1, total_panels),
        ),
        |(_, _, r, c)| (r, c),
    );
    (r * c > 1, r, c)
}

fn pack_fp32_activation_group(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    group: usize,
    dst_group: &mut [f32],
) {
    const MR: usize = 6;
    let base_row = group * MR;
    let valid = (rows - base_row).min(MR);
    if valid == MR {
        let r0 = &x[base_row * in_dim..(base_row + 1) * in_dim];
        let r1 = &x[(base_row + 1) * in_dim..(base_row + 2) * in_dim];
        let r2 = &x[(base_row + 2) * in_dim..(base_row + 3) * in_dim];
        let r3 = &x[(base_row + 3) * in_dim..(base_row + 4) * in_dim];
        let r4 = &x[(base_row + 4) * in_dim..(base_row + 5) * in_dim];
        let r5 = &x[(base_row + 5) * in_dim..(base_row + 6) * in_dim];
        for kk in 0..in_dim {
            let o = kk * MR;
            dst_group[o] = r0[kk];
            dst_group[o + 1] = r1[kk];
            dst_group[o + 2] = r2[kk];
            dst_group[o + 3] = r3[kk];
            dst_group[o + 4] = r4[kk];
            dst_group[o + 5] = r5[kk];
        }
    } else {
        dst_group.fill(0.0);
        for r in 0..valid {
            let src = &x[(base_row + r) * in_dim..(base_row + r + 1) * in_dim];
            for kk in 0..in_dim {
                dst_group[kk * MR + r] = src[kk];
            }
        }
    }
}

fn run_fp32_parts<I: FloatIsa>(isa: I, x: &[f32], rows: usize, in_dim: usize, specs: &[Fp32Spec]) {
    const MR: usize = 6;
    const KC: usize = 256;
    const MC: usize = 48;
    // Bound each `(jc, pc)` weight tile to 8 panels (`8 * 256 * 16 * 4 B = 128 KiB`) so `B_nc`
    // plus `A_mc` (`48 KiB`) stay resident inside a 256 KiB L2 cache (e.g. Broadwell) across `ic`.
    const NC_PANELS: usize = 8;
    let total_out: usize = specs.iter().map(|s| s.out_dim).sum();
    let mut spec_panel_ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(specs.len());
    let mut total_panels = 0usize;
    for (idx, spec) in specs.iter().enumerate() {
        let p = spec.out_dim / 16;
        spec_panel_ranges.push((idx, total_panels, total_panels + p));
        total_panels += p;
    }
    let threads = crate::runtime::threads();
    let groups = rows.div_ceil(MR);
    let (parallel, row_bands, n_chunks) = select_2d_grid(
        rows,
        MR,
        in_dim,
        total_panels,
        total_out,
        threads,
        size_of::<f32>(),
    );

    let mut packed_guard = Fp32WorkspaceGuard::take();
    let packed_act = &mut packed_guard.buf;
    let group_stride = in_dim * MR;
    packed_act.resize(groups * group_stride, 0.0);
    let packed_slice: &mut [f32] = packed_act;
    if parallel && rows * in_dim >= 32_768 && groups >= 2 {
        crate::runtime::install(|| {
            packed_slice
                .par_chunks_mut(group_stride)
                .enumerate()
                .with_max_len(crate::runtime::task_rows(groups, group_stride))
                .for_each(|(g, dst_g)| pack_fp32_activation_group(x, rows, in_dim, g, dst_g));
        });
    } else {
        for (g, dst_g) in packed_slice.chunks_exact_mut(group_stride).enumerate() {
            pack_fp32_activation_group(x, rows, in_dim, g, dst_g);
        }
    }
    let ap_ptr = packed_act.as_ptr() as usize;

    let exec_tile = |start_row: usize, end_row: usize, global_p0: usize, global_p1: usize| {
        for &(spec_idx, sp0, sp1) in &spec_panel_ranges {
            let lo = global_p0.max(sp0);
            let hi = global_p1.min(sp1);
            if lo >= hi {
                continue;
            }
            let panel_start = lo - sp0;
            let panel_end = hi - sp0;
            let spec = specs[spec_idx];
            let bias_base = (spec.bias_ptr != 0).then_some(spec.bias_ptr as *const f32);
            let mut jc = panel_start;
            while jc < panel_end {
                let p_end = (jc + NC_PANELS).min(panel_end);
                let mut pc = 0usize;
                while pc < in_dim {
                    let k_len = (in_dim - pc).min(KC);
                    let accumulate = pc > 0;
                    let mut ic = start_row;
                    while ic < end_row {
                        let m_end = (ic + MC).min(end_row);
                        unsafe {
                            isa.gemm_packed_panels(
                                ap_ptr as *const f32,
                                in_dim,
                                pc,
                                k_len,
                                spec.weight_ptr as *const f32,
                                jc,
                                p_end,
                                spec.out_ptr as *mut f32,
                                spec.out_dim,
                                ic,
                                m_end,
                                bias_base,
                                accumulate,
                            );
                        }
                        ic += MC;
                    }
                    pc += KC;
                }
                jc += NC_PANELS;
            }
        }
    };

    if parallel {
        let task_count = row_bands * n_chunks;
        crate::runtime::install(|| {
            (0..task_count)
                .into_par_iter()
                .with_max_len(1)
                .for_each(|task| {
                    let band = task / n_chunks;
                    let nc = task % n_chunks;
                    let g0 = band * groups / row_bands;
                    let g1 = (band + 1) * groups / row_bands;
                    if g0 >= g1 {
                        return;
                    }
                    let start_row = g0 * MR;
                    let end_row = (g1 * MR).min(rows);
                    let p0 = nc * total_panels / n_chunks;
                    let p1 = (nc + 1) * total_panels / n_chunks;
                    if p0 < p1 {
                        exec_tile(start_row, end_row, p0, p1);
                    }
                });
        });
    } else {
        exec_tile(0, rows, 0, total_panels);
    }
}

fn run_int8_parts<I: Int8Isa>(
    isa: I,
    x: &[f32],
    rows: usize,
    in_dim: usize,
    smooth_inv: Option<&[f32]>,
    specs: &[Int8Spec],
) {
    let mr = I::GEMM_MR;
    let mc = mr * 16;
    let total_out: usize = specs.iter().map(|s| s.out_dim).sum();
    let mut spec_panel_ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(specs.len());
    let mut total_panels = 0usize;
    for (idx, spec) in specs.iter().enumerate() {
        let p = spec.out_dim / 16;
        spec_panel_ranges.push((idx, total_panels, total_panels + p));
        total_panels += p;
    }
    let threads = crate::runtime::threads();
    let groups = rows.div_ceil(mr);
    let (parallel, row_bands, n_chunks) =
        select_2d_grid(rows, mr, in_dim, total_panels, total_out, threads, 1);

    let mut ws_guard = QuantWorkspaceGuard::take();
    let ws = &mut ws_guard.ws;
    ws.resize(rows, mr, in_dim);
    let qx_ptr = ws.q_x.as_ptr() as usize;
    let ax_ptr = ws.abs_x.as_ptr() as usize;
    let sa_ptr = ws.scale_a.as_ptr() as usize;
    let x_ptr = x.as_ptr() as usize;
    let sm_ptr = smooth_inv.map_or(0, |s| s.as_ptr() as usize);

    let exec_tile = |start_row: usize, end_row: usize, global_p0: usize, global_p1: usize| {
        let mut ic = start_row;
        while ic < end_row {
            let m_end = (ic + mc).min(end_row);
            for &(spec_idx, sp0, sp1) in &spec_panel_ranges {
                let lo = global_p0.max(sp0);
                let hi = global_p1.min(sp1);
                if lo >= hi {
                    continue;
                }
                let spec = specs[spec_idx];
                unsafe {
                    isa.gemm_panels(
                        qx_ptr as *const u8,
                        ax_ptr as *const u8,
                        sa_ptr as *const f32,
                        in_dim,
                        ic,
                        m_end,
                        spec.packed_ptr as *const i8,
                        spec.scale_ptr as *const f32,
                        spec.colsum_ptr as *const f32,
                        spec.bias_ptr as *const f32,
                        spec.bias_ptr != 0,
                        lo - sp0,
                        hi - sp0,
                        spec.out_ptr as *mut f32,
                        spec.out_dim,
                    );
                }
            }
            ic += mc;
        }
    };

    if parallel {
        crate::runtime::install(|| {
            {
                let _qp = crate::profile::scope(crate::profile::Phase::Quantization);
                if rows * in_dim >= 16_384 && groups >= 2 {
                    let q_band = crate::runtime::task_rows(groups, mr * in_dim);
                    let q_tasks = groups.div_ceil(q_band);
                    (0..q_tasks).into_par_iter().with_max_len(1).for_each(|t| {
                        let g0 = t * q_band;
                        let g1 = ((t + 1) * q_band).min(groups);
                        if g0 < g1 {
                            unsafe {
                                isa.quantize_activation_rows(
                                    x_ptr as *const f32,
                                    g0 * mr,
                                    (g1 * mr).min(rows),
                                    in_dim,
                                    sm_ptr as *const f32,
                                    qx_ptr as *mut u8,
                                    ax_ptr as *mut u8,
                                    sa_ptr as *mut f32,
                                );
                            }
                        }
                    });
                } else {
                    unsafe {
                        isa.quantize_activation_rows(
                            x_ptr as *const f32,
                            0,
                            rows,
                            in_dim,
                            sm_ptr as *const f32,
                            qx_ptr as *mut u8,
                            ax_ptr as *mut u8,
                            sa_ptr as *mut f32,
                        );
                    }
                }
            }
            let task_count = row_bands * n_chunks;
            (0..task_count)
                .into_par_iter()
                .with_max_len(1)
                .for_each(|task| {
                    let band = task / n_chunks;
                    let nc = task % n_chunks;
                    let g0 = band * groups / row_bands;
                    let g1 = (band + 1) * groups / row_bands;
                    if g0 >= g1 {
                        return;
                    }
                    let start_row = g0 * mr;
                    let end_row = (g1 * mr).min(rows);
                    let p0 = nc * total_panels / n_chunks;
                    let p1 = (nc + 1) * total_panels / n_chunks;
                    if p0 < p1 {
                        exec_tile(start_row, end_row, p0, p1);
                    }
                });
        });
    } else {
        {
            let _qp = crate::profile::scope(crate::profile::Phase::Quantization);
            unsafe {
                isa.quantize_activation_rows(
                    x_ptr as *const f32,
                    0,
                    rows,
                    in_dim,
                    sm_ptr as *const f32,
                    qx_ptr as *mut u8,
                    ax_ptr as *mut u8,
                    sa_ptr as *mut f32,
                );
            }
        }
        exec_tile(0, rows, 0, total_panels);
    }
}

/// `out = x @ weight^T + bias`, with `x` `[rows, in_dim]` and pre-packed `weight`.
pub fn linear(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    weight: LinearWeight<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let mut parts = [LinearPart {
        out_dim,
        weight,
        bias,
        out,
    }];
    linear_fused(x, rows, in_dim, &mut parts);
}

/// Evaluate one or more independent projections from `x` `[rows, in_dim]` in one fused dispatch.
pub fn linear_fused<'a>(x: &[f32], rows: usize, in_dim: usize, parts: &mut [LinearPart<'a>]) {
    assert_eq!(x.len(), rows * in_dim, "linear x shape");
    for part in parts.iter() {
        assert_eq!(
            part.out_dim % 16,
            0,
            "packed linear out_dim must be a multiple of 16"
        );
        assert_eq!(part.out.len(), rows * part.out_dim, "linear output shape");
        if let Some(bias) = part.bias {
            assert_eq!(bias.len(), part.out_dim, "linear bias shape");
        }
        match part.weight {
            LinearWeight::Fp32Packed(data) => {
                assert_eq!(
                    data.len(),
                    part.out_dim * in_dim,
                    "FP32 packed weight shape"
                );
            }
            LinearWeight::Int8Packed(Int8LinearWeight {
                packed,
                scales,
                colsums,
                smooth_inv,
                out_dim: w_out,
                in_dim: w_in,
            }) => {
                assert_eq!((w_out, w_in), (part.out_dim, in_dim), "INT8 weight dims");
                assert_eq!(in_dim % 4, 0, "INT8 in_dim must be divisible by 4");
                assert_eq!(packed.len(), part.out_dim * in_dim, "INT8 packed len");
                assert_eq!(scales.len(), part.out_dim);
                assert_eq!(colsums.len(), part.out_dim);
                if let Some(si) = smooth_inv {
                    assert_eq!(si.len(), in_dim);
                }
            }
        }
    }
    if parts.is_empty() || rows == 0 || in_dim == 0 {
        return;
    }

    let all_int8 = parts
        .iter()
        .all(|p| matches!(p.weight, LinearWeight::Int8Packed(_)) && p.out_dim > 0);
    if all_int8 {
        let LinearWeight::Int8Packed(first) = parts[0].weight else {
            unreachable!();
        };
        let same_smooth = parts.iter().all(
            |p| matches!(p.weight, LinearWeight::Int8Packed(w) if w.smooth_inv == first.smooth_inv),
        );
        if same_smooth {
            let specs: Vec<Int8Spec> = parts
                .iter()
                .map(|p| {
                    let LinearWeight::Int8Packed(w) = p.weight else {
                        unreachable!();
                    };
                    Int8Spec {
                        out_dim: p.out_dim,
                        packed_ptr: w.packed.as_ptr() as usize,
                        scale_ptr: w.scales.as_ptr() as usize,
                        colsum_ptr: w.colsums.as_ptr() as usize,
                        bias_ptr: p.bias.map_or(0, |b| b.as_ptr() as usize),
                        out_ptr: p.out.as_ptr() as *mut f32 as usize,
                    }
                })
                .collect();
            let _profile = crate::profile::scope(crate::profile::Phase::Linear);
            dispatch_int8_isa!(isa => {
                run_int8_parts(isa, x, rows, in_dim, first.smooth_inv, &specs);
            });
            return;
        }
    }

    let all_fp32 = parts
        .iter()
        .all(|p| matches!(p.weight, LinearWeight::Fp32Packed(_)) && p.out_dim > 0);
    if all_fp32 {
        let specs: Vec<Fp32Spec> = parts
            .iter()
            .map(|p| {
                let LinearWeight::Fp32Packed(data) = p.weight else {
                    unreachable!();
                };
                Fp32Spec {
                    out_dim: p.out_dim,
                    weight_ptr: data.as_ptr() as usize,
                    bias_ptr: p.bias.map_or(0, |b| b.as_ptr() as usize),
                    out_ptr: p.out.as_ptr() as *mut f32 as usize,
                }
            })
            .collect();
        let _profile = crate::profile::scope(crate::profile::Phase::Linear);
        dispatch_float_isa!(isa => {
            run_fp32_parts(isa, x, rows, in_dim, &specs);
        });
        return;
    }

    for part in parts.iter_mut() {
        if part.out_dim > 0 {
            linear(
                x,
                rows,
                in_dim,
                part.out_dim,
                part.weight,
                part.bias,
                part.out,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: u32) -> impl FnMut() -> u32 {
        let mut state = seed.wrapping_mul(0x9E37_79B9).wrapping_add(0x2545_f491);
        move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state >> 8
        }
    }

    fn floats(len: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut next = lcg(seed);
        (0..len)
            .map(|_| (next() as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale)
            .collect()
    }

    /// `(rows, in_dim, out_dim)`: row counts that end inside the 5-, 6- and 8-row microkernels,
    /// output widths with and without a 16-column tail after the 32-column panels.
    const SHAPES: [(usize, usize, usize); 7] = [
        (1, 4, 16),
        (5, 36, 48),
        (7, 100, 80),
        (13, 772, 48),
        (37, 100, 16),
        (64, 36, 80),
        (9, 1152, 32),
    ];

    /// Inputs and weights of one linear layer, in FP32 and in INT8.
    struct Case {
        rows: usize,
        in_dim: usize,
        out_dim: usize,
        x: Vec<f32>,
        bias: Vec<f32>,
        fp32_weight: Vec<f32>,
        packed: Vec<i8>,
        colsums: Vec<f32>,
        scales: Vec<f32>,
        smooth: Vec<f32>,
    }

    impl Case {
        fn new(seed: u32, rows: usize, in_dim: usize, out_dim: usize) -> Self {
            let mut x = floats(rows * in_dim, seed + 1, 3.0);
            if rows > 2 {
                // A token of zeros has the activation scale 0.
                x[in_dim..2 * in_dim].fill(0.0);
            }
            let bias = floats(out_dim, seed + 2, 0.5);
            let fp32_weight = floats(out_dim * in_dim, seed + 3, 0.2);
            // INT8 panels in `[out_dim / 16, in_dim / 4, 16, 4]` layout, values in `[-127, 127]`.
            let mut next = lcg(seed + 4);
            let packed: Vec<i8> = (0..out_dim * in_dim)
                .map(|_| ((next() % 255) as i32 - 127) as i8)
                .collect();
            let mut colsums = vec![0.0f32; out_dim];
            for (i, &w) in packed.iter().enumerate() {
                let panel = i / (in_dim * 16);
                let column = (i / 4) % 16;
                colsums[panel * 16 + column] += f32::from(w);
            }
            let scales: Vec<f32> = floats(out_dim, seed + 5, 0.004)
                .iter()
                .map(|v| v.abs() + 0.001)
                .collect();
            let smooth: Vec<f32> = floats(in_dim, seed + 6, 0.7)
                .iter()
                .map(|v| v + 1.2)
                .collect();
            Self {
                rows,
                in_dim,
                out_dim,
                x,
                bias,
                fp32_weight,
                packed,
                colsums,
                scales,
                smooth,
            }
        }

        fn bias(&self, with_extras: bool) -> Option<&[f32]> {
            with_extras.then_some(self.bias.as_slice())
        }

        fn int8_weight(&self, with_extras: bool) -> LinearWeight<'_> {
            LinearWeight::Int8Packed(Int8LinearWeight {
                packed: &self.packed,
                scales: &self.scales,
                colsums: &self.colsums,
                smooth_inv: with_extras.then_some(self.smooth.as_slice()),
                out_dim: self.out_dim,
                in_dim: self.in_dim,
            })
        }

        fn fp32(&self, with_extras: bool) -> Vec<f32> {
            let mut out = vec![0.0f32; self.rows * self.out_dim];
            let weight = LinearWeight::Fp32Packed(&self.fp32_weight);
            linear(
                &self.x,
                self.rows,
                self.in_dim,
                self.out_dim,
                weight,
                self.bias(with_extras),
                &mut out,
            );
            out
        }

        fn int8(&self, with_extras: bool) -> Vec<f32> {
            let mut out = vec![0.0f32; self.rows * self.out_dim];
            linear(
                &self.x,
                self.rows,
                self.in_dim,
                self.out_dim,
                self.int8_weight(with_extras),
                self.bias(with_extras),
                &mut out,
            );
            out
        }

        /// Three projections of one input, as the Q/K/V projections of a layer.
        fn int8_fused(&self, with_extras: bool) -> Vec<f32> {
            let mut outs = vec![vec![0.0f32; self.rows * self.out_dim]; 3];
            let mut parts: Vec<LinearPart<'_>> = outs
                .iter_mut()
                .map(|out| LinearPart {
                    out_dim: self.out_dim,
                    weight: self.int8_weight(with_extras),
                    bias: self.bias(with_extras),
                    out,
                })
                .collect();
            linear_fused(&self.x, self.rows, self.in_dim, &mut parts);
            outs.concat()
        }
    }

    /// The linear layer must give the same bits on every tier, in FP32 and in INT8.
    #[test]
    fn linear_gives_the_same_bits_on_every_tier() {
        let mut golden = crate::simd::TierGolden::new();
        let mut fp32_bits = Vec::new();
        let mut int8_bits = Vec::new();
        for (index, &(rows, in_dim, out_dim)) in SHAPES.iter().enumerate() {
            let case = Case::new(100 * index as u32, rows, in_dim, out_dim);
            for with_extras in [false, true] {
                fp32_bits.extend(crate::simd::same_bits_on_host_tiers(
                    &format!(
                        "linear FP32 rows={rows} in={in_dim} out={out_dim} bias={with_extras}"
                    ),
                    || case.fp32(with_extras),
                ));
                int8_bits.extend(crate::simd::same_bits_on_host_tiers(
                    &format!(
                        "linear INT8 rows={rows} in={in_dim} out={out_dim} bias={with_extras}"
                    ),
                    || case.int8(with_extras),
                ));
                int8_bits.extend(crate::simd::same_bits_on_host_tiers(
                    &format!("fused linear INT8 rows={rows} in={in_dim} out={out_dim}"),
                    || case.int8_fused(with_extras),
                ));
            }
        }
        golden.record("linear FP32", &fp32_bits, 0x8a7e_df21_bd97_ecc1);
        golden.record("linear INT8", &int8_bits, 0x6f04_faf7_2eb3_044d);
        golden.finish();
    }

    /// The task grid of a linear layer must not change the result. This shape has a grid of more
    /// tasks than threads, and its last row band and its last panel chunk are not full.
    #[test]
    fn linear_gives_the_same_bits_in_one_thread_and_in_a_group() {
        let (rows, in_dim, out_dim) = (203, 772, 304);
        let (parallel, row_bands, n_chunks) =
            select_2d_grid(rows, 6, in_dim, out_dim / 16, out_dim, 4, 4);
        assert!(parallel && row_bands * n_chunks > 4);
        let case = Case::new(900, rows, in_dim, out_dim);
        for with_extras in [false, true] {
            crate::runtime::same_bits_in_one_thread_and_in_a_group("linear FP32", || {
                case.fp32(with_extras)
            });
            crate::runtime::same_bits_in_one_thread_and_in_a_group("linear INT8", || {
                case.int8(with_extras)
            });
            crate::runtime::same_bits_in_one_thread_and_in_a_group("fused linear INT8", || {
                case.int8_fused(with_extras)
            });
        }
    }
}
