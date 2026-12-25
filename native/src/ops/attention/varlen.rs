//! Variable-length grouped-query and sliding-window attention scheduler.

use super::{
    AttentionMask, Int8PackedKeys, Int8PackedValues, KEY_BLOCK, KvStripeJob, PrepackedKeys,
    QUERY_BLOCK, attention_scratch_len, core::attention_online_internal, deterministic_kv_splits,
    key_panels, pack_int8_keys_head, pack_int8_values_head, reduce_split_kv_stripes, value_blocks,
    with_attention_workspace,
};
use rayon::prelude::*;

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
                scratch
                    .pack_tasks
                    .par_iter()
                    .with_max_len(1)
                    .for_each(run_pack);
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
    // Deterministic Split-KV: the stripe count of a job is derived solely from that sequence's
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
                    .with_max_len(1)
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
                .with_max_len(1)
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
