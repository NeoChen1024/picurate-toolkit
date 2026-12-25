//! Uniform-length bidirectional multi-head attention scheduler.

use super::{
    AttentionMask, Int8PackedKeys, Int8PackedValues, KEY_BLOCK, KvStripeJob, PrepackedKeys,
    QUERY_BLOCK, attention_scratch_len, core::attention_online_internal, deterministic_kv_splits,
    key_panels, pack_fp32_keys, pack_fp32_values, pack_int8_keys_head, pack_int8_values_head,
    padded_fp32_keys, reduce_split_kv_stripes, value_blocks, with_attention_workspace,
};
use crate::ops::elementwise::scatter_heads_row_major;
use rayon::prelude::*;

#[derive(Clone, Copy)]
struct BatchAttnJob {
    batch_index: usize,
    head: usize,
    qb: usize,
    qcount: usize,
}

/// Reusable cross-layer buffer set for uniform-length `[batch, seq_len, hidden]` MHA towers
/// (SigLIP2 text, SigLIP2 vision, EmbeddingGemma 2 vision).
#[derive(Default)]
pub struct BatchAttentionScratch {
    head_out: Vec<f32>,
    stripe_out: Vec<f32>,
    stripe_max: Vec<[f32; QUERY_BLOCK]>,
    stripe_sum: Vec<[f32; QUERY_BLOCK]>,
    stripes: Vec<KvStripeJob>,
    fp32_k: Vec<f32>,
    fp32_v: Vec<f32>,
    int8_k: Vec<u8>,
    int8_k_scales: Vec<f32>,
    int8_v: Vec<i8>,
    int8_v_scales: Vec<f32>,
    int8_v_colsums128: Vec<f32>,
    jobs: Vec<BatchAttnJob>,
}

/// Execute multi-head bidirectional attention over `[batch, seq_len, hidden]` (`hidden = heads * head_dim`),
/// flattening `(batch, head, 32-query block)` jobs across the worker pool in both FP32 and INT8 modes.
#[allow(clippy::too_many_arguments)]
pub fn bidirectional_batch_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch: usize,
    seq_len: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
    valid_mask: Option<&[u8]>,
    int8_mode: bool,
    scratch: &mut BatchAttentionScratch,
    out: &mut [f32],
) {
    let hidden = heads * head_dim;
    let total_tokens = batch * seq_len;
    assert_eq!(q.len(), total_tokens * hidden);
    assert_eq!(k.len(), total_tokens * hidden);
    assert_eq!(v.len(), total_tokens * hidden);
    assert_eq!(out.len(), total_tokens * hidden);
    if let Some(mask) = valid_mask {
        assert_eq!(mask.len(), total_tokens);
    }
    if total_tokens == 0 || hidden == 0 {
        return;
    }

    let instances = batch * heads;
    let use_int8 = int8_mode && head_dim % 4 == 0;
    scratch
        .head_out
        .resize(heads * total_tokens * head_dim, 0.0);

    let fp32_key_cols = padded_fp32_keys(seq_len);
    let fp32_k_per_head = head_dim * fp32_key_cols;
    let fp32_v_per_head = seq_len * head_dim;

    let k_panels = key_panels(seq_len);
    let k_bytes_per_head = k_panels * head_dim * 16;
    let padded_hd = head_dim.next_multiple_of(16);
    let v_blocks = value_blocks(seq_len);
    let v_bytes_per_head = v_blocks * 32 * padded_hd;
    let v_meta_per_head = v_blocks * padded_hd;

    if use_int8 {
        scratch.int8_k.resize(instances * k_bytes_per_head, 0);
        scratch.int8_k_scales.resize(instances * k_panels, 0.0);
        scratch.int8_v.resize(instances * v_bytes_per_head, 0);
        scratch
            .int8_v_scales
            .resize(instances * v_meta_per_head, 0.0);
        scratch
            .int8_v_colsums128
            .resize(instances * v_meta_per_head, 0.0);

        let pack_one = |inst: usize,
                        kd: &mut [u8],
                        ks: &mut [f32],
                        vd: &mut [i8],
                        vs: &mut [f32],
                        vcs: &mut [f32]| {
            let b = inst / heads;
            let head = inst % heads;
            let base = b * seq_len * hidden;
            let valid = valid_mask.map(|m| &m[b * seq_len..(b + 1) * seq_len]);
            pack_int8_keys_head(
                &k[base..base + seq_len * hidden],
                hidden,
                head * head_dim,
                head_dim,
                seq_len,
                valid,
                k_panels,
                kd,
                ks,
            );
            pack_int8_values_head(
                &v[base..base + seq_len * hidden],
                hidden,
                head * head_dim,
                head_dim,
                seq_len,
                valid,
                v_blocks,
                padded_hd,
                vd,
                vs,
                vcs,
            );
        };

        if crate::runtime::threads() > 1 && instances > 1 {
            crate::runtime::install(|| {
                scratch
                    .int8_k
                    .par_chunks_mut(k_bytes_per_head)
                    .zip(scratch.int8_k_scales.par_chunks_mut(k_panels))
                    .zip(scratch.int8_v.par_chunks_mut(v_bytes_per_head))
                    .zip(scratch.int8_v_scales.par_chunks_mut(v_meta_per_head))
                    .zip(scratch.int8_v_colsums128.par_chunks_mut(v_meta_per_head))
                    .enumerate()
                    .with_max_len(1)
                    .for_each(|(inst, ((((kd, ks), vd), vs), vcs))| {
                        pack_one(inst, kd, ks, vd, vs, vcs);
                    });
            });
        } else {
            for inst in 0..instances {
                pack_one(
                    inst,
                    &mut scratch.int8_k[inst * k_bytes_per_head..(inst + 1) * k_bytes_per_head],
                    &mut scratch.int8_k_scales[inst * k_panels..(inst + 1) * k_panels],
                    &mut scratch.int8_v[inst * v_bytes_per_head..(inst + 1) * v_bytes_per_head],
                    &mut scratch.int8_v_scales
                        [inst * v_meta_per_head..(inst + 1) * v_meta_per_head],
                    &mut scratch.int8_v_colsums128
                        [inst * v_meta_per_head..(inst + 1) * v_meta_per_head],
                );
            }
        }
    } else {
        scratch.fp32_k.resize(instances * fp32_k_per_head, 0.0);
        scratch.fp32_v.resize(instances * fp32_v_per_head, 0.0);
        let pack_one = |inst: usize, kd: &mut [f32], vd: &mut [f32]| {
            let b = inst / heads;
            let head = inst % heads;
            let base = b * seq_len * hidden;
            pack_fp32_keys(
                &k[base..base + seq_len * hidden],
                hidden,
                head * head_dim,
                head_dim,
                seq_len,
                fp32_key_cols,
                kd,
            );
            pack_fp32_values(
                &v[base..base + seq_len * hidden],
                hidden,
                head * head_dim,
                head_dim,
                seq_len,
                vd,
            );
        };
        if crate::runtime::threads() > 1 && instances > 1 && total_tokens >= 32 {
            crate::runtime::install(|| {
                scratch
                    .fp32_k
                    .par_chunks_mut(fp32_k_per_head)
                    .zip(scratch.fp32_v.par_chunks_mut(fp32_v_per_head))
                    .enumerate()
                    .with_max_len(1)
                    .for_each(|(inst, (kd, vd))| pack_one(inst, kd, vd));
            });
        } else {
            for inst in 0..instances {
                pack_one(
                    inst,
                    &mut scratch.fp32_k[inst * fp32_k_per_head..(inst + 1) * fp32_k_per_head],
                    &mut scratch.fp32_v[inst * fp32_v_per_head..(inst + 1) * fp32_v_per_head],
                );
            }
        }
    }

    scratch.jobs.clear();
    for b in 0..batch {
        for head in 0..heads {
            let mut qb = 0usize;
            while qb < seq_len {
                let qcount = (seq_len - qb).min(QUERY_BLOCK);
                scratch.jobs.push(BatchAttnJob {
                    batch_index: b,
                    head,
                    qb,
                    qcount,
                });
                qb += qcount;
            }
        }
    }

    let head_out_ptr = scratch.head_out.as_mut_ptr() as usize;
    let fp32_k = &scratch.fp32_k;
    let fp32_v = &scratch.fp32_v;
    let int8_k = &scratch.int8_k;
    let int8_ks = &scratch.int8_k_scales;
    let int8_v = &scratch.int8_v;
    let int8_vs = &scratch.int8_v_scales;
    let int8_vcs = &scratch.int8_v_colsums128;

    let run_job_range = |job: &BatchAttnJob,
                         key_begin: usize,
                         key_end: usize,
                         finalize: bool,
                         out_slice: &mut [f32]|
     -> ([f32; QUERY_BLOCK], [f32; QUERY_BLOCK]) {
        let inst = job.batch_index * heads + job.head;
        let b = job.batch_index;
        let head = job.head;
        let token_base = b * seq_len;
        let q_batch = &q[token_base * hidden..(token_base + seq_len) * hidden];
        let k_batch = &k[token_base * hidden..(token_base + seq_len) * hidden];
        let v_batch = &v[token_base * hidden..(token_base + seq_len) * hidden];
        let valid = valid_mask.map(|m| &m[token_base..token_base + seq_len]);
        with_attention_workspace(|ws| {
            let need = attention_scratch_len(QUERY_BLOCK, head_dim);
            if ws.scratch.len() < need {
                ws.scratch.resize(need, 0.0);
            }
            let mask = AttentionMask {
                valid,
                q_positions: None,
                k_positions: None,
                window: None,
                int8_qk: use_int8,
            };
            if use_int8 {
                attention_online_internal(
                    &q_batch[job.qb * hidden..],
                    hidden,
                    head * head_dim,
                    k_batch,
                    hidden,
                    head * head_dim,
                    Some(PrepackedKeys::Int8(Int8PackedKeys {
                        data: &int8_k[inst * k_bytes_per_head..(inst + 1) * k_bytes_per_head],
                        scales: &int8_ks[inst * k_panels..(inst + 1) * k_panels],
                        panels: k_panels,
                    })),
                    Some(Int8PackedValues {
                        data: &int8_v[inst * v_bytes_per_head..(inst + 1) * v_bytes_per_head],
                        scales: &int8_vs[inst * v_meta_per_head..(inst + 1) * v_meta_per_head],
                        colsums_128: &int8_vcs
                            [inst * v_meta_per_head..(inst + 1) * v_meta_per_head],
                        padded_head_dim: padded_hd,
                        blocks: v_blocks,
                    }),
                    v_batch,
                    hidden,
                    head * head_dim,
                    head_dim,
                    job.qcount,
                    seq_len,
                    key_begin,
                    key_end,
                    finalize,
                    scale,
                    mask,
                    out_slice,
                    head_dim,
                    0,
                    &mut ws.scratch[..need],
                    &mut ws.int8,
                )
            } else {
                attention_online_internal(
                    &q_batch[job.qb * hidden..],
                    hidden,
                    head * head_dim,
                    k_batch,
                    hidden,
                    head * head_dim,
                    Some(PrepackedKeys::Fp32 {
                        data: &fp32_k[inst * fp32_k_per_head..(inst + 1) * fp32_k_per_head],
                        stride: fp32_key_cols,
                    }),
                    None,
                    &fp32_v[inst * fp32_v_per_head..(inst + 1) * fp32_v_per_head],
                    head_dim,
                    0,
                    head_dim,
                    job.qcount,
                    seq_len,
                    key_begin,
                    key_end,
                    finalize,
                    scale,
                    mask,
                    out_slice,
                    head_dim,
                    0,
                    &mut ws.scratch[..need],
                    &mut ws.int8,
                )
            }
        })
    };

    let threads = crate::runtime::threads();
    let k_blocks = seq_len.div_ceil(KEY_BLOCK);
    let per_item_jobs = heads.saturating_mul(seq_len.div_ceil(QUERY_BLOCK));
    let splits = deterministic_kv_splits(per_item_jobs, k_blocks);
    if splits > 1 && !scratch.jobs.is_empty() {
        let block_elems = QUERY_BLOCK * head_dim;
        scratch.stripes.clear();
        for job_idx in 0..scratch.jobs.len() {
            for s in 0..splits {
                let b0 = s * k_blocks / splits;
                let b1 = (s + 1) * k_blocks / splits;
                scratch.stripes.push(KvStripeJob {
                    job_idx,
                    key_begin: b0 * KEY_BLOCK,
                    key_end: (b1 * KEY_BLOCK).min(seq_len),
                });
            }
        }
        let n_stripes = scratch.stripes.len();
        scratch.stripe_out.resize(n_stripes * block_elems, 0.0);
        scratch
            .stripe_max
            .resize(n_stripes, [f32::NEG_INFINITY; QUERY_BLOCK]);
        scratch.stripe_sum.resize(n_stripes, [0.0f32; QUERY_BLOCK]);

        let jobs_ref = &scratch.jobs;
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
                        let (m, l) =
                            run_job_range(job, stripe.key_begin, stripe.key_end, false, dst);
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
                let (m, l) = run_job_range(job, stripe.key_begin, stripe.key_end, false, dst);
                *smax = m;
                *ssum = l;
            }
        }

        for (job_idx, job) in scratch.jobs.iter().enumerate() {
            let s0 = job_idx * splits;
            let s1 = s0 + splits;
            let out_start =
                (job.head * total_tokens + job.batch_index * seq_len + job.qb) * head_dim;
            let dst = &mut scratch.head_out[out_start..out_start + job.qcount * head_dim];
            reduce_split_kv_stripes(
                &scratch.stripe_out[s0 * block_elems..s1 * block_elems],
                block_elems,
                &scratch.stripe_max[s0..s1],
                &scratch.stripe_sum[s0..s1],
                job.qcount,
                head_dim,
                dst,
                head_dim,
            );
        }
    } else if threads > 1 && scratch.jobs.len() > 1 && total_tokens >= 16 {
        let run_full = |job: &BatchAttnJob| {
            let out_start =
                (job.head * total_tokens + job.batch_index * seq_len + job.qb) * head_dim;
            // SAFETY: every `(head, batch_index, qb..qb+qcount)` job covers a mutually disjoint slice
            // of `head_out` (`[heads, batch * seq_len, head_dim]`).
            let out_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    (head_out_ptr as *mut f32).add(out_start),
                    job.qcount * head_dim,
                )
            };
            let _ = run_job_range(job, 0, seq_len, true, out_slice);
        };
        crate::runtime::install(|| {
            scratch.jobs.par_iter().with_max_len(1).for_each(run_full);
        });
    } else {
        for job in &scratch.jobs {
            let out_start =
                (job.head * total_tokens + job.batch_index * seq_len + job.qb) * head_dim;
            let out_slice = &mut scratch.head_out[out_start..out_start + job.qcount * head_dim];
            let _ = run_job_range(job, 0, seq_len, true, out_slice);
        }
    }

    scatter_heads_row_major(&scratch.head_out, heads, total_tokens, head_dim, out);
}
