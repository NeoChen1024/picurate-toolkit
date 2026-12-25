use super::*;
use crate::runtime::build_worker_groups;

fn make_pseudo_random(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|i| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
            let unit = ((v >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
            // Add an asymmetric non-zero key bias per channel so INT8 key-mean subtraction
            // errors on non-32-aligned tail tiles surface immediately (`rel_l2 > 1.0` when broken).
            unit * scale + ((i % 17) as f32 - 4.0) * 0.35
        })
        .collect()
}

fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = f64::from(x) - f64::from(y);
        num += d * d;
        den += f64::from(y) * f64::from(y);
    }
    (num.sqrt() / den.sqrt().max(1e-12)) as f32
}

/// Scaled dot-product attention in `f64`, one query at a time, without blocks, panels or SIMD.
///
/// Query head `h` reads key/value head `h / (q_heads / kv_heads)`. A query sees the keys of its
/// own sequence that are valid and at most `window` positions away. A token position is the
/// token offset in its sequence.
#[allow(clippy::too_many_arguments)]
fn reference_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    ranges: &[(usize, usize)],
    key_valid: Option<&[u8]>,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    window: Option<usize>,
    scale: f32,
) -> Vec<f32> {
    let q_dim = q_heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let group = q_heads / kv_heads;
    let mut out = vec![0.0f32; q.len()];
    for &(start, end) in ranges {
        for qt in start..end {
            for head in 0..q_heads {
                let kv_off = (head / group) * head_dim;
                let q_row = &q[qt * q_dim + head * head_dim..][..head_dim];
                let keys: Vec<usize> = (start..end)
                    .filter(|&kt| key_valid.is_none_or(|m| m[kt] != 0))
                    .filter(|&kt| window.is_none_or(|w| qt.abs_diff(kt) <= w))
                    .collect();
                let scores: Vec<f64> = keys
                    .iter()
                    .map(|&kt| {
                        let k_row = &k[kt * kv_dim + kv_off..][..head_dim];
                        let dot: f64 = q_row
                            .iter()
                            .zip(k_row)
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum();
                        dot * f64::from(scale)
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|&s| (s - max).exp()).collect();
                let total: f64 = weights.iter().sum();
                let mut acc = vec![0.0f64; head_dim];
                for (&kt, &w) in keys.iter().zip(&weights) {
                    let v_row = &v[kt * kv_dim + kv_off..][..head_dim];
                    for (a, &x) in acc.iter_mut().zip(v_row) {
                        *a += w / total * f64::from(x);
                    }
                }
                let dst = &mut out[qt * q_dim + head * head_dim..][..head_dim];
                for (d, &a) in dst.iter_mut().zip(&acc) {
                    *d = a as f32;
                }
            }
        }
    }
    out
}

/// `(q_heads, kv_heads, head_dim)` of the attention tests. 72 is the SigLIP2 head dimension.
/// 72, 40 and 20 are not multiples of 16 and 48 is not a multiple of 32, so each tier runs its
/// kernel for the narrow last value panel of a head. 64, 128 and 256 have full panels only.
const TEST_GEOMETRIES: [(usize, usize, usize); 7] = [
    (4, 2, 64),
    (4, 2, 256),
    (4, 1, 128),
    (4, 2, 72),
    (4, 1, 40),
    (2, 2, 48),
    (4, 2, 20),
];

/// Sequence lengths that are not multiples of the 4-key group, the 16-key panel or the 32-key
/// block, from one key up to several blocks.
const TEST_LENGTHS: [usize; 9] = [1, 3, 19, 33, 47, 65, 95, 113, 145];

/// Limits for the relative L2 error against [`reference_attention`]. On the AVX2 tier the largest
/// errors of these cases are 2.9e-6 (FP32) and 1.15e-2 (INT8, a sequence of 3 keys).
const FP32_TOLERANCE: f32 = 1e-5;
const INT8_TOLERANCE: f32 = 2e-2;

#[test]
fn windowed_varlen_attention_matches_reference_across_head_dims_and_tail_lengths() {
    // Sequence lengths that are not multiples of 32 with `window < seq_len`, so `job.key_lo > 0`
    // slices into `int8_k` / `int8_v` at unaligned tail KV panels.
    crate::simd::for_each_host_isa(|isa| {
        for &(q_heads, kv_heads, head_dim) in &TEST_GEOMETRIES {
            for &window in &[8usize, 19, 32, 45] {
                let mut ranges = Vec::new();
                let mut positions = Vec::new();
                let mut cur = 0usize;
                for &len in &TEST_LENGTHS {
                    ranges.push((cur, cur + len));
                    positions.extend(0..len);
                    cur += len;
                }
                let total = cur;
                let q_dim = q_heads * head_dim;
                let kv_dim = kv_heads * head_dim;
                let scale = 1.0 / (head_dim as f32).sqrt();
                let q = make_pseudo_random(total * q_dim, 101 + window as u64, 1.2);
                let k = make_pseudo_random(total * kv_dim, 202 + head_dim as u64, 1.5);
                let v = make_pseudo_random(total * kv_dim, 303 + kv_heads as u64, 1.1);
                let expected = reference_attention(
                    &q,
                    &k,
                    &v,
                    &ranges,
                    None,
                    q_heads,
                    kv_heads,
                    head_dim,
                    Some(window),
                    scale,
                );

                for (int8, tolerance) in [(false, FP32_TOLERANCE), (true, INT8_TOLERANCE)] {
                    let mut scratch = VarlenAttentionScratch::default();
                    let mut out = vec![0.0f32; total * q_dim];
                    varlen_gqa_attention(
                        &q,
                        &k,
                        &v,
                        &positions,
                        &ranges,
                        None,
                        q_heads,
                        kv_heads,
                        head_dim,
                        Some(window),
                        scale,
                        int8,
                        &mut scratch,
                        &mut out,
                    );
                    for &(s, e) in &ranges {
                        let err =
                            rel_l2(&out[s * q_dim..e * q_dim], &expected[s * q_dim..e * q_dim]);
                        assert!(
                            err <= tolerance,
                            "isa={} int8={int8} window={window} head_dim={head_dim} kv_heads={kv_heads} len={} rel_l2={err:.4e} > {tolerance:e}",
                            isa.as_str(),
                            e - s
                        );
                    }
                }
            }
        }
    });
}

#[test]
fn bidirectional_attention_matches_reference_across_head_dims_and_tail_lengths() {
    crate::simd::for_each_host_isa(|isa| {
        for &(heads, _, head_dim) in &TEST_GEOMETRIES {
            for &seq_len in &TEST_LENGTHS {
                let batch = 2usize;
                let hidden = heads * head_dim;
                let total = batch * seq_len;
                let scale = 1.0 / (head_dim as f32).sqrt();
                let q = make_pseudo_random(total * hidden, 404 + seq_len as u64, 1.2);
                let k = make_pseudo_random(total * hidden, 505 + head_dim as u64, 1.5);
                let v = make_pseudo_random(total * hidden, 606 + heads as u64, 1.1);
                let ranges = [(0usize, seq_len), (seq_len, total)];
                // The second item ends in padding, like a picture with fewer patches than the budget.
                let mut padded = vec![1u8; total];
                padded[total - seq_len / 3..].fill(0);

                for valid in [None, Some(padded.as_slice())] {
                    let expected = reference_attention(
                        &q, &k, &v, &ranges, valid, heads, heads, head_dim, None, scale,
                    );
                    for (int8, tolerance) in [(false, FP32_TOLERANCE), (true, INT8_TOLERANCE)] {
                        let mut scratch = BatchAttentionScratch::default();
                        let mut out = vec![0.0f32; total * hidden];
                        bidirectional_batch_attention(
                            &q,
                            &k,
                            &v,
                            batch,
                            seq_len,
                            heads,
                            head_dim,
                            scale,
                            valid,
                            int8,
                            &mut scratch,
                            &mut out,
                        );
                        for &(s, e) in &ranges {
                            let err = rel_l2(
                                &out[s * hidden..e * hidden],
                                &expected[s * hidden..e * hidden],
                            );
                            assert!(
                                err <= tolerance,
                                "isa={} int8={int8} heads={heads} head_dim={head_dim} seq_len={seq_len} masked={} item={} rel_l2={err:.4e} > {tolerance:e}",
                                isa.as_str(),
                                valid.is_some(),
                                s / seq_len
                            );
                        }
                    }
                }
            }
        }
    });
}

#[test]
fn split_kv_is_bitwise_identical_across_thread_counts_and_batch_shapes() {
    // Split-KV determinism: 1 thread vs 8 threads vs 16 threads AND solo vs mixed-batch execution.
    let (q_heads, kv_heads, head_dim) = (4usize, 2usize, 64usize);
    let q_dim = q_heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let len_a = 199usize; // Triggers Split-KV (`seq_base_jobs = 26 < 64`, `k_blocks = 7 >= 4`)
    let len_b = 611usize; // Does not split (`seq_base_jobs = 78 >= 64`)
    let total = len_a + len_b;
    let q = make_pseudo_random(total * q_dim, 777, 1.0);
    let k = make_pseudo_random(total * kv_dim, 888, 1.0);
    let v = make_pseudo_random(total * kv_dim, 999, 1.0);
    let mut pos_both = (0..len_a).collect::<Vec<_>>();
    pos_both.extend(0..len_b);
    let ranges_both = [(0usize, len_a), (len_a, total)];

    let run_on_threads = |n_threads: usize,
                          q_in: &[f32],
                          k_in: &[f32],
                          v_in: &[f32],
                          pos_in: &[usize],
                          ranges_in: &[(usize, usize)]|
     -> Vec<f32> {
        let wg = build_worker_groups(n_threads, 1).unwrap();
        wg[0].install(|| {
            let mut scratch = VarlenAttentionScratch::default();
            let mut out = vec![0.0f32; pos_in.len() * q_dim];
            varlen_gqa_attention(
                q_in,
                k_in,
                v_in,
                pos_in,
                ranges_in,
                None,
                q_heads,
                kv_heads,
                head_dim,
                None,
                1.0 / (head_dim as f32).sqrt(),
                true,
                &mut scratch,
                &mut out,
            );
            out
        })
    };

    let out_t1 = run_on_threads(1, &q, &k, &v, &pos_both, &ranges_both);
    let out_t4 = run_on_threads(4, &q, &k, &v, &pos_both, &ranges_both);
    let out_t16 = run_on_threads(16, &q, &k, &v, &pos_both, &ranges_both);
    assert_eq!(out_t1, out_t4);
    assert_eq!(out_t1, out_t16);

    let solo_a = run_on_threads(
        8,
        &q[..len_a * q_dim],
        &k[..len_a * kv_dim],
        &v[..len_a * kv_dim],
        &pos_both[..len_a],
        &[(0, len_a)],
    );
    let solo_b = run_on_threads(
        8,
        &q[len_a * q_dim..],
        &k[len_a * kv_dim..],
        &v[len_a * kv_dim..],
        &pos_both[len_a..],
        &[(0, len_b)],
    );
    assert_eq!(&out_t1[..len_a * q_dim], solo_a.as_slice());
    assert_eq!(&out_t1[len_a * q_dim..], solo_b.as_slice());
}

/// The attention kernels must give the same bits on every tier of the host, in FP32 and in INT8,
/// for key counts that end inside a 16-key panel and a 32-key block and for head widths that end
/// inside a vector.
#[test]
fn attention_gives_the_same_bits_on_every_tier() {
    let mut golden = crate::simd::TierGolden::new();
    // Result bits of the FP32 cases and of the INT8 cases of one group.
    let mut group = [Vec::new(), Vec::new()];
    for &(q_heads, kv_heads, head_dim) in &TEST_GEOMETRIES {
        for window in [None, Some(19usize)] {
            let mut ranges = Vec::new();
            let mut positions = Vec::new();
            let mut cur = 0usize;
            for &len in &TEST_LENGTHS {
                ranges.push((cur, cur + len));
                positions.extend(0..len);
                cur += len;
            }
            let total = cur;
            let q_dim = q_heads * head_dim;
            let kv_dim = kv_heads * head_dim;
            let scale = 1.0 / (head_dim as f32).sqrt();
            let q = make_pseudo_random(total * q_dim, 707, 1.2);
            let k = make_pseudo_random(total * kv_dim, 808 + head_dim as u64, 1.5);
            let v = make_pseudo_random(total * kv_dim, 909 + kv_heads as u64, 1.1);
            // Some keys are padding, so a block holds masked scores.
            let key_valid: Vec<u8> = (0..total).map(|t| u8::from(t % 7 != 5)).collect();
            for int8 in [false, true] {
                for mask in [None, Some(key_valid.as_slice())] {
                    group[usize::from(int8)].extend(crate::simd::same_bits_on_host_tiers(
                        &format!(
                            "varlen attention int8={int8} heads={q_heads}/{kv_heads} head_dim={head_dim} window={window:?} masked={}",
                            mask.is_some()
                        ),
                        || {
                            let mut scratch = VarlenAttentionScratch::default();
                            let mut out = vec![0.0f32; total * q_dim];
                            varlen_gqa_attention(
                                &q,
                                &k,
                                &v,
                                &positions,
                                &ranges,
                                mask,
                                q_heads,
                                kv_heads,
                                head_dim,
                                window,
                                scale,
                                int8,
                                &mut scratch,
                                &mut out,
                            );
                            out
                        },
                    ));
                }
            }
        }
    }
    golden.record("varlen attention FP32", &group[0], 0xcbb6_1a98_0d2e_aa8c);
    golden.record("varlen attention INT8", &group[1], 0x296d_491b_5d6c_4817);
    group = [Vec::new(), Vec::new()];

    // Bidirectional batch attention: the path of the vision towers, with padding at the end.
    for &(heads, _, head_dim) in &TEST_GEOMETRIES {
        for &seq_len in &TEST_LENGTHS {
            let batch = 2usize;
            let hidden = heads * head_dim;
            let total = batch * seq_len;
            let scale = 1.0 / (head_dim as f32).sqrt();
            let q = make_pseudo_random(total * hidden, 1010 + seq_len as u64, 1.2);
            let k = make_pseudo_random(total * hidden, 1111 + head_dim as u64, 1.5);
            let v = make_pseudo_random(total * hidden, 1212 + heads as u64, 1.1);
            let mut padded = vec![1u8; total];
            padded[total - seq_len / 3..].fill(0);
            for int8 in [false, true] {
                for valid in [None, Some(padded.as_slice())] {
                    group[usize::from(int8)].extend(crate::simd::same_bits_on_host_tiers(
                        &format!(
                            "bidirectional attention int8={int8} heads={heads} head_dim={head_dim} seq_len={seq_len} masked={}",
                            valid.is_some()
                        ),
                        || {
                            let mut scratch = BatchAttentionScratch::default();
                            let mut out = vec![0.0f32; total * hidden];
                            bidirectional_batch_attention(
                                &q,
                                &k,
                                &v,
                                batch,
                                seq_len,
                                heads,
                                head_dim,
                                scale,
                                valid,
                                int8,
                                &mut scratch,
                                &mut out,
                            );
                            out
                        },
                    ));
                }
            }
        }
    }
    golden.record(
        "bidirectional attention FP32",
        &group[0],
        0x8738_b607_04fd_09dc,
    );
    golden.record(
        "bidirectional attention INT8",
        &group[1],
        0xe021_402d_3e53_b699,
    );
    group = [Vec::new(), Vec::new()];

    // Two long sequences: one splits its keys into stripes, the other does not.
    let (q_heads, kv_heads, head_dim) = (4usize, 2usize, 64usize);
    let (len_a, len_b) = (199usize, 611usize);
    let total = len_a + len_b;
    let q = make_pseudo_random(total * q_heads * head_dim, 1313, 1.0);
    let k = make_pseudo_random(total * kv_heads * head_dim, 1414, 1.0);
    let v = make_pseudo_random(total * kv_heads * head_dim, 1515, 1.0);
    let mut positions = (0..len_a).collect::<Vec<_>>();
    positions.extend(0..len_b);
    let ranges = [(0usize, len_a), (len_a, total)];
    for int8 in [false, true] {
        group[usize::from(int8)].extend(crate::simd::same_bits_on_host_tiers(
            &format!("long varlen attention int8={int8}"),
            || {
                let mut scratch = VarlenAttentionScratch::default();
                let mut out = vec![0.0f32; total * q_heads * head_dim];
                varlen_gqa_attention(
                    &q,
                    &k,
                    &v,
                    &positions,
                    &ranges,
                    None,
                    q_heads,
                    kv_heads,
                    head_dim,
                    None,
                    1.0 / (head_dim as f32).sqrt(),
                    int8,
                    &mut scratch,
                    &mut out,
                );
                out
            },
        ));
    }
    golden.record(
        "long varlen attention FP32",
        &group[0],
        0xa7f2_92a0_ccc0_53fc,
    );
    golden.record(
        "long varlen attention INT8",
        &group[1],
        0xa060_d2e9_5007_8294,
    );
    golden.finish();
}
