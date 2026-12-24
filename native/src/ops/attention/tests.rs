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
            // Add an asymmetric non-zero key bias per channel so `CORE-01` key-mean subtraction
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

#[test]
fn windowed_int8_varlen_gqa_matches_fp32_across_tail_lengths() {
    // Guards `CORE-01` / `RC-01`: non-multiple-of-32 sequence lengths with `window < seq_len`
    // so `job.key_lo > 0` slices into `int8_k` / `int8_v` with unaligned tail KV panels.
    for &(q_heads, kv_heads, head_dim) in &[(4usize, 2usize, 64usize), (4, 2, 256), (4, 1, 128)] {
        for &window in &[8usize, 19, 32, 45] {
            let lengths = [19usize, 33, 47, 65, 95, 113, 145];
            let mut ranges = Vec::new();
            let mut positions = Vec::new();
            let mut cur = 0usize;
            for &len in &lengths {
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

            let mut scratch_fp32 = VarlenAttentionScratch::default();
            let mut scratch_int8 = VarlenAttentionScratch::default();
            let mut out_fp32 = vec![0.0f32; total * q_dim];
            let mut out_int8 = vec![0.0f32; total * q_dim];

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
                false,
                &mut scratch_fp32,
                &mut out_fp32,
            );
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
                true,
                &mut scratch_int8,
                &mut out_int8,
            );

            for &(s, e) in &ranges {
                let err = rel_l2(
                    &out_int8[s * q_dim..e * q_dim],
                    &out_fp32[s * q_dim..e * q_dim],
                );
                assert!(
                    err <= 1.2e-2,
                    "window={window} head_dim={head_dim} kv_heads={kv_heads} len={} rel_l2={err:.4e} > 1.2e-2",
                    e - s
                );
            }
        }
    }
}

#[test]
fn split_kv_is_bitwise_identical_across_thread_counts_and_batch_shapes() {
    // Guards `RC-02`: 1 thread vs 8 threads vs 16 threads AND solo vs mixed-batch execution.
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
