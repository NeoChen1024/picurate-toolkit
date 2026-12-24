import unittest

import numpy as np
import torch

from picurate.dedupe.similarity import DistanceIndex, euclidean_distance, find_close_pairs_cross, find_close_pairs_self


def _embeddings(n, d, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((n, d)) * 5).astype(np.float16)


class DistanceIndexCpuTests(unittest.TestCase):
    def test_cpu_backend_matches_reference(self):
        emb = _embeddings(50, 16)
        index = DistanceIndex(emb, "cpu")
        self.assertFalse(index.use_triton)
        got = index.distances(10, 20, other_start=5).numpy()
        ref = euclidean_distance(emb[10:20].astype(np.float32), emb[5:].astype(np.float32))
        # torch.cdist uses the |a|^2 + |b|^2 - 2ab form for inputs this size, which loses ~1e-2 absolute precision
        # near zero distance for vectors of norm ~20. That is the known limitation of the fallback backend.
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=2e-2)

    def test_self_pairs_are_upper_triangular_and_cross_pairs_complete(self):
        emb = _embeddings(30, 4)
        emb[7] = emb[2]
        emb[25] = emb[2]
        index = DistanceIndex(emb, "cpu")
        ii, jj, dd = find_close_pairs_self(index, 1e-6, 0, 30)
        self.assertEqual(sorted(zip(ii.tolist(), jj.tolist())), [(2, 7), (2, 25), (7, 25)])
        self.assertTrue((dd <= 1e-6).all())

        other = DistanceIndex(emb[[2, 9]], "cpu")
        ii, jj, _ = find_close_pairs_cross(index, other, 1e-6, 0, 30)
        self.assertEqual(sorted(zip(ii.tolist(), jj.tolist())), [(2, 0), (7, 0), (9, 1), (25, 0)])

    def test_single_row_index_self_and_cross(self):
        one = _embeddings(1, 16)
        idx1 = DistanceIndex(one, "cpu")
        self.assertEqual(idx1.distances(0, 1).shape, (1, 1))
        self.assertAlmostEqual(float(idx1.distances(0, 1)[0, 0]), 0.0, places=5)
        ii, jj, _ = find_close_pairs_self(idx1, 1.0, 0, 1)
        self.assertEqual((len(ii), len(jj)), (0, 0))
        two = np.vstack([one, one + np.float16(10.0)])
        idx2 = DistanceIndex(two, "cpu")
        ci, cj, _ = find_close_pairs_cross(idx1, idx2, 0.1, 0, 1)
        self.assertEqual(list(zip(ci.tolist(), cj.tolist())), [(0, 0)])


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class DistanceIndexTritonTests(unittest.TestCase):
    def test_triton_backend_is_exact(self):
        emb = _embeddings(777, 1152, seed=1)
        index = DistanceIndex(emb, "cuda")
        self.assertTrue(index.use_triton)
        self.assertEqual(index.dbT.dtype, torch.float16)
        got = index.distances(100, 233, other_start=50).cpu().numpy().astype(np.float64)
        a = emb.astype(np.float64)
        ref = np.sqrt(((a[100:233, None, :] - a[None, 50:, :]) ** 2).sum(-1))
        self.assertLess(np.abs(got - ref).max(), 1e-3)
        # near-duplicates: the direct kernel must not suffer the cancellation of the matmul form
        emb2 = emb.copy()
        emb2[5] = emb2[4]
        emb2[6] = (emb2[4].astype(np.float32) + 1e-3).astype(np.float16)
        index2 = DistanceIndex(emb2, "cuda")
        d = index2.distances(4, 5).cpu().numpy()[0]
        self.assertEqual(d[5], 0.0)
        exact = np.linalg.norm(emb2[6].astype(np.float64) - emb2[4].astype(np.float64))
        self.assertAlmostEqual(float(d[6]), exact, places=4)

        # N == 1 degenerate stride(1) check (`PD-12`)
        one = _embeddings(1, 1152, seed=2)
        idx_one = DistanceIndex(one, "cuda")
        self.assertEqual(float(idx_one.distances(0, 1).cpu().numpy()[0, 0]), 0.0)
        d_cross = idx_one.distances(0, 1, other=index2).cpu().numpy()
        self.assertEqual(d_cross.shape, (1, 777))


if __name__ == "__main__":
    unittest.main()
