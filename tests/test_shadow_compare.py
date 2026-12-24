"""Unit tests for empty-set Jaccard handling and synthetic-copy recall in native/tools/shadow_compare.py."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import PIL.Image

_SHADOW_PATH = Path(__file__).resolve().parent.parent / "native" / "tools" / "shadow_compare.py"
_spec = importlib.util.spec_from_file_location("shadow_compare", _SHADOW_PATH)
assert _spec is not None and _spec.loader is not None
sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sc)


class EmptySetJaccardTests(unittest.TestCase):
    def test_jaccard_empty_sets_return_none(self):
        self.assertIsNone(sc._jaccard(set(), set()))
        self.assertEqual(sc._jaccard({(0, 1)}, set()), 0.0)
        self.assertEqual(sc._jaccard(set(), {(0, 1)}), 0.0)
        self.assertEqual(sc._jaccard({(0, 1)}, {(0, 1)}), 1.0)
        self.assertAlmostEqual(sc._jaccard({(0, 1), (1, 2)}, {(1, 2), (2, 3)}), 1.0 / 3.0)

    def test_compare_embeddings_handles_no_pairs_in_json_and_summary(self):
        # Three well-separated embeddings (pairwise distance >= 10): no pairs at 0.1 or 1.5.
        ref = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]], dtype=np.float32)
        cand = np.array([[0.01, 0.0], [10.02, 0.0], [0.0, 9.99]], dtype=np.float32)

        row = sc._compare_embeddings(ref, cand, [0.1, 1.5, 11.0])

        t_empty = row["thresholds"]["0.1"]
        self.assertEqual(t_empty["ref_pairs"], 0)
        self.assertEqual(t_empty["cand_pairs"], 0)
        self.assertIsNone(t_empty["pair_jaccard"])
        self.assertIsNone(t_empty["group_jaccard"])

        # JSON output serializes None as null.
        parsed = json.loads(json.dumps(row))
        self.assertIsNone(parsed["thresholds"]["0.1"]["pair_jaccard"])
        self.assertIsNone(parsed["thresholds"]["0.1"]["group_jaccard"])

        # Summary formatting shows "n/a (no pairs)" without crashing on None.
        empty_line = sc._format_threshold_line("0.1", t_empty)
        self.assertIn("jaccard=n/a (no pairs)", empty_line)
        self.assertEqual(empty_line.count("n/a (no pairs)"), 2)

        # Threshold with actual pairs formats numeric Jaccard.
        t_hit = row["thresholds"]["11"]
        self.assertEqual(t_hit["ref_pairs"], 2)
        self.assertEqual(t_hit["cand_pairs"], 2)
        self.assertEqual(t_hit["pair_jaccard"], 1.0)
        self.assertEqual(t_hit["group_jaccard"], 1.0)
        hit_line = sc._format_threshold_line("11", t_hit)
        self.assertIn("jaccard=1.0000", hit_line)


class SyntheticRecallTests(unittest.TestCase):
    def test_recall_quantiles_and_nearest_other_margin(self):
        # 4 originals in 2D; evaluate synthetic copies on subset [0, 2].
        # Original 0's nearest different image is original 1 (dist 5.0), which is outside the subset.
        # Original 2's nearest different image is original 3 (dist 7.0).
        orig = np.array(
            [
                [0.0, 0.0],
                [3.0, 4.0],
                [20.0, 0.0],
                [20.0, 7.0],
            ],
            dtype=np.float32,
        )
        subset = [0, 2]
        # Exact original-to-copy distances (0.5 and 2.0 are exact in float32, exercising the `<=` boundary):
        #   jpeg90: [0.05, 0.5]  -> <=0.1: 0.5, <=0.5: 1.0, <=1.5: 1.0
        #   half:   [0.5, 2.0]   -> <=0.1: 0.0, <=0.5: 0.5, <=1.5: 0.5
        variants = {
            "jpeg90": np.array([[0.05, 0.0], [20.0, 0.5]], dtype=np.float32),
            "half": np.array([[0.0, 0.5], [22.0, 0.0]], dtype=np.float32),
        }

        res = sc._evaluate_synthetic_backend(orig, subset, variants, thresholds=[0.1, 0.5, 1.5])

        no = res["nearest_other"]
        self.assertEqual(no["n"], 2)
        self.assertAlmostEqual(no["min"], 5.0, places=5)
        self.assertAlmostEqual(no["median"], 6.0, places=5)
        self.assertAlmostEqual(no["max"], 7.0, places=5)
        self.assertEqual(no["below_threshold"], {"0.1": 0, "0.5": 0, "1.5": 0})

        j90 = res["variants"]["jpeg90"]
        self.assertEqual(j90["n"], 2)
        self.assertAlmostEqual(j90["median"], 0.275, places=5)
        self.assertAlmostEqual(j90["p95"], 0.4775, places=5)
        self.assertAlmostEqual(j90["max"], 0.5, places=5)
        self.assertEqual(j90["recall"], {"0.1": 0.5, "0.5": 1.0, "1.5": 1.0})

        half = res["variants"]["half"]
        self.assertEqual(half["n"], 2)
        self.assertAlmostEqual(half["median"], 1.25, places=5)
        self.assertAlmostEqual(half["p95"], 1.925, places=5)
        self.assertAlmostEqual(half["max"], 2.0, places=5)
        self.assertEqual(half["recall"], {"0.1": 0.0, "0.5": 0.5, "1.5": 0.5})

        summary_lines = sc._format_synthetic_summary(
            {
                "sampled_count": 4,
                "subset_count": 2,
                "variants": ["jpeg90", "half"],
                "thresholds": [0.1, 0.5, 1.5],
                "backends": {"rust_w8a8": res},
            }
        )
        text = "\n".join(summary_lines)
        self.assertIn("nearest_other", text)
        self.assertIn("min=5.0000", text)
        self.assertIn("<=0.5:1.0000", text)

    def test_synthesize_variants_writes_only_to_temp_dir(self):
        im = PIL.Image.effect_mandelbrot((64, 48), (-2.0, -1.5, 1.0, 1.5), 16).convert("RGB")
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            by_var, flat = sc._synthesize_variants([im], [0], ("jpeg90", "half", "quarter"), out_dir)
            self.assertEqual(len(flat), 3)
            self.assertEqual(set(by_var), {"jpeg90", "half", "quarter"})
            for p in flat:
                self.assertEqual(p.parent, out_dir)
                self.assertTrue(p.is_file())
            with PIL.Image.open(by_var["half"][0]) as half_im:
                self.assertEqual(half_im.size, (32, 24))
            with PIL.Image.open(by_var["quarter"][0]) as q_im:
                self.assertEqual(q_im.size, (16, 12))
