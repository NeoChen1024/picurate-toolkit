import os
import tempfile
import unittest

import numpy as np

from picurate.dedupe.db_store import EmbeddingDB, ImageRecord, ModelMismatchError


def rec(path, mtime=1.0, size=1, width=4, height=3, fmt="JPEG"):
    return ImageRecord(path, mtime, size, width, height, fmt, blake3=bytes(32))


class EmbeddingDBTests(unittest.TestCase):

    def test_roundtrip_upsert_load_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "nested", "db.sqlite")
            vecs = np.arange(12, dtype=np.float32).reshape(3, 4)
            with EmbeddingDB(path) as db:
                db.ensure_model("model-a")
                db.upsert([(rec(f"{i}.jpg", 100.0 + i, 10 * i), vecs[i]) for i in range(3)])
                self.assertEqual(db.dim, 4)
                self.assertEqual(len(db), 3)
                self.assertEqual(db.load_index(), {rec(f"{i}.jpg").id: 100.0 + i for i in range(3)})

                # replace one row, delete another
                db.upsert([(rec("1.jpg", 999.0, 1), vecs[1] * 2)])
                self.assertEqual(db.delete([rec("2.jpg").id]), 1)

            with EmbeddingDB(path) as db:
                records, arr = db.load_all()
                self.assertEqual([r.path for r in records], ["0.jpg", "1.jpg"])
                self.assertEqual(records[1], rec("1.jpg", 999.0, 1))
                self.assertEqual(records[0].pixels, 4 * 3)
                self.assertEqual(arr.dtype, np.float16)
                self.assertEqual(arr.shape, (2, 4))
                np.testing.assert_array_equal(arr[0], vecs[0])
                np.testing.assert_array_equal(arr[1], vecs[1] * 2)
                self.assertTrue(arr.flags.writeable)

    def test_model_mismatch_raises_unless_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "db.sqlite")
            with EmbeddingDB(path) as db:
                db.ensure_model("model-a")
                db.upsert([(rec("a.jpg"), np.zeros(2, dtype=np.float32))])
            with EmbeddingDB(path) as db:
                with self.assertRaises(ModelMismatchError):
                    db.ensure_model("model-b")
                db.ensure_model("model-b", reset_on_mismatch=True)
                self.assertEqual(len(db), 0)
                self.assertEqual(db.model_id, "model-b")
                self.assertIsNone(db.dim)

    def test_encoder_dtype_mismatch_and_legacy_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Legacy DB without encoder_dtype stays compatible
            legacy_path = os.path.join(tmp, "legacy.sqlite")
            with EmbeddingDB(legacy_path) as db:
                db.ensure_model("model-a")
                db.upsert([(rec("a.jpg"), np.zeros(2, dtype=np.float32))])
            with EmbeddingDB(legacy_path) as db:
                db.ensure_model("model-a", encoder_dtype="fp16")
                self.assertEqual(len(db), 1)

            # New DB bound with encoder_dtype refuses mixing fp16 and fp32 without reset
            typed_path = os.path.join(tmp, "typed.sqlite")
            with EmbeddingDB(typed_path) as db:
                db.ensure_model("model-a", encoder_dtype="fp16")
                db.upsert([(rec("a.jpg"), np.zeros(2, dtype=np.float32))])
            with EmbeddingDB(typed_path) as db:
                db.ensure_model("model-a", encoder_dtype="fp16")
                with self.assertRaises(ModelMismatchError):
                    db.ensure_model("model-a", encoder_dtype="fp32")
                db.ensure_model("model-a", encoder_dtype="fp32", reset_on_mismatch=True)
                self.assertEqual(len(db), 0)
                self.assertEqual(db.encoder_dtype, "fp32")


if __name__ == "__main__":
    unittest.main()
