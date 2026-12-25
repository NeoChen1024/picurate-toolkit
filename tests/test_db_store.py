import os
import tempfile
import unittest

import numpy as np

from picurate.dedupe.db_store import EmbeddingDB, ImageRecord, ModelMismatchError, load_database, load_rows
from picurate.dedupe.encoding_pipeline import reuse_embeddings, update_database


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

    def test_strict_decode_policy_and_encoder_dtype_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Non-empty DB lacking encoder_dtype is refused when an explicit encoder_dtype is requested
            legacy_path = os.path.join(tmp, "legacy.sqlite")
            with EmbeddingDB(legacy_path) as db:
                db.ensure_model("model-a")
                db.upsert([(rec("a.jpg"), np.zeros(2, dtype=np.float32))])
            with EmbeddingDB(legacy_path) as db:
                with self.assertRaises(ModelMismatchError):
                    db.ensure_model("model-a", encoder_dtype="fp16")
                db.ensure_model("model-a", encoder_dtype="fp16", reset_on_mismatch=True)
                self.assertEqual(len(db), 0)
                self.assertEqual(db.encoder_dtype, "fp16")
                self.assertEqual(db.decode_policy, "rgb8-exif-grey128-v1")

            # Non-empty DB lacking decode_policy is refused until reset_on_mismatch rebuilds it
            typed_path = os.path.join(tmp, "typed.sqlite")
            with EmbeddingDB(typed_path) as db:
                db.ensure_model("model-a", encoder_dtype="fp16")
                db.upsert([(rec("a.jpg"), np.zeros(2, dtype=np.float32))])
                db.conn.execute("DELETE FROM meta WHERE key = 'decode_policy'")
                db.conn.commit()
            with EmbeddingDB(typed_path) as db:
                with self.assertRaises(ModelMismatchError):
                    db.ensure_model("model-a", encoder_dtype="fp16")
                db.ensure_model("model-a", encoder_dtype="fp16", reset_on_mismatch=True)
                self.assertEqual(len(db), 0)
                self.assertEqual(db.decode_policy, "rgb8-exif-grey128-v1")
                self.assertEqual(db.encoder_dtype, "fp16")
                db.upsert([(rec("a.jpg"), np.zeros(2, dtype=np.float32))])

            # Precision mismatch (fp16 vs fp32) is refused without reset, and reset_on_mismatch rebinds cleanly
            with EmbeddingDB(typed_path) as db:
                db.ensure_model("model-a", encoder_dtype="fp16")
                with self.assertRaises(ModelMismatchError):
                    db.ensure_model("model-a", encoder_dtype="fp32")
                db.ensure_model("model-a", encoder_dtype="fp32", reset_on_mismatch=True)
                self.assertEqual(len(db), 0)
                self.assertEqual(db.encoder_dtype, "fp32")

    def test_readers_and_reuse_refuse_another_binding(self):
        """Rows of another decode policy or precision are never matched, copied or extended."""

        class Encoder:
            model_id = "model-a"
            encoder_dtype = "fp32"

        with tempfile.TemporaryDirectory() as tmp:
            current, legacy, single = (os.path.join(tmp, name) for name in ("current.sqlite", "legacy.sqlite", "fp32.sqlite"))
            for path in (current, legacy, single):
                with EmbeddingDB(path) as db:
                    db.ensure_model("model-a", encoder_dtype="fp32" if path == single else "fp16")
                    db.upsert([(rec("a.jpg"), np.zeros(2, dtype=np.float32))])
            with EmbeddingDB(legacy) as db:
                db.conn.execute("DELETE FROM meta WHERE key = 'decode_policy'")
            self.assertEqual(len(load_database(current)[0]), 1)
            self.assertEqual(load_rows(current, [rec("a.jpg").id])[0], "model-a")
            with self.assertRaises(ModelMismatchError):
                load_database(legacy)
            with self.assertRaises(ModelMismatchError):
                load_rows(legacy, [rec("a.jpg").id])
            with EmbeddingDB(current) as db:
                with self.assertRaisesRegex(RuntimeError, "decode policy"):
                    reuse_embeddings(db, {}, [], legacy)
                with self.assertRaisesRegex(RuntimeError, "precision"):
                    reuse_embeddings(db, {}, [], single)
            # The update passes the precision of its encoder on: an fp32 encoder does not extend fp16 rows.
            with self.assertRaisesRegex(RuntimeError, "precision"):
                update_database(Encoder(), {}, [], current)
            with EmbeddingDB(current) as db:
                self.assertEqual((len(db), db.encoder_dtype), (1, "fp16"))


class NativeBindingTests(unittest.TestCase):
    def test_database_binding_is_the_one_that_the_daemon_states(self):
        """The client binds a database to the precision token of the daemon. It does not build a token itself."""
        from unittest import mock

        from picurate.common.native_client import SIGLIP_API_MODEL, NativeDaemonClient, NativeDaemonError

        tower = "naflexvit_so400m_patch16_siglip.v2_webli"

        def models(precision, **changes):
            entry = {
                "id": SIGLIP_API_MODEL,
                "precision": precision,
                "dtype_name": f"native-{precision}",
                "database_model_id": tower,
                "bound_database_model_id": f"{tower}:native-{precision}@1024",
                "patch_budget": 1024,
                "image_supported": True,
            }
            entry.update(changes)
            return {SIGLIP_API_MODEL: {key: value for key, value in entry.items() if value is not None}}

        def info(listing):
            client = NativeDaemonClient("http://127.0.0.1:9")
            with mock.patch.object(NativeDaemonClient, "list_models", return_value=listing):
                return client.siglip_info(expected_seq_len=1024)

        here, there = info(models("w8a8")), info(models("fp32"))
        self.assertEqual((here.dtype_name, here.bound_database_model_id), ("native-w8a8", f"{tower}:native-w8a8@1024"))
        with tempfile.TemporaryDirectory() as tmp:
            with EmbeddingDB(os.path.join(tmp, "db.sqlite")) as db:
                db.ensure_model(here.bound_database_model_id, encoder_dtype=here.dtype_name)
                db.upsert([(rec("a.jpg"), np.zeros(4, dtype=np.float32))])
                db.ensure_model(here.bound_database_model_id, encoder_dtype=here.dtype_name)
                with self.assertRaises(ModelMismatchError):
                    db.ensure_model(there.bound_database_model_id, encoder_dtype=there.dtype_name)
                # A database of the time when a W8A8 binding named the ISA tier is another binding.
                with self.assertRaises(ModelMismatchError):
                    db.ensure_model(f"{tower}:native-w8a8+avx2@1024", encoder_dtype="native-w8a8+avx2")
                self.assertEqual(len(db), 1)

        # A daemon that does not state its binding gets none made up for it.
        for missing in ("dtype_name", "bound_database_model_id"):
            with self.assertRaises(NativeDaemonError):
                info(models("w8a8", **{missing: None}))

    def test_load_native_module_warns_only_on_broken_import(self):
        import builtins
        import logging
        from unittest import mock

        import picurate.common.images as images_mod

        real_import = builtins.__import__
        saved_warned = images_mod._native_import_warned

        def make_importer(exc: Exception):
            def fake_import(name, *args, **kwargs):
                if name == "picurate_native":
                    raise exc
                return real_import(name, *args, **kwargs)

            return fake_import

        try:
            # Missing installation stays quiet.
            images_mod._native_import_warned = False
            with (
                mock.patch.object(
                    builtins,
                    "__import__",
                    side_effect=make_importer(ModuleNotFoundError("No module named 'picurate_native'", name="picurate_native")),
                ),
                self.assertNoLogs(images_mod.logger, level=logging.WARNING),
            ):
                self.assertIsNone(images_mod.load_native_module())

            # A broken shared library (non-missing ImportError) warns once and falls back.
            images_mod._native_import_warned = False
            with (
                mock.patch.object(
                    builtins, "__import__", side_effect=make_importer(ImportError("undefined symbol: PyType_Freeze"))
                ),
                self.assertLogs(images_mod.logger, level=logging.WARNING) as cm,
            ):
                self.assertIsNone(images_mod.load_native_module())
                self.assertIsNone(images_mod.load_native_module())
            self.assertEqual(len(cm.output), 1)
            self.assertIn("PyType_Freeze", cm.output[0])
        finally:
            images_mod._native_import_warned = saved_warned


if __name__ == "__main__":
    unittest.main()
