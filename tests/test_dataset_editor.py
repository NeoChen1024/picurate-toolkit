"""Dataset projects and the editor's rendering: item identity, import, caption ownership, decisions and their
history, relinking, export transactions and rendering. These guard the user's captions and exported datasets; nothing here needs Qt.
"""

import shutil
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from picurate.dataset_editor.render import export_one, export_project, load_image, render, save_repair
from picurate.project.project import STANDALONE_SOURCE, Project, item_id, validate_source


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.root = self.base / "input"
        self.root.mkdir()
        self.im = Image.new("RGB", (120, 100), (80, 100, 120))
        self.im.paste((255, 0, 0), (20, 20, 40, 40))
        self.path = self.root / "image.png"
        self.im.save(self.path)
        self.project = Project(self.base / "project", create=True)
        self.project.import_images([self.root])
        self.item_id = next(iter(self.project.items))
        self.state = self.project.state(self.item_id)

    def tearDown(self):
        self.project.close()
        self.temp.cleanup()

    def test_export_pixels(self):
        self.state.update(crop=[10, 10, 70, 60], fills=[{"rect": [20, 20, 20, 20], "ring_px": 3}], caption="a caption")
        for fmt in ("PNG", "WEBP"):
            export_one(self.path, self.base / fmt, self.state, fmt, "image")
            image = load_image(self.base / fmt / ("image." + fmt.lower()))
            self.assertEqual(image.tobytes(), render(self.im, self.state).tobytes())
            self.assertEqual(image.getpixel((15, 15)), (80, 100, 120))
            self.assertEqual((self.base / fmt / "image.txt").read_text(), "a caption")

    def test_no_sampling_pixels(self):
        self.state["fills"] = [{"rect": [0, 0, 120, 100], "ring_px": 4}]
        with self.assertRaises(ValueError):
            render(self.im, self.state)

    def test_item_id_derivation(self):
        """Every database is keyed by this; a change would silently orphan their rows."""
        self.assertEqual(
            item_id(STANDALONE_SOURCE, "a/b.png").hex(), "7df4921e2c1d3afbf9a3bb76701be3bbfe7afe7e081d5390b163f2b87f7492dc"
        )
        self.assertEqual(
            item_id(bytes(range(32)), "dir/\udcff.png").hex(), "2dcc9f6f5c8b4f60ad87279e7f26fe0d6d1aa5e23b423eddc9a2fa7196ef3247"
        )

    def test_decisions_and_history(self):
        db = self.project.db
        op = self.project.begin_op("edit")
        self.assertEqual(self.project.save(self.state, op), [])  # nothing differs from the defaults
        self.state["caption"] = "first"
        self.state["review_status"] = "approved"
        self.assertEqual(self.project.save(self.state, op), ["caption", "review_status"])
        self.state["caption"] = "second"
        self.project.save(self.state, op)
        self.assertEqual(db.execute("SELECT value FROM history WHERE field = 'caption'").fetchall(), [('"second"',)])
        later = self.project.begin_op("edit")
        self.state["caption"] = ""  # back to the derived (imported) caption: the row goes, the history keeps the step
        self.project.save(self.state, later)
        self.assertIsNone(db.execute("SELECT 1 FROM state WHERE field = 'caption'").fetchone())
        self.assertEqual(
            db.execute("SELECT op, value FROM history WHERE field = 'caption' ORDER BY seq").fetchall(),
            [(op, '"second"'), (later, None)],
        )
        reopened = Project(self.project.directory)
        self.assertEqual(reopened.state(self.item_id)["review_status"], "approved")
        self.assertEqual(reopened.state(self.item_id)["caption"], "")

    def test_one_editor_at_a_time(self):
        self.project.lock()
        other = Project(self.project.directory)
        with self.assertRaises(ValueError):
            other.lock()
        self.project.close()
        other.lock()

    def test_source_change(self):
        """A changed file only warns; edits made on an image of another size are refused."""
        self.assertIsNone(validate_source(self.path, self.state))
        self.state.update(crop=[0, 0, 50, 50], image_size=[120, 100])
        Image.new("RGB", (100, 100)).save(self.path)
        self.assertIn("changed", validate_source(self.path, self.state))
        with self.assertRaises(ValueError):
            render(load_image(self.path), self.state)

    def test_import_snapshot_dedup_and_collision(self):
        other = self.base / "other"
        other.mkdir()
        self.im.save(other / "image.png")
        (other / "image.txt").write_text("original caption", encoding="utf-8")
        imported, skipped = self.project.import_images([other])
        self.assertEqual((imported, skipped), (1, 0))
        second = list(self.project.items)[1]
        self.assertNotEqual(self.project.items[second]["output_stem"], self.project.items[self.item_id]["output_stem"])
        state = self.project.state(second)
        self.assertEqual(state["caption"], "original caption")
        state["caption"] = "edited caption"
        self.project.save(state, self.project.begin_op("edit"))
        (other / "image.txt").write_text("externally changed", encoding="utf-8")
        self.assertEqual(self.project.import_images([other]), (0, 1))
        reopened = Project(self.project.directory)
        self.assertEqual(reopened.state(second)["caption"], "edited caption")
        self.assertEqual((other / "image.txt").read_text(), "externally changed")
        self.im.save(other / "new.png")
        self.assertEqual(len(Project(self.project.directory).items), 2)  # No implicit scan.
        self.assertEqual(self.project.import_images([other], captions=False), (1, 1))
        self.assertEqual(self.project.state(list(self.project.items)[2])["caption"], "")

    def test_relink_and_missing_source(self):
        source_id = self.project.items[self.item_id]["source_id"]
        moved = self.base / "moved"
        shutil.move(self.root, moved)
        self.assertEqual(Project(self.project.directory).state(self.item_id)["caption"], "")
        self.project.relink(source_id, moved)
        self.assertEqual(self.project.source_path(self.item_id), moved / "image.png")
        validate_source(self.project.source_path(self.item_id), self.state)
        bad = self.base / "bad"
        bad.mkdir()
        Image.new("RGB", (120, 100), "white").save(bad / "image.png")
        with self.assertRaises(ValueError):
            self.project.relink(source_id, bad)
        self.assertEqual(self.project.source_path(self.item_id), moved / "image.png")

    def test_export_transaction(self):
        self.state["caption"] = "saved caption"
        snapshot = self.project.export_snapshot([self.state], "PNG")
        self.state["caption"] = "later edit"
        directory = self.project.directory
        output = directory / "output"
        self.assertEqual(export_project(directory, snapshot), (1, False))
        self.assertEqual((output / "image.txt").read_text(), "saved caption")
        (output / "notes.md").write_text("keep me")
        webp = self.project.export_snapshot([self.state], "WEBP")
        self.assertEqual(export_project(directory, webp, cancelled=lambda: True), (0, True))
        self.assertTrue((output / "image.png").exists())
        self.path.write_bytes(b"changed")
        with self.assertRaises(OSError):  # unreadable now
            export_project(directory, webp)
        self.assertTrue((output / "image.png").exists())
        self.im.save(self.path)
        export_project(directory, webp)
        self.assertFalse((output / "image.png").exists())
        self.assertTrue((output / "image.webp").exists())
        self.assertEqual((output / "notes.md").read_text(), "keep me")
        self.assertEqual((output / "image.txt").read_text(), "later edit")
        self.assertFalse(list(directory.glob(".export-*")))

    def test_export_unmanaged_collision(self):
        output = self.project.directory / "output"
        (output / "image.txt").write_text("unmanaged")
        snapshot = self.project.export_snapshot([self.state], "PNG")
        with self.assertRaises(ValueError):
            export_project(self.project.directory, snapshot)
        self.assertEqual((output / "image.txt").read_text(), "unmanaged")

    def test_output_swap_recovery(self):
        directory = self.project.directory
        (directory / "output" / "previous.txt").write_text("previous")
        (directory / "output").rename(directory / ".output-previous")
        Project(directory)
        self.assertEqual((directory / "output" / "previous.txt").read_text(), "previous")

    def test_repair_persistence_export_and_staleness(self):
        mask = Image.new("L", (20, 20), 0)
        ImageDraw.Draw(mask).rectangle((4, 4, 15, 15), fill=255)
        patch = Image.new("RGB", (20, 20), (10, 20, 30))
        op = save_repair(self.project.directory, self.item_id, self.im, [20, 20, 20, 20], mask, patch, {"test": True})
        self.state["fills"] = [op]
        self.project.save(self.state, self.project.begin_op("edit"))
        reopened = Project(self.project.directory)
        result = render(self.im, reopened.state(self.item_id), project_dir=self.project.directory)
        self.assertEqual(result.getpixel((25, 25)), (10, 20, 30))
        self.assertEqual(result.getpixel((20, 20)), self.im.getpixel((20, 20)))
        self.state["crop"] = [10, 10, 60, 60]
        snapshot = self.project.export_snapshot([self.state], "PNG")
        export_project(self.project.directory, snapshot)
        self.assertEqual(load_image(self.project.directory / "output/image.png").size, (60, 60))
        self.state["fills"].insert(0, {"rect": [10, 10, 40, 40], "ring_px": 4})
        with self.assertRaisesRegex(ValueError, "Stale"):
            render(self.im, self.state, project_dir=self.project.directory)
        self.state["fills"] = [op]
        (self.project.directory / op["mask"]).write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            render(self.im, self.state, project_dir=self.project.directory)

        # Legacy repair without decode_policy whose input_hash mismatches reports decode policy & image path (`PG-03`)
        legacy_op = dict(op)
        legacy_op.pop("decode_policy", None)
        legacy_op["input_hash"] = "0" * 64
        self.state["fills"] = [legacy_op]
        with self.assertRaisesRegex(ValueError, r"image\.png.*decode policy"):
            render(self.im, self.state, project_dir=self.project.directory)

    def test_trash_protects_shared_caption_missing_keeper_and_symlinks(self):
        from picurate.common.images import ImageRecord
        from picurate.dedupe.keeping import builtin_policies
        from picurate.dedupe.pixel_check import PixelVerdict
        from picurate.dedupe.review import ReviewDB

        # Intra-batch symlink targeting an existing/sibling image is skipped on import
        (self.root / "image.txt").write_text("shared stem caption", encoding="utf-8")
        self.im.save(self.root / "image.jpg", format="JPEG", quality=90)
        (self.root / "a_alias.png").symlink_to("image.png")

        proj2 = Project(self.base / "project2", create=True)
        try:
            imported, skipped = proj2.import_images([self.root])
            self.assertEqual((imported, skipped), (2, 1))
            sid = next(iter(proj2.sources))
            id_png = item_id(sid, "image.png")
            id_jpg = item_id(sid, "image.jpg")

            with ReviewDB(str(proj2.directory / "review.sqlite")) as rev:
                r_png = ImageRecord("image.png", 1.0, 200, 120, 100, "PNG", sid, id_png)
                r_jpg = ImageRecord("image.jpg", 2.0, 300, 120, 100, "JPEG", sid, id_jpg)
                rev.upsert_groups(
                    [([r_png, r_jpg], [(id_png, id_jpg, 0.05)])],
                    builtin_policies()["highest-quality"],
                    0.1,
                    {(id_png, id_jpg): PixelVerdict.measured(1.0, 0.2)},
                )

            # If kept image.png is missing on disk, loser image.jpg must not be trashed
            moved_away = self.base / "temp_image.png"
            (self.root / "image.png").rename(moved_away)
            self.assertEqual(proj2.trash_candidates("all"), [])
            moved_away.rename(self.root / "image.png")

            # Trashing image.jpg leaves shared image.txt in place for active image.png
            op = proj2.trash_excluded("all")
            self.assertGreater(op, 0)
            self.assertFalse((self.root / "image.jpg").exists())
            self.assertTrue(proj2.trash_path(id_jpg).is_file())
            self.assertTrue((self.root / "image.txt").is_file())
        finally:
            proj2.close()

    def test_trash_survives_relink_rollback_replacement_and_clean_output_export(self):
        op_excl, _ = self.project.set_exclusions([self.item_id], "exclude", reason="dup")
        self.assertIsNotNone(op_excl)
        trash_op = self.project.trash_excluded("human")
        self.assertGreater(trash_op, 0)
        self.assertTrue(self.project.trash_path(self.item_id).is_file())

        # Relink to a folder with a different basename: trash subdir follows, gc does not purge it, rollback works
        sid = self.project.items[self.item_id]["source_id"]
        renamed_root = self.base / "input_renamed"
        shutil.move(self.root, renamed_root)
        self.project.relink(sid, renamed_root)
        self.assertTrue(self.project.trash_path(self.item_id).is_file())
        self.assertEqual(self.project.trash_gone(), [])
        _, skipped, restored, moved = self.project.rollback(trash_op)
        self.assertEqual((skipped, restored, moved), ([], 1, 1))
        self.assertTrue((renamed_root / "image.png").is_file())

        # Trash again, delete trash copy by hand, and place a different file at original_path: reconcile leaves it untouched
        trash_op2 = self.project.trash_excluded("human")
        self.assertGreater(trash_op2, 0)
        self.project.trash_path(self.item_id).unlink()
        Image.new("RGB", (64, 64), (1, 2, 3)).save(renamed_root / "image.png")
        replacement_bytes = (renamed_root / "image.png").read_bytes()
        self.assertEqual(self.project.reconcile_trash(), 0)
        self.assertEqual((renamed_root / "image.png").read_bytes(), replacement_bytes)

        # Export succeeds even when project/output was removed beforehand
        self.project.set_exclusions([self.item_id], None)
        self.project.gc()
        self.project.sync()
        shutil.rmtree(self.project.directory / "output")
        states = [s for s in self.project.states() if not s["excluded"]]
        snap = self.project.export_snapshot(states, "PNG")
        self.assertEqual(export_project(self.project.directory, snap), (1, False))
        self.assertTrue((self.project.directory / "output" / "image.png").is_file())

    def test_multi_keep_tampered_keeper_hardlink_reconcile_and_unmounted_rollback(self):
        import json
        import os

        from click.testing import CliRunner

        from picurate.common.images import ImageRecord
        from picurate.dedupe.db_store import EmbeddingDB
        from picurate.dedupe.keeping import builtin_policies
        from picurate.dedupe.pixel_check import PixelVerdict
        from picurate.dedupe.review import ReviewDB
        from picurate.project.cli import main as project_cli

        # Prepare p1.png, p1.jpg, p2.png, plus a hardlink alias p1_link.png -> p1.png
        d = self.base / "multi"
        d.mkdir()
        Image.new("RGB", (80, 60), (200, 40, 40)).save(d / "p1.png")
        Image.new("RGB", (80, 60), (200, 40, 40)).save(d / "p1.jpg", format="JPEG", quality=92)
        Image.new("RGB", (80, 60), (40, 40, 200)).save(d / "p2.png")
        os.link(d / "p1.png", d / "p1_link.png")

        proj = Project(self.base / "proj_multi", create=True)
        try:
            # Hardlink sharing (st_dev, st_ino) is skipped on import (`PD-04`)
            imported, skipped = proj.import_images([d])
            self.assertEqual((imported, skipped), (3, 1))
            sid = next(iter(proj.sources))
            id_p1 = item_id(sid, "p1.png")
            id_p1j = item_id(sid, "p1.jpg")
            id_p2 = item_id(sid, "p2.png")

            # Store embeddings so keeper mtime verification runs (`PD-02`)
            with EmbeddingDB(str(proj.directory / "embeddings.sqlite")) as edb:
                edb.ensure_model("m", encoder_dtype="fp16")
                for name, iid in (("p1.png", id_p1), ("p1.jpg", id_p1j), ("p2.png", id_p2)):
                    st = os.stat(d / name)
                    edb.upsert([(ImageRecord(name, st.st_mtime, st.st_size, 80, 60, "PNG", sid, iid, bytes(32)), [1.0, 0.0])])

            with ReviewDB(str(proj.directory / "review.sqlite")) as rev:
                recs = [
                    ImageRecord(n, os.stat(d / n).st_mtime, os.stat(d / n).st_size, 80, 60, "PNG", sid, iid)
                    for n, iid in (("p1.png", id_p1), ("p1.jpg", id_p1j), ("p2.png", id_p2))
                ]
                rev.upsert_groups(
                    [(recs, [(id_p1, id_p1j, 0.05), (id_p1, id_p2, 0.3), (id_p1j, id_p2, 0.35)])],
                    builtin_policies()["highest-quality"],
                    0.1,
                    {
                        (id_p1, id_p1j): PixelVerdict.measured(0.3, 0.1),
                        (id_p1, id_p2): PixelVerdict.measured(50.0, 10.0),
                        (id_p1j, id_p2): PixelVerdict.measured(50.0, 10.0),
                    },
                )
                gid = rev.groups()[0].id
                rev.decide(gid, keeps={id_p1: True, id_p1j: False, id_p2: True}, status="decided")

            # Truncating/replacing p1.png on disk while p2.png stays intact must block trashing p1.jpg (`PD-01`, `PD-02`)
            orig_p1_bytes = (d / "p1.png").read_bytes()
            orig_p1_st = os.stat(d / "p1.png")
            (d / "p1.png").write_bytes(b"corrupt")
            self.assertEqual(proj.trash_candidates("all"), [])

            # Restore p1.png with original bytes & mtime: now p1.jpg is eligible
            (d / "p1.png").write_bytes(orig_p1_bytes)
            os.utime(d / "p1.png", ns=(orig_p1_st.st_atime_ns, orig_p1_st.st_mtime_ns))
            self.assertEqual([s["item_id"] for s in proj.trash_candidates("all")], [id_p1j])

            # If p1.jpg is hardlinked to active kept p1.png, trash_candidates must refuse to trash it (`PD-04`)
            orig_p1j_bytes = (d / "p1.jpg").read_bytes()
            (d / "p1.jpg").unlink()
            os.link(d / "p1.png", d / "p1.jpg")
            self.assertEqual(proj.trash_candidates("all"), [])
            (d / "p1.jpg").unlink()
            (d / "p1.jpg").write_bytes(orig_p1j_bytes)

            # Missing-then-modified file is counted in BOTH `back` and `changed` on sync (`PD-02`)
            saved_p2 = (d / "p2.png").read_bytes()
            (d / "p2.png").unlink()
            s1 = proj.sync()
            self.assertEqual(s1["missing"], 1)
            Image.new("RGB", (90, 70), (1, 2, 3)).save(d / "p2.png")
            s2 = proj.sync()
            self.assertEqual((s2["back"], s2["changed"]), (1, 1))
            (d / "p2.png").write_bytes(saved_p2)
            proj.sync()

            # Trash p1.jpg, delete from trash, and place a modified file at original path:
            # reconcile_trash clears `trashed` so trash_gone() is empty and gc() does NOT delete the item (`PD-11`)
            op_trash = proj.trash_excluded("dedupe")
            self.assertGreater(op_trash, 0)
            proj.trash_path(id_p1j).unlink()
            Image.new("RGB", (64, 64), (10, 20, 30)).save(d / "p1.jpg")
            self.assertEqual(proj.reconcile_trash(), 0)
            self.assertFalse(proj.state(id_p1j)["trashed"])
            self.assertEqual(proj.trash_gone(), [])
            gc_res = proj.gc()
            self.assertEqual(gc_res["removed"], [])
            self.assertIn(id_p1j, proj.items)

            # Device-mismatch / unmounted source check on rollback (`PD-09`)
            proj.set_exclusions([id_p2], "exclude", reason="test")
            op_t2 = proj.trash_excluded("human")
            self.assertGreater(op_t2, 0)
            cfg_path = proj.directory / "project.json"
            proj.close()
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg["sources"][sid.hex()]["root_dev"] = -999999
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            r = CliRunner().invoke(project_cli, ["rollback", str(proj.directory), str(op_t2)])
            self.assertEqual(r.exit_code, 0, r.output)
            self.assertIn("unavailable or unmounted", r.output)
        finally:
            proj.close()


if __name__ == "__main__":
    unittest.main()
