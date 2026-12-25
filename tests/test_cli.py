import dataclasses
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
from click.testing import CliRunner

from picurate.common.images import ImageRecord
from picurate.dedupe import cli as cli_mod
from picurate.dedupe.cli import cli
from picurate.dedupe.db_store import EmbeddingDB
from picurate.project.project import EMBEDDINGS, REVIEW, Project


class FakeEncoder:
    """Stands in for CLIPImageEncoder where a command only reads its identity."""

    model_id = "m"
    encoder_dtype = "fp16"

    def __init__(self, **kwargs):
        pass

    def close(self):
        pass


def embed(project, records, model_id="m", encoder_dtype="fp16"):
    """Write ``records`` into the project's real embedding database, as an update that encoded them would."""
    with EmbeddingDB(str(project.directory / EMBEDDINGS)) as db:
        db.ensure_model(model_id, encoder_dtype=encoder_dtype, reset_on_mismatch=True)
        db.upsert([(dataclasses.replace(r, blake3=bytes(32)), np.zeros(2, dtype=np.float32)) for r in records])


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        img = os.path.join(self.tmp.name, "img")
        os.makedirs(img)
        for name in ("a.png", "b.png", "c.png"):
            open(os.path.join(img, name), "wb").close()
        self.project = Project(os.path.join(self.tmp.name, "project"), create=True)
        self.project.import_images([img])
        self.ids = {row["path"]: item for item, row in self.project.items.items()}

    def tearDown(self):
        self.project.close()
        self.tmp.cleanup()

    def test_update_keeps_rows_of_every_project_item(self):
        """Excluded and missing images are not encoded, but their rows stay; only removed items lose theirs."""
        state = self.project.state(self.ids["b.png"])
        state["exclusion"] = {"decision": "exclude", "reason": "test"}
        self.project.save(state, self.project.begin_op("edit"))
        self.project.db.execute("UPDATE items SET missing = 1 WHERE id = ?", (self.ids["c.png"],))
        with mock.patch.object(cli_mod, "CLIPImageEncoder"), mock.patch.object(cli_mod, "update_database") as upd:
            with mock.patch.object(cli_mod, "load_database", return_value=([], np.empty((0, 0), np.float16))):
                result = CliRunner().invoke(cli, ["update-db", str(self.project.directory), "-c", "cpu"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual([item.path for item in upd.call_args.args[2]], ["a.png"])
        self.assertEqual(set(upd.call_args.kwargs["keep_rows"]), set(self.ids.values()))

    def test_project_commands_that_write_refuse_a_project_another_writer_holds(self):
        from picurate.project.cli import main as project_cli

        directory = str(self.project.directory)
        more = os.path.join(self.tmp.name, "more")
        os.makedirs(more)
        open(os.path.join(more, "d.png"), "wb").close()
        self.project.lock()
        for args in (
            ["import", directory, more],
            ["sync", directory],
            ["rollback", directory, "1"],
            ["gc", directory, "--trash-excluded"],
        ):
            with self.subTest(command=args[0]):
                result = CliRunner().invoke(project_cli, args)
                self.assertNotEqual(result.exit_code, 0, result.output)
        self.assertEqual(self.project.db.execute("SELECT COUNT(*) FROM items").fetchone()[0], 3)

        # project.json is rewritten as a whole: a second writer would drop what the first one wrote
        from picurate.cli import cli as picurate_cli

        settings = self.project.directory / "project.json"
        before = settings.read_bytes()
        for args in (
            ["config", "set", "batch_size", "8", "--project", directory],
            ["config", "unset", "batch_size", "--project", directory],
        ):
            with self.subTest(command=" ".join(args[:2])):
                result = CliRunner().invoke(picurate_cli, args)
                self.assertNotEqual(result.exit_code, 0, result.output)
                self.assertEqual(settings.read_bytes(), before)
        self.project.unlock("project")
        result = CliRunner().invoke(picurate_cli, ["config", "set", "batch_size", "8", "--project", directory])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertNotEqual(settings.read_bytes(), before)

    def test_project_import_and_sync_report_caption_problems_without_a_traceback(self):
        from picurate.project.cli import main as project_cli

        directory = str(self.project.directory)
        more = os.path.join(self.tmp.name, "more")
        os.makedirs(os.path.join(more, "d.txt"))  # a directory with the name of the caption file of d.png
        open(os.path.join(more, "d.png"), "wb").close()
        result = CliRunner().invoke(project_cli, ["import", directory, more])
        self.assertEqual(result.exit_code, 0, result.output)
        reopened = Project(directory)
        self.addCleanup(reopened.close)
        row = next(row for row in reopened.items.values() if row["path"] == "d.png")
        self.assertEqual((row["caption"], row["caption_path"]), (None, None))

        # A new image whose caption file cannot be imported stops the sync with a message
        open(os.path.join(more, "e.png"), "wb").close()
        with open(os.path.join(more, "e.txt"), "wb") as f:
            f.write(b"\xff\xfe\xfa")
        result = CliRunner().invoke(project_cli, ["sync", directory])
        self.assertIsInstance(result.exception, SystemExit, result.output)
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn("Caption is not UTF-8", result.output)


class PixelCheckCliTests(unittest.TestCase):
    """Real files: a.png, its JPEG re-encode b.jpg (same picture), and c.png with a signature (an edit)."""

    def setUp(self):
        import PIL.Image
        import PIL.ImageDraw

        from tests.test_pixel_check import picture

        self.tmp = tempfile.TemporaryDirectory()
        self.img = os.path.join(self.tmp.name, "img")
        os.makedirs(self.img)
        base = picture()
        base.save(os.path.join(self.img, "a.png"))
        base.save(os.path.join(self.img, "b.jpg"), quality=80)
        edited = base.copy()
        PIL.ImageDraw.Draw(edited).text((500, 440), "@artist", fill=(255, 255, 255), font_size=14)
        edited.save(os.path.join(self.img, "c.png"))
        self.emb = np.array([[0.0], [0.03], [0.06]], dtype=np.float32)
        self.trash = os.path.join(self.tmp.name, "trash")
        self.projects = []

    def tearDown(self):
        for project in self.projects:
            project.close()
        self.tmp.cleanup()

    def project(self, directory, sizes):
        """A project over ``directory`` and embedding records of its images."""
        project = Project(os.path.join(self.tmp.name, "project"), create=True)
        self.projects.append(project)
        project.import_images([directory])
        records = []
        for item, row in project.items.items():
            st = os.stat(project.source_path(item))
            records.append(ImageRecord(row["path"], st.st_mtime, sizes[row["path"]], 640, 480, "PNG", row["source_id"], item))
        return project, sorted(records, key=lambda r: r.path)

    def run_cli(self, *args, records, emb=None):
        with (
            mock.patch.object(cli_mod, "load_database", return_value=(records, self.emb if emb is None else emb)),
            mock.patch.object(cli_mod, "EmbeddingDB") as store,
        ):
            store.return_value.__enter__.return_value.model_id = "m"
            return CliRunner().invoke(cli, [*args, "--skip-update", "-c", "cpu", "-j", "1"])

    def test_review_mode_stores_pixel_results_and_reuses_them(self):
        from picurate.dedupe import review as rv

        project, records = self.project(self.img, {"a.png": 3, "b.jpg": 1, "c.png": 2})
        res = self.run_cli("run", str(project.directory), "--review-threshold", "0.5", records=records)
        self.assertEqual(res.exit_code, 0, res.output)
        a, b = records[0].id, records[1].id
        with rv.ReviewDB(str(project.directory / REVIEW)) as review:
            g = review.groups()[0]
            self.assertEqual((g.status, g.pixel), ("pending", "different"))  # the edit keeps the group in review
            self.assertEqual(review.edge_pixels(g.id)[(a, b)].status, "same")
            self.assertEqual(review.get_meta("pixel_check"), "on")
        self.assertEqual(sorted(os.listdir(self.img)), ["a.png", "b.jpg", "c.png"])  # nothing moved
        with mock.patch.object(cli_mod, "check_pairs", side_effect=AssertionError("nothing should be re-read")):
            res = self.run_cli("run", str(project.directory), "--review-threshold", "0.5", records=records)
        self.assertEqual(res.exit_code, 0, res.output)
        res = CliRunner().invoke(cli, ["status", str(project.directory)])
        self.assertIn("with pixel differences", res.output)

    def test_dedupe_import_ignores_an_edited_copy(self):
        base = os.path.join(self.tmp.name, "base")
        os.makedirs(base)
        os.rename(os.path.join(self.img, "a.png"), os.path.join(base, "a.png"))
        project, base_records = self.project(base, {"a.png": 3})
        imports = [ImageRecord(p, 0.0, 1, 640, 480, "PNG") for p in ("b.jpg", "c.png")]
        with (
            mock.patch.object(cli_mod, "CLIPImageEncoder"),
            mock.patch.object(cli_mod, "update_database"),
            mock.patch.object(
                cli_mod,
                "load_database",
                side_effect=[
                    (base_records, np.array([[0.0]], dtype=np.float32)),
                    (imports, np.array([[0.03], [0.06]], dtype=np.float32)),
                ],
            ),
        ):
            res = CliRunner().invoke(
                cli,
                [
                    "import",
                    "-i",
                    self.img,
                    str(project.directory),
                    "--trash-dir",
                    self.trash,
                    "--skip-update",
                    "-c",
                    "cpu",
                    "-j",
                    "1",
                ],
            )
        self.assertEqual(res.exit_code, 0, res.output)
        self.assertEqual(sorted(os.listdir(self.trash)), ["b.jpg"])
        self.assertEqual(sorted(os.listdir(base)), ["a.png"])

    def test_default_policy_is_highest_quality_and_import_guards_overlapping_paths(self):
        from picurate.dedupe import review as rv

        project = Project(os.path.join(self.tmp.name, "hq_project"), create=True)
        self.projects.append(project)
        project.import_images([self.img])
        by_name = {row["path"]: (item, row["source_id"]) for item, row in project.items.items()}
        # b.jpg has larger byte size (500) than a.png (200), but lower resolution (320x240 vs 640x480)
        recs = [
            ImageRecord("a.png", 1.0, 200, 640, 480, "PNG", by_name["a.png"][1], by_name["a.png"][0]),
            ImageRecord("b.jpg", 2.0, 500, 320, 240, "JPEG", by_name["b.jpg"][1], by_name["b.jpg"][0]),
        ]
        res = self.run_cli(
            "run",
            str(project.directory),
            "--no-pixel-check",
            records=recs,
            emb=np.array([[0.0], [0.02]], dtype=np.float32),
        )
        self.assertEqual(res.exit_code, 0, res.output)
        with rv.ReviewDB(str(project.directory / REVIEW)) as review:
            self.assertEqual(review.get_meta("policy"), "highest-quality")
            gid = review.groups()[0].id
            self.assertEqual({m.path: m.keep for m in review.members(gid)}, {"a.png": True, "b.jpg": False})

        # `dedupe import` refuses --import-image-dir overlapping a project source folder
        bad = CliRunner().invoke(cli, ["import", "-i", self.img, str(project.directory), "--skip-update"])
        self.assertNotEqual(bad.exit_code, 0)
        self.assertIn("overlaps project source", bad.output)

        # and a directory below a recursively imported source folder, whose files are project images
        tree = os.path.join(self.tmp.name, "tree")
        os.makedirs(os.path.join(tree, "sub"))
        shutil.copy2(os.path.join(self.img, "a.png"), os.path.join(tree, "sub", "a.png"))
        recursive = Project(os.path.join(self.tmp.name, "recursive_project"), create=True)
        self.projects.append(recursive)
        recursive.import_images([tree], recursive=True)
        bad = CliRunner().invoke(
            cli, ["import", "-i", os.path.join(tree, "sub"), str(recursive.directory), "--trash-dir", self.trash, "--skip-update"]
        )
        self.assertNotEqual(bad.exit_code, 0)
        self.assertIn("overlaps project source", bad.output)
        self.assertTrue(os.path.exists(os.path.join(tree, "sub", "a.png")))

    def test_dedupe_import_source_modes_and_samefile_guard_and_trashed_group_stability(self):
        from picurate.dedupe import review as rv

        # 1) Non-recursive project source `dl` allows importing from child `dl/incoming`, while a hardlink in
        # `dl/incoming` to a project file in `dl` is a project image under a second name: it matches itself and the
        # project's other copy `a_copy.png`, and must not be moved for either match.
        dl = os.path.join(self.tmp.name, "dl")
        incoming = os.path.join(dl, "incoming")
        os.makedirs(incoming)
        shutil.copy2(os.path.join(self.img, "a.png"), os.path.join(dl, "a.png"))
        shutil.copy2(os.path.join(self.img, "a.png"), os.path.join(dl, "a_copy.png"))
        os.link(os.path.join(dl, "a.png"), os.path.join(incoming, "a_hardlink.png"))
        shutil.copy2(os.path.join(self.img, "b.jpg"), os.path.join(incoming, "b.jpg"))

        proj = Project(os.path.join(self.tmp.name, "nonrec_proj"), create=True)
        self.projects.append(proj)
        proj.import_images([dl], recursive=False)
        base_recs = sorted(
            (ImageRecord(row["path"], 1.0, 100, 640, 480, "PNG", row["source_id"], item) for item, row in proj.items.items()),
            key=lambda r: r.path,
        )
        self.assertEqual([r.path for r in base_recs], ["a.png", "a_copy.png"])
        imp_recs = [
            ImageRecord("a_hardlink.png", 1.0, 100, 640, 480, "PNG"),
            ImageRecord("b.jpg", 1.0, 100, 640, 480, "JPEG"),
        ]
        with (
            mock.patch.object(cli_mod, "CLIPImageEncoder"),
            mock.patch.object(cli_mod, "update_database"),
            mock.patch.object(
                cli_mod,
                "load_database",
                side_effect=[
                    (base_recs, np.array([[0.0], [0.0]], dtype=np.float32)),
                    (imp_recs, np.array([[0.0], [0.02]], dtype=np.float32)),
                ],
            ),
        ):
            res = CliRunner().invoke(
                cli,
                [
                    "import",
                    "-i",
                    incoming,
                    str(proj.directory),
                    "--trash-dir",
                    self.trash,
                    "--skip-update",
                    "-c",
                    "cpu",
                    "-j",
                    "1",
                ],
            )
        self.assertEqual(res.exit_code, 0, res.output)
        # Only b.jpg moves to trash; a_hardlink.png shares its inode with dl/a.png
        self.assertEqual(sorted(os.listdir(self.trash)), ["b.jpg"])
        self.assertTrue(os.path.exists(os.path.join(incoming, "a_hardlink.png")))
        self.assertEqual(sorted(os.listdir(dl)), ["a.png", "a_copy.png", "incoming"])

        # 2) Trashed loser stays in matching from trash/ so a 3-member group never goes stale
        three_dir = os.path.join(self.tmp.name, "three")
        os.makedirs(three_dir)
        shutil.copy2(os.path.join(self.img, "a.png"), os.path.join(three_dir, "a.png"))
        shutil.copy2(os.path.join(self.img, "b.jpg"), os.path.join(three_dir, "b.jpg"))
        shutil.copy2(os.path.join(self.img, "b.jpg"), os.path.join(three_dir, "c.jpg"))
        proj3 = Project(os.path.join(self.tmp.name, "proj3"), create=True)
        self.projects.append(proj3)
        proj3.import_images([three_dir])
        recs3 = []
        for iid, row in proj3.items.items():
            st = os.stat(proj3.source_path(iid))
            recs3.append(ImageRecord(row["path"], st.st_mtime, st.st_size, 640, 480, "PNG", row["source_id"], iid))
        recs3.sort(key=lambda r: r.path)
        embed(proj3, recs3)
        emb3 = np.array([[0.0], [0.02], [0.03]], dtype=np.float32)

        res1 = self.run_cli("run", str(proj3.directory), "--review-threshold", "0.5", records=recs3, emb=emb3)
        self.assertEqual(res1.exit_code, 0, res1.output)
        with rv.ReviewDB(str(proj3.directory / REVIEW)) as review:
            self.assertEqual(review.counts()["decided"], 1)
            gid = review.groups()[0].id
        # Trash decided losers (b.jpg, c.jpg) into project/trash/
        op = proj3.trash_excluded("dedupe")
        self.assertGreater(op, 0)
        # Re-run dedupe: trashed members participate from trash/, keeping the exact 3-member group with 0 stale!
        res2 = self.run_cli("run", str(proj3.directory), "--review-threshold", "0.5", records=recs3, emb=emb3)
        self.assertEqual(res2.exit_code, 0, res2.output)
        with rv.ReviewDB(str(proj3.directory / REVIEW)) as review:
            self.assertEqual(review.counts()["stale"], 0)
            self.assertEqual(review.group(gid).status, "decided")
            self.assertEqual(review.group(gid).n, 3)
            keeps = {m.path: m.keep for m in review.members(gid)}
        self.assertEqual(keeps, {"a.png": True, "b.jpg": False, "c.jpg": False})
        # Another policy would keep the newer b.jpg, which is in the trash on the strength of a.png: the keeps stay.
        res3 = self.run_cli("run", str(proj3.directory), "--review-threshold", "0.5", "-k", "newest", records=recs3, emb=emb3)
        self.assertEqual(res3.exit_code, 0, res3.output)
        with rv.ReviewDB(str(proj3.directory / REVIEW)) as review:
            self.assertEqual({m.path: m.keep for m in review.members(gid)}, keeps)

    def test_trashed_loser_is_not_moved_again_after_its_kept_copy_was_replaced(self):
        from picurate.dedupe import review as rv

        pair = os.path.join(self.tmp.name, "pair")
        os.makedirs(pair)
        shutil.copy2(os.path.join(self.img, "a.png"), os.path.join(pair, "a.png"))
        shutil.copy2(os.path.join(self.img, "b.jpg"), os.path.join(pair, "b.jpg"))
        project = Project(os.path.join(self.tmp.name, "pair_project"), create=True)
        self.projects.append(project)
        project.import_images([pair])

        def records():
            out = []
            for item, row in project.items.items():
                st = os.stat(project.source_path(item))
                out.append(ImageRecord(row["path"], st.st_mtime, st.st_size, 640, 480, "PNG", row["source_id"], item))
            return sorted(out, key=lambda r: r.path)

        near = np.array([[0.0], [0.03]], dtype=np.float32)
        embed(project, records())
        res = self.run_cli("run", str(project.directory), "--review-threshold", "0.5", records=records(), emb=near)
        self.assertEqual(res.exit_code, 0, res.output)
        op = project.trash_excluded("dedupe")
        self.assertEqual(sorted(os.listdir(pair)), ["a.png"])  # b.jpg is in the trash; a.png is its kept copy

        # The kept file becomes another picture; sync and a new encoding record it as the current a.png.
        shutil.copyfile(os.path.join(self.img, "c.png"), os.path.join(pair, "a.png"))
        os.utime(os.path.join(pair, "a.png"), (2_000_000_000, 2_000_000_000))
        self.assertEqual(project.sync()["changed"], 1)
        embed(project, records())
        far = np.array([[9.0], [0.03]], dtype=np.float32)
        res = self.run_cli("run", str(project.directory), "--review-threshold", "0.5", records=records(), emb=far)
        self.assertEqual(res.exit_code, 0, res.output)
        with rv.ReviewDB(str(project.directory / REVIEW)) as review:
            self.assertEqual((review.counts()["decided"], review.counts()["stale"]), (0, 1))

        # Taking b.jpg back must not make it the duplicate of a picture it is not a copy of.
        project.rollback(op)
        self.assertEqual(sorted(os.listdir(pair)), ["a.png", "b.jpg"])
        self.assertEqual(project.trash_candidates("all"), [])
        self.assertEqual(project.trash_excluded("all"), 0)
        self.assertEqual(sorted(os.listdir(pair)), ["a.png", "b.jpg"])

    def import_cli(self, project, base_records, import_records, *extra, base_emb=((0.0,),), import_emb=((0.03,),)):
        with (
            mock.patch.object(cli_mod, "CLIPImageEncoder"),
            mock.patch.object(cli_mod, "update_database"),
            mock.patch.object(
                cli_mod,
                "load_database",
                side_effect=[
                    (base_records, np.array(base_emb, dtype=np.float32)),
                    (import_records, np.array(import_emb, dtype=np.float32)),
                ],
            ),
        ):
            return CliRunner().invoke(
                cli,
                ["import", "-i", self.img, str(project.directory), "--trash-dir", self.trash, "--skip-update", "-c", "cpu", *extra],
            )

    def test_dedupe_import_without_pixel_check_needs_the_project_file_as_encoded(self):
        base = os.path.join(self.tmp.name, "base")
        os.makedirs(base)
        os.rename(os.path.join(self.img, "a.png"), os.path.join(base, "a.png"))
        project, _ = self.project(base, {"a.png": 3})
        item, row = next(iter(project.items.items()))

        def record():
            st = os.stat(os.path.join(base, "a.png"))
            return ImageRecord("a.png", st.st_mtime, st.st_size, 640, 480, "PNG", row["source_id"], item)

        encoded = record()
        imports = [ImageRecord("b.jpg", 0.0, 1, 640, 480, "JPEG")]
        # The project's file changed after it was encoded: its embedding says nothing about the file that is there.
        os.utime(os.path.join(base, "a.png"), (1_000, 1_000))
        res = self.import_cli(project, [encoded], imports, "--no-pixel-check")
        self.assertEqual(res.exit_code, 0, res.output)
        self.assertFalse(os.path.exists(self.trash))
        # The project's file is gone (and no sync has marked it missing).
        saved = os.path.join(self.tmp.name, "saved.png")
        os.rename(os.path.join(base, "a.png"), saved)
        res = self.import_cli(project, [encoded], imports, "--no-pixel-check")
        self.assertEqual(res.exit_code, 0, res.output)
        self.assertFalse(os.path.exists(self.trash))
        self.assertTrue(os.path.exists(os.path.join(self.img, "b.jpg")))
        # The file as it was encoded: the incoming copy moves.
        os.rename(saved, os.path.join(base, "a.png"))
        res = self.import_cli(project, [record()], imports, "--no-pixel-check")
        self.assertEqual(res.exit_code, 0, res.output)
        self.assertEqual(sorted(os.listdir(self.trash)), ["b.jpg"])

    def test_dedupe_import_binding_checks_and_update_calls(self):
        base = os.path.join(self.tmp.name, "base")
        os.makedirs(base)
        os.rename(os.path.join(self.img, "a.png"), os.path.join(base, "a.png"))
        project, base_records = self.project(base, {"a.png": 3})
        import_db = os.path.join(self.tmp.name, "import.sqlite")
        args = ["import", "-i", self.img, str(project.directory), "--import-db", import_db, "-c", "cpu"]

        # --skip-update still checks the project database against the encoder
        embed(project, base_records, model_id="other")
        with mock.patch.object(cli_mod, "CLIPImageEncoder", FakeEncoder), mock.patch.object(cli_mod, "update_database"):
            res = CliRunner().invoke(cli, [*args, "--skip-update"])
        self.assertNotEqual(res.exit_code, 0)
        self.assertIn("was encoded with model 'other'", res.output)

        # the import database must have the model, precision and decode policy of the project database
        embed(project, base_records)
        with EmbeddingDB(import_db) as db:
            db.ensure_model("m", encoder_dtype="fp32")
            db.upsert([(ImageRecord("b.jpg", 0.0, 1, 640, 480, "JPEG", blake3=bytes(32)), np.zeros(2, dtype=np.float32))])
        with mock.patch.object(cli_mod, "CLIPImageEncoder", FakeEncoder), mock.patch.object(cli_mod, "update_database"):
            res = CliRunner().invoke(cli, [*args, "--skip-update"])
        self.assertNotEqual(res.exit_code, 0)
        self.assertIn("does not match", res.output)

        # --force-update reaches the import database, and a trash directory inside the import directory is not
        # encoded as incoming images
        inner_trash = os.path.join(self.img, "trash")
        os.makedirs(inner_trash)
        shutil.copy2(os.path.join(self.img, "b.jpg"), os.path.join(inner_trash, "moved-before.jpg"))
        with mock.patch.object(cli_mod, "CLIPImageEncoder", FakeEncoder), mock.patch.object(cli_mod, "update_database") as upd:
            CliRunner().invoke(cli, [*args, "--force-update", "--trash-dir", inner_trash])
        project_call, import_call = upd.call_args_list
        self.assertEqual(project_call.args[3], str(project.directory / EMBEDDINGS))
        self.assertEqual(import_call.args[3], import_db)
        self.assertTrue(import_call.kwargs["force_update"])
        self.assertEqual(sorted(item.path for item in import_call.args[2]), ["b.jpg", "c.png"])

    def test_update_encodes_trashed_images_from_the_trash(self):
        from picurate.dedupe.workflows import update_project_embeddings

        project, records = self.project(self.img, {"a.png": 3, "b.jpg": 1, "c.png": 2})
        by_path = {row["path"]: item for item, row in project.items.items()}
        project.set_exclusions([by_path["c.png"]], "exclude", reason="test")
        project.trash_excluded("human")  # a person excluded c.png: it takes no part, in the trash or not
        embed(project, [r for r in records if r.path == "a.png"])
        project.db.execute("BEGIN")
        project._write(by_path["b.jpg"], "trashed", "true", project.begin_op("trash"))
        project.db.execute("COMMIT")
        project.reconcile_trash()  # b.jpg is in the trash now, and has no embedding yet
        calls = []
        update_project_embeddings(
            FakeEncoder(),
            project,
            force_update=False,
            batch_size=1,
            workers=1,
            update_db_fn=lambda encoder, roots, items, db, **kw: calls.append((roots, [i.path for i in items], kw)),
        )
        (_, active, _), (trash_roots, trashed, trashed_kw) = calls
        self.assertEqual(active, ["a.png"])
        self.assertEqual(trashed, ["b.jpg"])
        self.assertTrue(os.path.isfile(os.path.join(trash_roots[project.items[by_path["b.jpg"]]["source_id"]], "b.jpg")))
        self.assertFalse(trashed_kw["clean_orphans"])

    def test_native_config_logs_warning_when_pytorch_cli_flags_are_ignored(self):
        from picurate.tagger.cli import cli as tag_cli

        cfg_file = os.path.join(self.tmp.name, "config.toml")
        with open(cfg_file, "w", encoding="utf-8") as f:
            f.write('[backend]\nmode = "native_daemon"\nnative_endpoint = "unix:///tmp/nonexistent-picurate.sock"\n')
        img_dir = os.path.join(self.tmp.name, "one_img")
        os.makedirs(img_dir)
        shutil.copy2(os.path.join(self.img, "a.png"), os.path.join(img_dir, "a.png"))
        with mock.patch.dict(os.environ, {"PICURATE_CONFIG": cfg_file}):
            with self.assertLogs("picurate.tagger.cli", level="WARNING") as tag_logs:
                res = CliRunner().invoke(tag_cli, ["run", img_dir, "--device", "cuda", "--dtype", "bf16", "--compile"])
            self.assertNotEqual(res.exit_code, 0)
            self.assertTrue(
                any("--device" in msg and "--dtype" in msg and "--compile" in msg for msg in tag_logs.output),
                tag_logs.output,
            )


if __name__ == "__main__":
    unittest.main()
