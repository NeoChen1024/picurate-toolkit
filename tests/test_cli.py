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
from picurate.project.project import REVIEW, Project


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

    def test_dedupe_import_source_modes_and_samefile_guard_and_trashed_group_stability(self):
        from picurate.dedupe import review as rv

        # 1) Non-recursive project source `dl` allows importing from child `dl/incoming` (`PD-15`),
        # while a hardlink in `dl/incoming` to a project file in `dl` is never matched against itself (`PD-03`).
        dl = os.path.join(self.tmp.name, "dl")
        incoming = os.path.join(dl, "incoming")
        os.makedirs(incoming)
        shutil.copy2(os.path.join(self.img, "a.png"), os.path.join(dl, "a.png"))
        os.link(os.path.join(dl, "a.png"), os.path.join(incoming, "a_hardlink.png"))
        shutil.copy2(os.path.join(self.img, "b.jpg"), os.path.join(incoming, "b.jpg"))

        proj = Project(os.path.join(self.tmp.name, "nonrec_proj"), create=True)
        self.projects.append(proj)
        proj.import_images([dl], recursive=False)
        base_item = next(iter(proj.items))
        base_sid = proj.items[base_item]["source_id"]
        base_recs = [ImageRecord("a.png", 1.0, 100, 640, 480, "PNG", base_sid, base_item)]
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
                    (base_recs, np.array([[0.0]], dtype=np.float32)),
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
        # Only b.jpg moves to trash; a_hardlink.png shares inode with dl/a.png so samefile guard skips self-match
        self.assertEqual(sorted(os.listdir(self.trash)), ["b.jpg"])
        self.assertTrue(os.path.exists(os.path.join(incoming, "a_hardlink.png")))
        self.assertTrue(os.path.exists(os.path.join(dl, "a.png")))

        # 2) Trashed loser stays in matching from trash/ so a 3-member group never goes stale (`PD-10`)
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
