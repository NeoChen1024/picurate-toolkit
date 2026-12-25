import os
import tempfile
import unittest
from unittest import mock

import numpy as np
from click.testing import CliRunner

from picurate.common.images import ImageRecord, Item
from picurate.dedupe import cli as cli_mod
from picurate.dedupe import review as rv
from picurate.dedupe.cli import cli
from picurate.dedupe.keeping import builtin_policies
from picurate.dedupe.pixel_check import PixelVerdict
from picurate.project.project import REVIEW, Project


def rec(path, size=1, w=1, h=1, mtime=0.0):
    return ImageRecord(path, mtime, size, w, h, "PNG")


LARGEST = builtin_policies()["largest"]


def I(path):
    return Item.standalone(path).id


class ReviewDBTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = rv.ReviewDB(os.path.join(self.tmp.name, "x.review.sqlite"))
        self.recs = {p: rec(p, size=s) for p, s in [("a.png", 10), ("b.png", 20), ("c.png", 5), ("d.png", 1), ("e.png", 2)]}

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def groups(self, *specs):
        return [([self.recs[p] for p in members], [(I(a), I(b), d) for a, b, d in edges]) for members, edges in specs]

    def test_upsert_new_predecided_kept_stale(self):
        stats = self.db.upsert_groups(
            self.groups((["a.png", "b.png"], [("a.png", "b.png", 0.05)]), (["c.png", "d.png"], [("c.png", "d.png", 0.4)])),
            LARGEST,
            0.1,
        )
        self.assertEqual((stats.new, stats.predecided, stats.kept, stats.stale), (2, 1, 0, 0))
        g1, g2 = self.db.groups()
        self.assertEqual((g1.status, g1.n, g1.min_distance), ("decided", 2, 0.05))
        self.assertEqual(g2.status, "pending")
        keeps = {m.path: m.keep for m in self.db.members(g1.id)}
        self.assertEqual(keeps, {"a.png": False, "b.png": True})  # largest wins
        self.assertEqual(self.db.edges(g2.id), [(I("c.png"), I("d.png"), 0.4)])
        # the reviewer changes group 2, then a re-match keeps group 2 as is and replaces group 1 by a bigger one
        self.db.keep_only(g2.id, I("d.png"))
        stats = self.db.upsert_groups(
            self.groups(
                (["a.png", "b.png", "e.png"], [("a.png", "b.png", 0.05), ("b.png", "e.png", 0.3)]),
                (["c.png", "d.png"], [("c.png", "d.png", 0.41)]),
            ),
            LARGEST,
            0.1,
        )
        self.assertEqual((stats.new, stats.kept, stats.stale), (1, 1, 1))
        self.assertEqual(self.db.counts()["stale"], 1)
        g2b = self.db.group(g2.id)
        self.assertEqual((g2b.status, g2b.min_distance), ("decided", 0.41))
        self.assertEqual({m.path: m.keep for m in self.db.members(g2.id)}, {"c.png": False, "d.png": True})
        self.assertNotIn(g1.id, [g.id for g in self.db.groups()])
        self.assertEqual(self.db.groups_of(I("b.png")), [g1.id, [g.id for g in self.db.groups("pending")][0]])

    def test_decide_undo_and_status_checks(self):
        self.db.upsert_groups(self.groups((["a.png", "b.png"], [("a.png", "b.png", 0.4)])), LARGEST, 0.1)
        gid = self.db.groups()[0].id
        self.assertFalse(self.db.undo(gid))  # only the initial snapshot
        self.db.decide(gid, keeps={I("a.png"): True}, note="both are fine")
        self.db.decide(gid, status="skipped")
        self.assertEqual(self.db.group(gid).status, "skipped")
        self.assertTrue(self.db.undo(gid))
        g = self.db.group(gid)
        self.assertEqual((g.status, g.note), ("pending", "both are fine"))
        self.assertEqual({m.path: m.keep for m in self.db.members(gid)}, {"a.png": True, "b.png": True})
        self.assertTrue(self.db.undo(gid))
        self.assertEqual({m.path: m.keep for m in self.db.members(gid)}, {"a.png": False, "b.png": True})
        self.assertFalse(self.db.undo(gid))
        with self.assertRaises(ValueError):
            self.db.decide(gid, status="bogus")
        with self.assertRaises(KeyError):
            self.db.decide(gid, keeps={I("zzz"): True})

    def test_pixel_results_decide_the_starting_status(self):
        same, diff = PixelVerdict.measured(1.0, 0.5), PixelVerdict.measured(40.0, 0.5)
        pixel = {(I("a.png"), I("b.png")): same, (I("c.png"), I("d.png")): diff}
        # a, b are far apart by embedding but identical by pixels; c, d are close by embedding but edited
        stats = self.db.upsert_groups(
            self.groups((["a.png", "b.png"], [("a.png", "b.png", 0.6)]), (["c.png", "d.png"], [("c.png", "d.png", 0.05)])),
            LARGEST,
            0.1,
            pixel,
        )
        self.assertEqual((stats.new, stats.predecided, stats.pixel_same), (2, 1, 1))
        by_first = {self.db.members(g.id)[0].path: g for g in self.db.groups()}
        self.assertEqual((by_first["a.png"].status, by_first["a.png"].pixel), ("decided", "same"))
        self.assertEqual((by_first["c.png"].status, by_first["c.png"].pixel), ("pending", "different"))
        self.assertEqual(self.db.edge_pixels(by_first["c.png"].id), {(I("c.png"), I("d.png")): diff})
        self.assertEqual(self.db.groups(pixel="same"), [self.db.group(by_first["a.png"].id)])

    def test_untouched_groups_are_rederived_touched_ones_are_not(self):
        specs = ((["a.png", "b.png"], [("a.png", "b.png", 0.6)]), (["c.png", "d.png"], [("c.png", "d.png", 0.6)]))
        self.db.upsert_groups(self.groups(*specs), LARGEST, 0.1)  # no pixel check: both pending
        g_ab, g_cd = self.db.groups()
        self.db.decide(g_cd.id, note="looked at it")
        same = PixelVerdict.measured(1.0, 0.5)
        stats = self.db.upsert_groups(
            self.groups(*specs), LARGEST, 0.1, {(I("a.png"), I("b.png")): same, (I("c.png"), I("d.png")): same}
        )
        self.assertEqual((stats.redecided, stats.reopened), (1, 0))
        self.assertEqual(self.db.group(g_ab.id).status, "decided")
        self.assertEqual(self.db.group(g_cd.id).status, "pending")  # the reviewer's group is left alone
        self.assertFalse(self.db.undo(g_ab.id))  # the history restarted from the new starting point
        # and an untouched decided group whose pixels now differ goes back to review
        stats = self.db.upsert_groups(
            self.groups(*specs),
            LARGEST,
            0.1,
            {(I("a.png"), I("b.png")): PixelVerdict.measured(50.0, 0.5), (I("c.png"), I("d.png")): same},
        )
        self.assertEqual((stats.redecided, stats.reopened), (0, 1))
        self.assertEqual(self.db.group(g_ab.id).status, "pending")

    def test_losers_skip_groups_keeping_nothing(self):
        self.db.upsert_groups(
            self.groups((["a.png", "b.png"], [("a.png", "b.png", 0.05)]), (["c.png", "d.png"], [("c.png", "d.png", 0.05)])),
            LARGEST,
            0.1,
        )
        g1, g2 = self.db.groups()
        self.db.decide(g2.id, keeps={I("c.png"): False, I("d.png"): False})  # unticked after deciding: allowed, but flagged
        self.assertEqual(self.db.losers(), {I("a.png"): (g1.id, [I("b.png")])})
        self.assertEqual([(g.id, g.kept) for g in self.db.groups("decided", keeps_nothing=True)], [(g2.id, 0)])
        with self.assertRaises(ValueError):
            self.db.decide(g2.id, status="decided")  # deciding it again needs a keep or the discard mark

    def test_discard_excludes_every_member_and_undoes(self):
        self.db.upsert_groups(self.groups((["a.png", "b.png"], [("a.png", "b.png", 0.4)])), LARGEST, 0.1)
        gid = self.db.groups()[0].id
        with self.assertRaises(ValueError):
            self.db.decide(gid, keeps={I("b.png"): False}, status="decided")
        self.db.discard(gid)
        g = self.db.group(gid)
        self.assertEqual((g.status, g.discard, g.kept, g.touched), ("decided", True, 0, True))
        self.assertEqual(self.db.groups(keeps_nothing=True), [])
        self.assertEqual(self.db.groups(discarded=True), [g])
        self.assertEqual(self.db.losers(), {I("a.png"): (gid, []), I("b.png"): (gid, [])})
        # a re-match leaves the reviewer's discard alone
        self.db.upsert_groups(self.groups((["a.png", "b.png"], [("a.png", "b.png", 0.4)])), LARGEST, 0.1)
        g2 = self.db.group(gid)
        self.assertEqual((g2.status, g2.discard, g2.kept), ("decided", True, 0))
        self.assertTrue(self.db.undo(gid))
        g = self.db.group(gid)
        self.assertEqual((g.status, g.discard, g.kept), ("pending", False, 1))
        self.db.discard(gid)
        self.db.decide(gid, keeps={I("a.png"): True})  # ticking a keep takes the mark back
        g = self.db.group(gid)
        self.assertEqual((g.status, g.discard, g.kept), ("decided", False, 1))
        with self.assertRaises(ValueError):
            self.db.decide(gid, discard=True)

    def test_new_group_carries_the_keeps_of_a_changed_group(self):
        """A human decision is only ever replaced by another one: when a group the reviewer changed gains a member,
        the new group starts pending with those keeps, and later runs do not re-decide it."""
        self.db.upsert_groups(self.groups((["a.png", "b.png"], [("a.png", "b.png", 0.05)])), LARGEST, 0.1)
        old = self.db.groups()[0]
        self.db.keep_only(old.id, I("a.png"))  # the policy kept b.png (larger); the reviewer prefers a.png
        bigger = self.groups((["a.png", "b.png", "c.png"], [("a.png", "b.png", 0.05), ("b.png", "c.png", 0.05)]))
        stats = self.db.upsert_groups(bigger, LARGEST, 0.1)
        self.assertEqual((stats.new, stats.carried, stats.predecided, stats.stale), (1, 1, 0, 1))
        new = next(g for g in self.db.groups() if g.id != old.id)
        self.assertEqual((new.status, new.carried_from), ("pending", old.id))
        self.assertEqual({m.path: m.keep for m in self.db.members(new.id)}, {"a.png": True, "b.png": False, "c.png": False})
        self.assertEqual(self.db.losers(), {})  # nothing excluded until the reviewer decides the new group
        self.db.upsert_groups(bigger, LARGEST, 0.1)
        self.assertEqual(self.db.group(new.id).status, "pending")

    def test_untouched_policy_change_updates_keeps_and_unmatched_group_with_trashed_loser_goes_stale(self):
        policies = builtin_policies()
        r_hi = ImageRecord("hi.png", 10.0, 100, 1000, 1000, "PNG")
        r_lo = ImageRecord("lo.jpg", 20.0, 300, 500, 500, "JPEG")
        edge = [(r_hi.id, r_lo.id, 0.35)]

        # Untouched group updates keeps when switching from `largest` (lo.jpg) to `highest-quality` (hi.png)
        self.db.upsert_groups([([r_hi, r_lo], edge)], policies["largest"], 0.1)
        gid = self.db.groups()[0].id
        self.assertEqual({m.path: m.keep for m in self.db.members(gid)}, {"hi.png": False, "lo.jpg": True})
        self.db.upsert_groups([([r_hi, r_lo], edge)], policies["highest-quality"], 0.1)
        self.assertEqual({m.path: m.keep for m in self.db.members(gid)}, {"hi.png": True, "lo.jpg": False})
        self.assertFalse(self.db.undo(gid))

        # lo.jpg is in the trash and the run does not find the pair again (hi.png is another picture now). The
        # member in the trash must not keep the group decided: after a rollback lo.jpg would be moved again.
        self.db.decide(gid, status="decided")
        self.assertEqual(self.db.losers(), {r_lo.id: (gid, [r_hi.id])})
        stats = self.db.upsert_groups([], policies["highest-quality"], 0.1, trashed_items={r_lo.id})
        self.assertEqual(stats.stale, 1)
        self.assertEqual(self.db.group(gid).status, "stale")
        self.assertEqual(self.db.losers(), {})

    def test_group_with_trashed_member_reopens_when_the_pixels_no_longer_match(self):
        same, different = PixelVerdict.measured(1.0, 0.5), PixelVerdict.measured(40.0, 0.5)
        spec = self.groups((["a.png", "b.png"], [("a.png", "b.png", 0.3)]))
        edge = (I("a.png"), I("b.png"))
        self.db.upsert_groups(spec, LARGEST, 0.1, {edge: same})
        gid = self.db.groups()[0].id
        self.assertEqual(self.db.losers(), {I("a.png"): (gid, [I("b.png")])})
        # a.png went to the trash on the strength of this group; then the kept b.png was edited.
        stats = self.db.upsert_groups(spec, LARGEST, 0.1, {edge: different}, trashed_items={I("a.png")})
        self.assertEqual(stats.reopened, 1)
        self.assertEqual(self.db.group(gid).status, "pending")
        self.assertEqual({m.path: m.keep for m in self.db.members(gid)}, {"a.png": False, "b.png": True})
        self.assertEqual(self.db.losers(), {})
        self.assertFalse(self.db.undo(gid))  # no step back into the decision the old files supported

    def test_pixel_verdicts_of_another_decode_policy_are_never_reused(self):
        same = PixelVerdict.measured(1.0, 0.5)
        ab = self.groups((["a.png", "b.png"], [("a.png", "b.png", 0.3)]))
        cd = self.groups((["c.png", "d.png"], [("c.png", "d.png", 0.3)]))
        self.db.upsert_groups(ab, LARGEST, 0.1, {(I("a.png"), I("b.png")): same})
        self.assertIn((I("a.png"), I("b.png")), self.db.pixel_cache())
        # The verdict above was measured under another decode policy.
        self.db.set_meta("pixel_verdict_policy", "another-policy")
        self.db.conn.execute("DELETE FROM meta WHERE key = 'pixel_decode_policy'")
        self.db.conn.commit()
        self.assertEqual(self.db.pixel_cache(), {})
        # A run that does not find a, b again measures c, d under the active policy. The old verdict of a, b must not
        # come back as a cached one when a later run finds the pair again.
        self.db.upsert_groups(cd, LARGEST, 0.1, {(I("c.png"), I("d.png")): same})
        self.assertEqual(set(self.db.pixel_cache()), {(I("c.png"), I("d.png"))})

    def test_resized_pixel_same_pair_starts_pending_while_same_size_auto_decides(self):
        same = PixelVerdict.measured(0.5, 0.2)
        r_hi = ImageRecord("hi.png", 10.0, 400, 200, 200, "PNG")
        r_lo = ImageRecord("lo.jpg", 11.0, 100, 100, 100, "JPEG")
        r_eq = ImageRecord("eq.jpg", 12.0, 200, 200, 200, "JPEG")
        r_eq2 = ImageRecord("eq2.png", 13.0, 500, 200, 200, "PNG")
        stats = self.db.upsert_groups(
            [
                ([r_hi, r_lo], [(r_hi.id, r_lo.id, 0.05)]),
                ([r_eq, r_eq2], [(r_eq.id, r_eq2.id, 0.05)]),
            ],
            LARGEST,
            0.1,
            {(r_hi.id, r_lo.id): same, (r_eq.id, r_eq2.id): same},
        )
        self.assertEqual((stats.new, stats.predecided, stats.pixel_same), (2, 1, 2))
        by_first = {sorted(m.path for m in self.db.members(g.id))[0]: g for g in self.db.groups()}
        self.assertEqual((by_first["hi.png"].status, by_first["hi.png"].pixel), ("pending", "same"))
        self.assertEqual((by_first["eq.jpg"].status, by_first["eq.jpg"].pixel), ("decided", "same"))

    def test_multi_keep_losers_bind_only_to_matching_keeper(self):
        # Multi-keep decided group (e.g. 2 pages of a set): p1.png (keep), p1.jpg (drop, pixel=same to p1.png),
        # p2.png (keep, pixel=different to both). Backing keeper for p1.jpg must be ONLY [p1.png].
        p1_png = ImageRecord("p1.png", 1.0, 500, 100, 100, "PNG")
        p1_jpg = ImageRecord("p1.jpg", 2.0, 100, 100, 100, "JPEG")
        p2_png = ImageRecord("p2.png", 3.0, 500, 100, 100, "PNG")
        edges = [
            (p1_png.id, p1_jpg.id, 0.05),
            (p1_png.id, p2_png.id, 0.25),
            (p1_jpg.id, p2_png.id, 0.30),
        ]
        pixels = {
            (p1_png.id, p1_jpg.id): PixelVerdict.measured(0.4, 0.1),
            (p1_png.id, p2_png.id): PixelVerdict.measured(50.0, 10.0),
            (p1_jpg.id, p2_png.id): PixelVerdict.measured(50.0, 10.0),
        }
        self.db.upsert_groups([([p1_png, p1_jpg, p2_png], edges)], LARGEST, 0.1, pixels)
        gid = self.db.groups()[0].id
        self.db.decide(gid, keeps={p1_png.id: True, p1_jpg.id: False, p2_png.id: True}, status="decided")
        self.assertEqual(self.db.losers(), {p1_jpg.id: (gid, [p1_png.id])})

    def test_policy_change_freezes_groups_with_trashed_members(self):
        policies = builtin_policies()
        r_hi = ImageRecord("hi.png", 10.0, 100, 1000, 1000, "PNG")
        r_lo = ImageRecord("lo.jpg", 20.0, 300, 500, 500, "JPEG")
        edge = [(r_hi.id, r_lo.id, 0.05)]
        self.db.upsert_groups([([r_hi, r_lo], edge)], policies["largest"], 0.1)
        gid = self.db.groups()[0].id
        self.assertEqual({m.path: m.keep for m in self.db.members(gid)}, {"hi.png": False, "lo.jpg": True})

        # If hi.png is already trashed, switching policies must NOT flip keeps on this group
        stats = self.db.upsert_groups([([r_hi, r_lo], edge)], policies["highest-quality"], 0.1, trashed_items={r_hi.id})
        self.assertEqual(stats.keeps_changed, 0)
        self.assertEqual({m.path: m.keep for m in self.db.members(gid)}, {"hi.png": False, "lo.jpg": True})

        # Without trashed members, switching policies updates keeps and increments keeps_changed
        stats2 = self.db.upsert_groups([([r_hi, r_lo], edge)], policies["highest-quality"], 0.1)
        self.assertEqual(stats2.keeps_changed, 1)
        self.assertEqual({m.path: m.keep for m in self.db.members(gid)}, {"hi.png": True, "lo.jpg": False})

    def test_touched_decided_group_reopens_when_a_member_file_changes(self):
        spec = self.groups((["a.png", "b.png"], [("a.png", "b.png", 0.3)]))
        self.db.upsert_groups(spec, LARGEST, 0.1)
        gid = self.db.groups()[0].id
        self.db.keep_only(gid, I("b.png"))
        self.assertEqual((self.db.group(gid).status, self.db.group(gid).touched), ("decided", True))
        self.assertEqual(self.db.losers(), {I("a.png"): (gid, [I("b.png")])})

        # Unchanged kept file keeps the human decision.
        stats = self.db.upsert_groups(spec, LARGEST, 0.1)
        self.assertEqual(stats.reopened, 0)
        self.assertEqual(self.db.group(gid).status, "decided")

        # Replacing the kept file (changed mtime/size) reopens the touched group to pending while preserving keeps.
        self.recs["b.png"] = rec("b.png", size=25, mtime=50.0)
        changed_spec = self.groups((["a.png", "b.png"], [("a.png", "b.png", 0.05)]))
        stats2 = self.db.upsert_groups(changed_spec, LARGEST, 0.1)
        self.assertEqual(stats2.reopened, 1)
        self.assertEqual(self.db.group(gid).status, "pending")
        self.assertEqual(self.db.losers(), {})
        self.assertEqual({m.path: m.keep for m in self.db.members(gid)}, {"a.png": False, "b.png": True})

        # A follow-up run does not auto-redecide the touched group, and a stale->return cycle remembers pending.
        stats3 = self.db.upsert_groups(changed_spec, LARGEST, 0.1)
        self.assertEqual(stats3.redecided, 0)
        self.assertEqual(self.db.group(gid).status, "pending")
        self.db.upsert_groups([], LARGEST, 0.1)
        self.assertEqual(self.db.group(gid).status, "stale")
        self.db.upsert_groups(changed_spec, LARGEST, 0.1)
        self.assertEqual(self.db.group(gid).status, "pending")

        # The reviewer decides again. Then the rejected file is replaced: the group reopens the same way.
        self.db.keep_only(gid, I("b.png"))
        self.assertEqual(self.db.upsert_groups(changed_spec, LARGEST, 0.1).reopened, 0)
        self.assertEqual(self.db.losers(), {I("a.png"): (gid, [I("b.png")])})
        self.recs["a.png"] = rec("a.png", size=999, w=40, h=40, mtime=60.0)
        stats4 = self.db.upsert_groups(self.groups((["a.png", "b.png"], [("a.png", "b.png", 0.05)])), LARGEST, 0.1)
        self.assertEqual(stats4.reopened, 1)
        self.assertEqual(self.db.group(gid).status, "pending")
        self.assertEqual(self.db.losers(), {})
        self.assertEqual({m.path: m.keep for m in self.db.members(gid)}, {"a.png": False, "b.png": True})


class CliReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        img = os.path.join(self.tmp.name, "img")
        os.makedirs(img)
        for p in ("a.png", "b.png", "c.png", "d.png"):
            open(os.path.join(img, p), "wb").close()
        self.project = Project(os.path.join(self.tmp.name, "project"), create=True)
        self.project.import_images([img])
        ids = {row["path"]: item for item, row in self.project.items.items()}
        source = next(iter(self.project.sources))
        self.records = [
            ImageRecord(p, 0.0, s, 1, 1, "PNG", source, ids[p]) for p, s in [("a.png", 1), ("b.png", 2), ("c.png", 3), ("d.png", 4)]
        ]
        self.emb = np.array([[0.0], [0.05], [0.3], [5.0]], dtype=np.float32)

    def tearDown(self):
        self.project.close()
        self.tmp.cleanup()

    def run_dedupe(self, *extra):
        with (
            mock.patch.object(cli_mod, "load_database", return_value=(self.records, self.emb)),
            mock.patch.object(cli_mod, "EmbeddingDB") as store,
        ):
            store.return_value.__enter__.return_value.model_id = "m"
            return CliRunner().invoke(
                cli, ["run", str(self.project.directory), "--skip-update", "--no-pixel-check", "-c", "cpu", *extra]
            )

    def test_review_threshold_stores_groups_and_moves_nothing(self):
        res = self.run_dedupe("--review-threshold", "0.5")
        self.assertEqual(res.exit_code, 0, res.output)
        with rv.ReviewDB(str(self.project.directory / REVIEW)) as review:
            self.assertEqual(review.counts()["pending"], 1)
            g = review.groups()[0]
            self.assertEqual(g.n, 3)
            self.assertEqual({m.path: m.keep for m in review.members(g.id)}, {"a.png": False, "b.png": False, "c.png": True})
            self.assertEqual(review.get_meta("model_id"), "m")
            self.assertEqual(review.auto_threshold, 0.1)
        res = CliRunner().invoke(cli, ["status", str(self.project.directory)])
        self.assertEqual(res.exit_code, 0, res.output)
        self.assertIn("pending  1", res.output)
        self.assertIn("0 images excluded", res.output)
        self.assertEqual(len(os.listdir(os.path.join(self.tmp.name, "img"))), 4)

    def test_recorded_policy_honored_when_k_omitted_and_overridden_when_passed(self):
        # First run with `-k newest` records policy `newest`; c.png is largest, a.png is newest.
        for rec_i, mtime in zip(self.records, [100.0, 50.0, 10.0, 1.0]):
            self.records[self.records.index(rec_i)] = ImageRecord(
                rec_i.path, mtime, rec_i.size, rec_i.width, rec_i.height, rec_i.format, rec_i.source_id, rec_i.id
            )
        res = self.run_dedupe("--review-threshold", "0.5", "-k", "newest")
        self.assertEqual(res.exit_code, 0, res.output)
        with rv.ReviewDB(str(self.project.directory / REVIEW)) as review:
            self.assertEqual(review.get_meta("policy"), "newest")
            gid = review.groups()[0].id
            self.assertEqual({m.path: m.keep for m in review.members(gid)}, {"a.png": True, "b.png": False, "c.png": False})

        # Second run WITHOUT `-k` honors recorded `newest` rather than resetting to default `highest-quality`
        res2 = self.run_dedupe("--review-threshold", "0.5")
        self.assertEqual(res2.exit_code, 0, res2.output)
        with rv.ReviewDB(str(self.project.directory / REVIEW)) as review:
            self.assertEqual(review.get_meta("policy"), "newest")
            self.assertEqual({m.path: m.keep for m in review.members(gid)}, {"a.png": True, "b.png": False, "c.png": False})

        # Explicit `-k largest` overrides and re-derives keeps
        res3 = self.run_dedupe("--review-threshold", "0.5", "-k", "largest")
        self.assertEqual(res3.exit_code, 0, res3.output)
        with rv.ReviewDB(str(self.project.directory / REVIEW)) as review:
            self.assertEqual(review.get_meta("policy"), "largest")
            self.assertEqual({m.path: m.keep for m in review.members(gid)}, {"a.png": False, "b.png": False, "c.png": True})

    def test_dtype_flag_passes_to_pytorch_encoder_in_run_and_update_db(self):
        seen_dtypes: list[str | None] = []

        class FakeEncoder:
            model_id = "m"
            encoder_dtype = "fp32"

            def __init__(self, *args, dtype=None, **kwargs):
                seen_dtypes.append(dtype)

            def close(self):
                pass

        for subcmd in ("update-db", "run"):
            with (
                mock.patch.object(cli_mod, "_clip_encoder_cls", return_value=FakeEncoder),
                mock.patch.object(cli_mod, "update_database"),
                mock.patch.object(cli_mod, "load_database", return_value=(self.records, self.emb)),
                mock.patch.object(cli_mod, "EmbeddingDB") as store,
            ):
                store.return_value.__enter__.return_value.model_id = "m"
                res = CliRunner().invoke(
                    cli,
                    [subcmd, str(self.project.directory), "-c", "cpu", "--dtype", "fp32"]
                    + (["--no-pixel-check"] if subcmd == "run" else []),
                )
            self.assertEqual(res.exit_code, 0, res.output)
        self.assertEqual(seen_dtypes, ["fp32", "fp32"])


if __name__ == "__main__":
    unittest.main()
