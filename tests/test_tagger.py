import errno
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import PIL.Image
import torch
from click.testing import CliRunner
from safetensors.torch import save_file

from picurate.project.captions import Generated, combine
from picurate.project.project import Project
from picurate.tagger import cli as cli_mod
from picurate.tagger.captions import (
    Captioner,
    CaptionOptions,
    Vocabulary,
    expand_character,
    format_replacements,
    parse_replacements,
    prompt_form,
    resolution_tags,
)
from picurate.tagger.cli import cli
from picurate.tagger.model import TaggerConfig, TaggerPreprocess, ViTDetTagger, load_model
from picurate.tagger.tag_db import Binding, TagDB, TagDBMismatchError
from picurate.tagger.tagger import MAX_TAGGER_BATCH_SIZE, validate_tagger_batch_size

# A vocabulary in the checkpoint's layout (category blocks in this order, "style" = artists), general tags in
# popularity order like the real one.
SPLIT = [
    ["general", ["1girl", "solo", "long_hair", "smile", "2boys", "simple_background", "^_^"]],
    ["character", ["artoria_pendragon_(fate)", "hatsune_miku"]],
    ["copyright", ["fate_(series)", "original"]],
    ["style", ["some_artist"]],
    ["meta", ["highres", "md5_mismatch", "official_art", "watercolor_(medium)"]],
    ["rating", ["rating:s", "rating:g", "rating:q", "rating:e"]],
]
TAGS = [t for _, tags in SPLIT for t in tags]
CONFIG = {
    "tags": TAGS,
    "tags_split": [[c, len(t)] for c, t in SPLIT],
    "category_best_threshold": {"general": 0.3, "character": 0.3, "copyright": 0.3, "style": 0.3, "meta": 0.3, "rating": 0.4},
}


def _probs(**scores: float) -> np.ndarray:
    p = np.zeros(len(TAGS), np.float32)
    for tag, v in scores.items():
        p[TAGS.index(tag.replace("__", ":"))] = v
    return p


# general sorted by confidence: smile > solo > 1girl; 2boys counts as a count tag
SCENE = _probs(
    smile=0.95,
    solo=0.9,
    **{"1girl": 0.8, "2boys": 0.4, "^_^": 0.5},
    long_hair=0.1,
    **{"artoria_pendragon_(fate)": 0.7, "fate_(series)": 0.6, "some_artist": 0.7},
    md5_mismatch=0.9,
    official_art=0.5,
    **{"watercolor_(medium)": 0.4},
    highres=0.9,
    rating__s=0.3,
    rating__g=0.6,
)


class CaptionTests(unittest.TestCase):
    def setUp(self):
        self.vocab = Vocabulary.from_config(CONFIG)

    def caption(self, probs=SCENE, size=(1000, 1300), **kw) -> str:
        opts = CaptionOptions(**kw)
        cap_default = Captioner(self.vocab, opts)
        out_default = cap_default.caption(probs, *size)
        if cap_default._native is not None:
            cap_py = Captioner(self.vocab, opts)
            cap_py._native = None
            out_py = cap_py.caption(probs, *size)
            self.assertEqual(out_default.entries, out_py.entries)
            self.assertEqual(out_default.scored, out_py.scored)
            batch_out = cap_default.caption_batch(np.expand_dims(probs, 0), [size[0]], [size[1]])
            self.assertEqual(batch_out[0].entries, out_py.entries)
        return out_default.text

    def test_helpers(self):
        self.assertEqual(prompt_form("long_hair"), "long hair")
        self.assertEqual(prompt_form("^_^"), "^_^")
        self.assertEqual(expand_character("artoria_pendragon_(fate)"), ["artoria_pendragon", "fate"])
        self.assertEqual(expand_character("name_(costume)_(series)"), ["name_(costume)", "series"])
        self.assertEqual(expand_character("hatsune_miku"), ["hatsune_miku"])
        self.assertEqual(resolution_tags(500, 500), ["lowres"])
        self.assertEqual(resolution_tags(827, 1208), ["highres"])
        self.assertEqual(resolution_tags(3200, 100), ["highres", "absurdres"])
        self.assertEqual(resolution_tags(1000, 10000), ["highres", "absurdres", "incredibly_absurdres"])
        self.assertEqual(parse_replacements(r"a b,c;x\,y,z"), {"a_b": "c", "x,y": "z"})
        tricky = {"a,b": "c;d", r"x\y": "", "simple_background": "white_background"}
        self.assertEqual(parse_replacements(format_replacements(tricky)), tricky)
        with self.assertRaises(ValueError):
            parse_replacements("a,b,c")

    def test_float32_threshold_boundaries_match_across_python_rust_and_db(self):
        # IEEE-754 binary32 values where float32(t) < float64(t): 0.24, 0.35, 0.7
        p = _probs(
            **{"1girl": 0.24, "fate_(series)": 0.24, "some_artist": 0.35, "artoria_pendragon_(fate)": 0.7},
            rating__g=0.8,
        )
        text = self.caption(
            p,
            style="anima",
            thresholds={"general": 0.24, "copyright": 0.24, "artist": 0.35, "character": 0.7},
        )
        for expected_tag in ("1girl", "fate (series)", "@some artist", "artoria pendragon (fate)"):
            self.assertIn(expected_tag, text)
        with tempfile.TemporaryDirectory() as tmp:
            rec = cli_mod.ImageRecord("a.png", 1.0, 10, 800, 800, "PNG")
            with TagDB(os.path.join(tmp, "t.sqlite")) as db:
                db.bind(Binding("m@1", "fp16", 0.24), self.vocab)
                db.store([(rec, p)], self.vocab)
                ((_, loaded),) = list(db.scores(None, len(TAGS)))
                self.assertEqual(loaded[TAGS.index("1girl")], np.float32(0.24))

    def test_anima_sections(self):
        text = self.caption(style="anima", prefix=["masterpiece", "best quality"], thresholds={"artist": 0.5})
        self.assertEqual(
            text,
            "masterpiece, best quality, highres, official art, watercolor (medium), safe, 1girl, 2boys, "
            "artoria pendragon (fate), fate (series), @some artist, smile, solo, ^_^",
        )

    def test_sdxl_matches_wd14_layout(self):
        text = self.caption(style="sdxl", always_first=["1girl", "1boy"], thresholds={"artist": 0.5})
        # characters expanded first, then series and artist, general in vocabulary (popularity) order, meta, rating last
        self.assertEqual(
            text,
            "1girl, artoria pendragon, fate, fate (series), some artist, solo, smile, 2boys, ^_^, "
            "highres, official art, watercolor (medium), general",
        )

    def test_resolution_and_meta_modes(self):
        # size: highres from the pixels, the predicted one ignored; 400x400 is lowres
        self.assertIn("lowres", self.caption(size=(400, 400)))
        self.assertNotIn("highres", self.caption(size=(400, 400)))
        self.assertIn("highres", self.caption(size=(400, 400), resolution="predicted"))
        self.assertNotIn("res", self.caption(resolution="none"))
        self.assertIn("md5 mismatch", self.caption(meta="all"))
        self.assertNotIn("md5 mismatch", self.caption())
        none = self.caption(meta="none")
        self.assertNotIn("official art", none)
        self.assertNotIn("highres", none)

    def test_thresholds_filters_and_replacements(self):
        self.assertNotIn("some artist", self.caption(thresholds={"artist": 2}))
        self.assertIn("long hair", self.caption(thresholds={"general": 0.05}))
        text = self.caption(
            undesired=frozenset({"smile", "safe"}), replacements={"solo": "alone", "^_^": ""}, thresholds={"artist": 2}
        )
        self.assertNotIn("smile", text)
        self.assertNotIn("safe", text)
        self.assertNotIn("^_^", text)
        self.assertIn("alone", text)
        self.assertNotIn("safe", self.caption(rating=False))

    def test_sdxl_series_once_and_software_medium_dropped(self):
        probs = _probs(**{"artoria_pendragon_(fate)": 0.9, "fate_(series)": 0.9}, rating__g=0.6)
        vocab = Vocabulary.from_config({
            **CONFIG,
            "tags": [t if t != "fate_(series)" else "fate" for t in TAGS],
            "tags_split": CONFIG["tags_split"],
        })  # fmt: skip
        text = Captioner(vocab, CaptionOptions(style="sdxl")).caption(probs, 600, 600).text
        self.assertEqual(text, "artoria pendragon, fate, general")
        meta = Vocabulary.from_config({**CONFIG, "tags": [t if t != "md5_mismatch" else "photoshop_(medium)" for t in TAGS]})
        filtered = Captioner(meta, CaptionOptions()).caption(SCENE, 600, 600).text
        self.assertNotIn("photoshop", filtered)
        self.assertIn("watercolor (medium)", filtered)
        self.assertIn("photoshop (medium)", Captioner(meta, CaptionOptions(meta="all")).caption(SCENE, 600, 600).text)

    def test_always_first_follows_sd_scripts(self):
        both = _probs(solo=0.9, **{"1girl": 0.8, "2boys": 0.8}, rating__g=0.6)
        self.assertEqual(self.caption(both, style="sdxl", always_first=["1girl", "2boys"]), "2boys, 1girl, solo, highres, general")
        self.assertEqual(self.caption(both, style="sdxl", always_first=["1girl", "1boy"]), "1girl, solo, 2boys, highres, general")

    def test_override_artist(self):
        options = dict(override_artists=["nnn_yryr", "other_one"], thresholds={"artist": 0.1})
        anima = self.caption(style="anima", **options)
        self.assertIn("fate (series), @nnn yryr, @other one, smile", anima)
        self.assertNotIn("some artist", anima)
        self.assertIn("fate (series), nnn yryr, other one, 1girl", self.caption(style="sdxl", **options))
        # even with artist predictions disabled
        self.assertIn("@nnn yryr", self.caption(override_artists=["nnn_yryr"], thresholds={"artist": 2}))
        # empty override list removes predicted artists on both Python and native renderers
        self.assertNotIn("some artist", self.caption(style="anima", override_artists=[], thresholds={"artist": 0.1}))
        self.assertNotIn("some artist", self.caption(style="sdxl", override_artists=[], thresholds={"artist": 0.1}))


# -- a tiny checkpoint with the real architecture, for the model and the CLI ------------------------------------------

TINY = {
    "img_size": 56, "patch_size": 14, "embed_dim": 32, "depth": 2, "num_heads": 2, "mlp_ratio": 2.0, "window_size": 2,
    "global_att_blocks": [1], "pretrain_img_size": 28, "rope_pt_size": None, "num_classes": len(TAGS),
    "use_rope": True, "use_interp_rope": True, "use_abs_pos": True, "tile_abs_pos": True, "pretrain_use_cls_token": True,
    "retain_cls_token": False, "rel_pos_blocks": [], "init_values": None, "ln_pre": True, "ln_post": False,
    "bias_patch_embed": False, "qkv_bias": True, "act_layer": "GELU", "norm_layer": "LayerNorm", "in_chans": 3,
}  # fmt: skip


def _write_tiny_checkpoint(directory: str) -> None:
    torch.manual_seed(0)
    net = ViTDetTagger(TaggerConfig.from_json(TINY))
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.2)
    save_file({k: v.contiguous() for k, v in net.state_dict().items()}, os.path.join(directory, "model.safetensors"))
    with open(os.path.join(directory, "config.json"), "w") as f:
        json.dump({**TINY, **CONFIG}, f)


class ModelTests(unittest.TestCase):
    def test_preprocess_flattens_alpha_on_white_and_pads_black(self):
        img = PIL.Image.new("RGBA", (40, 20), (255, 0, 0, 0))  # fully transparent red
        x = TaggerPreprocess(56, np.dtype(np.float32))(img)
        self.assertEqual(x.shape, (3, 56, 56))
        self.assertTrue(np.allclose(x[:, 28, 28], 1.0))  # white content
        self.assertTrue(np.allclose(x[:, 0, 28], -1.0))  # black padding above
        self.assertEqual(TaggerPreprocess(56, np.dtype(np.float16))(PIL.Image.new("L", (56, 56))).dtype, np.float16)

    def test_load_casts_weights_but_keeps_rope_fp32(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_tiny_checkpoint(tmp)
            x = torch.rand(2, 3, 56, 56) * 2 - 1
            ref = load_model(tmp).model(x)
            half = load_model(tmp, dtype=torch.bfloat16).model
            self.assertEqual(half.head.weight.dtype, torch.bfloat16)
            self.assertEqual(half.blocks[0].attn.rope_cos.dtype, torch.float32)
            self.assertEqual(ref.shape, (2, len(TAGS)))
            self.assertLess((half(x.bfloat16()).float().sigmoid() - ref.sigmoid()).abs().max().item(), 0.05)

    def test_triton_kernels_refuse_tensors_past_32_bit_offsets(self):
        from picurate.tagger.kernels import _check_triton_i32_elements

        _check_triton_i32_elements(2**31 - 1, "linear")
        with self.assertRaises(ValueError):
            _check_triton_i32_elements(2**31, "linear")


class CliTests(unittest.TestCase):
    def test_pillow_fallback_image_is_tagged_and_caption_write_errors_skip_or_stop(self):
        """An image that only Pillow decodes goes through the tagger's fallback loop. If one image's caption file
        cannot be written, the run logs a warning, skips that image, tags the remaining images and ends with exit
        status 1. If the file system refuses every write, the run stops."""
        import logging

        with tempfile.TemporaryDirectory() as tmp:
            model_dir, image_dir = os.path.join(tmp, "model"), os.path.join(tmp, "img")
            os.makedirs(model_dir)
            os.makedirs(image_dir)
            _write_tiny_checkpoint(model_dir)
            PIL.Image.new("RGB", (64, 32), (200, 10, 10)).save(os.path.join(image_dir, "a.ppm"))
            PIL.Image.new("RGB", (64, 32), (10, 200, 10)).save(os.path.join(image_dir, "b.png"))
            run = ["run", image_dir, "--model", model_dir, "--device", "cpu", "-b", "2", "-j", "1", "--threshold", "0"]
            runner = CliRunner()
            r = runner.invoke(cli, run, catch_exceptions=False)
            self.assertEqual(r.exit_code, 0, r.output)
            self.assertTrue(Path(image_dir, "a.txt").read_text().startswith("lowres, "))
            self.assertTrue(Path(image_dir, "b.txt").read_text().startswith("lowres, "))

            os.remove(os.path.join(image_dir, "a.txt"))
            os.remove(os.path.join(image_dir, "b.txt"))
            os.mkdir(os.path.join(image_dir, "a.txt"))
            with self.assertLogs("picurate.tagger.cli", level=logging.WARNING) as cm:
                r = runner.invoke(cli, run, catch_exceptions=False)
            self.assertEqual(r.exit_code, 1, r.output)  # the run finished, but not every caption was written
            self.assertTrue(any("Cannot write caption file" in line and "a.ppm" in line for line in cm.output), cm.output)
            self.assertTrue(any("1 skipped due to caption file errors" in line for line in cm.output), cm.output)
            self.assertTrue(Path(image_dir, "b.txt").read_text().startswith("lowres, "))

            # A full file system fails every write: the run stops at the first one instead of skipping each image.
            os.remove(os.path.join(image_dir, "b.txt"))
            full = OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            with mock.patch("picurate.tagger.cli.write_text_atomic", side_effect=full) as write:
                r = runner.invoke(cli, run)
            self.assertEqual(r.exit_code, 1, r.output)
            self.assertIsInstance(r.exception, SystemExit, r.output)  # reported by the command, not a traceback
            self.assertEqual(write.call_count, 1)
            self.assertIn("--existing skip to resume", r.output)

    def test_tags_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir, image_dir = os.path.join(tmp, "model"), os.path.join(tmp, "img")
            os.makedirs(model_dir)
            os.makedirs(os.path.join(image_dir, "sub"))
            _write_tiny_checkpoint(model_dir)
            PIL.Image.new("RGB", (64, 32), (200, 10, 10)).save(os.path.join(image_dir, "a.png"))
            PIL.Image.new("RGBA", (30, 30)).save(os.path.join(image_dir, "b.webp"))
            PIL.Image.new("RGB", (30, 30)).save(os.path.join(image_dir, "sub", "c.jpg"))
            with open(os.path.join(image_dir, "b.txt"), "w") as f:
                f.write("keep me\n")
            base = ["run", image_dir, "--model", model_dir, "--device", "cpu", "-b", "2", "-j", "1", "--threshold", "0"]
            runner = CliRunner()

            r = runner.invoke(cli, base + ["--existing", "skip", "--prefix", "masterpiece"], catch_exceptions=False)
            self.assertEqual(r.exit_code, 0, r.output)
            with open(os.path.join(image_dir, "a.txt")) as f:
                a = f.read()
            self.assertTrue(a.startswith("masterpiece, lowres, "), a)  # 64x32 is lowres by size
            self.assertTrue(a.endswith("\n"))
            with open(os.path.join(image_dir, "b.txt")) as f:
                self.assertEqual(f.read(), "keep me\n")
            self.assertFalse(os.path.exists(os.path.join(image_dir, "sub", "c.txt")))  # not recursive

            r = runner.invoke(cli, base + ["--existing", "append", "-r", "--style", "sdxl"], catch_exceptions=False)
            self.assertEqual(r.exit_code, 0, r.output)
            with open(os.path.join(image_dir, "b.txt")) as f:
                b = f.read().strip()
            self.assertTrue(b.startswith("keep me, 1girl, "), b)
            self.assertTrue(os.path.exists(os.path.join(image_dir, "sub", "c.txt")))

            out = os.path.join(tmp, "captions.jsonl")
            r = runner.invoke(cli, base + ["-o", out], catch_exceptions=False)
            self.assertEqual(r.exit_code, 0, r.output)
            with open(out) as f:
                rows = [json.loads(line) for line in f]
            self.assertEqual(sorted(os.path.basename(row["image_path"]) for row in rows), ["a.png", "b.webp"])
            self.assertEqual(next(row for row in rows if row["image_path"].endswith("a.png"))["image_size"], [64, 32])

            # Guard against overwriting source images via --caption-extension and against >64 Triton batch overflow
            a_path = Path(image_dir) / "a.png"
            a_bytes = a_path.read_bytes()
            for forbidden in (".png", ".b.png", ".jxl", ".avif", ".heic"):
                bad_ext = runner.invoke(cli, base + ["--caption-extension", forbidden])
                self.assertNotEqual(bad_ext.exit_code, 0, forbidden)
            self.assertEqual(a_path.read_bytes(), a_bytes)
            bad_bs = runner.invoke(cli, ["run", image_dir, "--model", model_dir, "-b", str(MAX_TAGGER_BATCH_SIZE + 1)])
            self.assertNotEqual(bad_bs.exit_code, 0)
            self.assertEqual(validate_tagger_batch_size(MAX_TAGGER_BATCH_SIZE), MAX_TAGGER_BATCH_SIZE)
            with self.assertRaises(ValueError):
                validate_tagger_batch_size(MAX_TAGGER_BATCH_SIZE + 1)

            # CaptionWriter.write enforces the suffix and protected-path guards on its own, without the checks of `run`
            cap_obj = Captioner(Vocabulary.from_config(CONFIG), CaptionOptions()).caption(SCENE, 64, 32)
            with self.assertRaises(ValueError):
                cli_mod.CaptionWriter(
                    image_dir, existing="overwrite", extension=".b.png", separator=", ", output_path=None, debug=False
                )
            writer = cli_mod.CaptionWriter(
                image_dir,
                existing="overwrite",
                extension=".txt",
                separator=", ",
                output_path=None,
                debug=False,
                protected_paths=[os.path.join(image_dir, "a.txt")],
            )
            with self.assertRaises(RuntimeError):
                writer.write(cli_mod.ImageRecord("a.png", 1.0, 10, 64, 32, "PNG"), cap_obj)

            # Same-stem collision in one folder (`a.png` + `a.jpg`) is refused for sidecars, allowed with -o
            PIL.Image.new("RGB", (64, 32), (10, 200, 10)).save(os.path.join(image_dir, "a.jpg"))
            coll = runner.invoke(cli, base)
            self.assertNotEqual(coll.exit_code, 0)
            self.assertIn("map to the same caption file", coll.output)
            out_coll = os.path.join(tmp, "coll.jsonl")
            ok_coll = runner.invoke(cli, base + ["-o", out_coll], catch_exceptions=False)
            self.assertEqual(ok_coll.exit_code, 0, ok_coll.output)


class TagDBTests(unittest.TestCase):
    def test_store_keeps_floor_and_ratings_and_round_trips_vocabulary(self):
        vocab = Vocabulary.from_config(CONFIG)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "t.sqlite")
            rec = cli_mod.ImageRecord("x/a.png", 1.5, 10, 64, 32, "PNG")
            with TagDB(path) as db:
                db.bind(Binding("m@1", "fp16", 0.3), vocab)
                db.store([(rec, SCENE)], vocab)
                db.store([(rec, SCENE)], vocab)  # replacing an image does not duplicate it
                self.assertEqual(db.load_index(), {rec.id: 1.5})
                stored = {TAGS[i]: p for i, p in db.conn.execute("SELECT tag_id, prob FROM scores")}
                # everything >= 0.3 plus all four ratings, even the zero ones
                expected = {t for t in TAGS if SCENE[TAGS.index(t)] >= 0.3} | {"rating:s", "rating:g", "rating:q", "rating:e"}
                self.assertEqual(set(stored), expected)
                again = db.vocabulary()
                self.assertEqual(list(again.tags), TAGS)
                self.assertEqual(again.slices, vocab.slices)
                self.assertEqual(again.thresholds, vocab.thresholds)
                ((got_rec, probs),) = db.scores(None, len(TAGS))
                self.assertEqual(got_rec, rec)
                self.assertTrue(np.allclose(probs, np.where((SCENE >= 0.3) | (np.arange(len(TAGS)) >= 15), SCENE, 0)))
                # same binding: fine; any difference: refused, or reset when asked
                db.bind(Binding("m@1", "fp16", 0.3), vocab)
                for other in (Binding("m@2", "fp16", 0.3), Binding("m@1", "fp32", 0.3), Binding("m@1", "fp16", 0.1)):
                    with self.assertRaises(TagDBMismatchError):
                        db.bind(other, vocab)
                db.bind(Binding("m@2", "fp16", 0.3), vocab, reset_on_mismatch=True)
                self.assertEqual(len(db), 0)
                self.assertEqual(db.conn.execute("SELECT COUNT(*) FROM scores").fetchone()[0], 0)
                db.store([(rec, SCENE)], vocab)
                db.delete([rec.id])
                self.assertEqual(db.conn.execute("SELECT COUNT(*) FROM scores").fetchone()[0], 0)  # cascades

            # Scores without a recorded decode policy are refused on every open, read-only or not, until a rebuild
            legacy_path = os.path.join(tmp, "legacy_tag.sqlite")
            with TagDB(legacy_path) as db:
                db.bind(Binding("m@1", "fp16", 0.3), vocab)
                db.store([(rec, SCENE)], vocab)
                db.conn.execute("DELETE FROM meta WHERE key = 'decode_policy'")
                db.conn.commit()
            for mode in ({"readonly": True}, {}, {"create": False}):
                with self.assertRaisesRegex(TagDBMismatchError, "picurate tag update --force-update", msg=mode):
                    TagDB(legacy_path, **mode)
            with TagDB(legacy_path, rebuild=True) as db:
                self.assertEqual(len(db), 1)  # opening for the rebuild drops nothing by itself
                with self.assertRaises(TagDBMismatchError):
                    db.bind(Binding("m@1", "fp16", 0.3), vocab)
                db.bind(Binding("m@1", "fp16", 0.3), vocab, reset_on_mismatch=True)
                self.assertEqual(db.get_meta("decode_policy"), "rgb8-exif-white255-v1")
                self.assertEqual(len(db), 0)
            with TagDB(legacy_path) as db:
                db.bind(Binding("m@1", "fp16", 0.3), vocab)
                # Another schema version is refused the same way; the rebuild empties the file and keeps the options
                db.store([(rec, SCENE)], vocab)
                db.set_caption_options({"options": {}, "combine": "merge"})
                db.conn.execute("UPDATE meta SET value = 'other' WHERE key = 'schema_version'")
                db.conn.commit()
            for mode in ({"readonly": True}, {}):
                with self.assertRaisesRegex(TagDBMismatchError, "schema version other.*--force-update", msg=mode):
                    TagDB(legacy_path, **mode)
            with TagDB(legacy_path, rebuild=True) as db:
                self.assertEqual(len(db), 0)
                self.assertEqual(db.caption_options(), {"options": {}, "combine": "merge"})


def _scored_project(tmp: str, images: dict[str, tuple[int, int, int]], combine_mode: str) -> tuple[str, str, str]:
    """A project over ``images`` (name -> colour) whose tag database holds SCENE for every image, made without a
    model. Returns ``(image directory, project directory, tag database)``."""
    image_dir, project_dir = os.path.join(tmp, "img"), os.path.join(tmp, "project")
    os.makedirs(image_dir, exist_ok=True)
    for name, colour in images.items():
        PIL.Image.new("RGB", (40, 30), colour).save(os.path.join(image_dir, name))
    project = Project(project_dir, create=True)
    project.import_images([image_dir])
    db = os.path.join(project_dir, "tags.sqlite")
    vocab = Vocabulary.from_config(CONFIG)
    with TagDB(db) as store:
        store.bind(Binding("m@1", "fp32", 0.05), vocab)
        rows = []
        for item, row in project.items.items():
            st = os.stat(project.original_path(item))
            rows.append((cli_mod.ImageRecord(row["path"], st.st_mtime, st.st_size, 40, 30, "PNG", row["source_id"], item), SCENE))
        store.store(rows, vocab)
        store.set_caption_options({"options": CaptionOptions().to_json(), "combine": combine_mode})
    project.close()
    return image_dir, project_dir, db


class UpdateExportTests(unittest.TestCase):
    def test_scores_of_another_decode_policy_are_refused_by_every_command(self):
        """A tag database from before the decode policy was recorded: no command takes captions from it, records
        options in it or writes captions without its tags, and each one names the command that rebuilds it."""
        from picurate.dataset_editor.render import export_project

        with tempfile.TemporaryDirectory() as tmp:
            tmp = os.path.realpath(tmp)
            os.makedirs(os.path.join(tmp, "img"))
            with open(os.path.join(tmp, "img", "a.txt"), "w") as f:
                f.write("imported caption\n")
            image_dir, project_dir, db = _scored_project(tmp, {"a.png": (200, 0, 0), "b.png": (0, 200, 0)}, "overwrite")
            runner = CliRunner()
            r = runner.invoke(cli, ["export", project_dir], catch_exceptions=False)
            self.assertEqual(r.exit_code, 0, r.output)
            exported = {name: Path(image_dir, name).read_text() for name in ("a.txt", "b.txt")}
            self.assertNotIn("imported", exported["a.txt"])  # overwrite: the tags replaced the imported caption

            conn = sqlite3.connect(db)
            conn.execute("DELETE FROM meta WHERE key = 'decode_policy'")
            conn.commit()
            recorded = conn.execute("SELECT value FROM meta WHERE key = 'caption_options'").fetchone()
            out_json = os.path.join(tmp, "captions.json")
            for args in (
                ["update", project_dir],  # every image is up to date: refused all the same
                ["configure", project_dir],
                ["configure", project_dir, "--combine", "append"],
                ["export", project_dir],
                ["export", project_dir, "--force"],
                ["export", project_dir, "-n"],
                ["export", project_dir, "-o", out_json],
            ):
                with mock.patch.object(cli_mod, "Tagger", side_effect=AssertionError("loaded")):
                    r = runner.invoke(cli, args)
                self.assertEqual(r.exit_code, 1, (args, r.output))
                self.assertIn("picurate tag update --force-update", r.output, args)
            self.assertEqual({name: Path(image_dir, name).read_text() for name in exported}, exported)
            self.assertFalse(os.path.exists(out_json))
            self.assertEqual(conn.execute("SELECT value FROM meta WHERE key = 'caption_options'").fetchone(), recorded)
            conn.close()

            # the editor's export has no tag captions to write either, and leaves the output alone
            project = Project(project_dir)
            self.addCleanup(project.close)
            snapshot = project.export_snapshot(project.states(), "PNG")
            with self.assertRaises(TagDBMismatchError):
                export_project(project.directory, snapshot)
            self.assertEqual(list((project.directory / "output").glob("*.txt")), [])

    def test_export_refuses_two_images_with_one_caption_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = os.path.realpath(tmp)
            image_dir, project_dir, _ = _scored_project(
                tmp, {"a.png": (200, 0, 0), "a.jpg": (0, 200, 0), "c.png": (0, 0, 200)}, "skip"
            )
            runner = CliRunner()
            for extra in ([], ["--force"], ["-n"]):
                r = runner.invoke(cli, ["export", project_dir] + extra)
                self.assertEqual(r.exit_code, 1, r.output)
                self.assertIn("a.png", r.output)
                self.assertIn("a.jpg", r.output)
            self.assertEqual([n for n in os.listdir(image_dir) if n.endswith(".txt")], [])  # c.txt neither: nothing half-done
            out_json = os.path.join(tmp, "captions.json")
            r = runner.invoke(cli, ["export", project_dir, "-o", out_json], catch_exceptions=False)
            self.assertEqual(r.exit_code, 0, r.output)
            with open(out_json) as f:
                self.assertEqual(sorted(os.path.basename(k) for k in json.load(f)), ["a.jpg", "a.png", "c.png"])

    def test_interrupted_update_resumes_and_export_matches_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = os.path.realpath(tmp)
            model_dir, image_dir, project_dir = (os.path.join(tmp, name) for name in ("model", "img", "project"))
            os.makedirs(model_dir)
            os.makedirs(image_dir)
            _write_tiny_checkpoint(model_dir)
            for i in range(5):
                PIL.Image.new("RGB", (40 + i, 30), (40 * i, 0, 0)).save(os.path.join(image_dir, f"{i}.png"))
            project = Project(project_dir, create=True)
            project.import_images([image_dir])
            project.close()
            db = os.path.join(project_dir, "tags.sqlite")
            model = ["--model", model_dir, "--device", "cpu", "-b", "2", "-j", "1"]
            update = ["update", project_dir, "--score-floor", "0"] + model
            runner = CliRunner()

            real_store = TagDB.store
            calls = []

            def store_then_interrupt(self, rows, vocab):
                if calls:
                    raise KeyboardInterrupt
                calls.append(1)
                real_store(self, rows, vocab)

            with mock.patch.object(TagDB, "store", store_then_interrupt):
                r = runner.invoke(cli, update)
            self.assertEqual(r.exit_code, 130, r.output)
            self.assertEqual(sqlite3.connect(db).execute("SELECT COUNT(*) FROM images").fetchone()[0], 2)  # first batch only

            with mock.patch.object(cli_mod, "run_pipeline", wraps=cli_mod.run_pipeline) as pipe:
                r = runner.invoke(cli, update, catch_exceptions=False)
                self.assertEqual(r.exit_code, 0, r.output)
                self.assertEqual(len(pipe.call_args.args[1]), 3)  # resumed: only the three missing images
            self.assertEqual(sqlite3.connect(db).execute("SELECT COUNT(*) FROM images").fetchone()[0], 5)

            # nothing changed: no model load at all
            with mock.patch.object(cli_mod, "Tagger", side_effect=AssertionError("loaded")):
                r = runner.invoke(cli, update, catch_exceptions=False)
            self.assertEqual(r.exit_code, 0, r.output)

            # a different floor is a different binding, and caption thresholds below it are refused
            r = runner.invoke(cli, ["update", project_dir, "--score-floor", "0.5", "-f"] + model, catch_exceptions=False)
            self.assertEqual(r.exit_code, 0, r.output)
            r = runner.invoke(cli, ["configure", project_dir, "-t", "0.1"])
            self.assertNotEqual(r.exit_code, 0)
            self.assertIn("0.5", r.output)
            r = runner.invoke(cli, ["update", project_dir, "--score-floor", "0", "-f"] + model, catch_exceptions=False)
            self.assertEqual(r.exit_code, 0, r.output)

            # the project's captions reproduce run's (fp32 on CPU, same batches)
            for style in ("anima", "sdxl"):
                run_out, exp_out = os.path.join(tmp, f"run_{style}.json"), os.path.join(tmp, f"exp_{style}.json")
                caption = ["--style", style, "-t", "0.3", "--artist-threshold", "0.3"]
                runner.invoke(cli, ["run", image_dir, "-o", run_out] + model + caption, catch_exceptions=False)
                r = runner.invoke(cli, ["configure", project_dir, "--preview", "0"] + caption, catch_exceptions=False)
                self.assertEqual(r.exit_code, 0, r.output)
                r = runner.invoke(cli, ["export", project_dir, "-o", exp_out], catch_exceptions=False)
                self.assertEqual(r.exit_code, 0, r.output)
                with open(run_out) as a, open(exp_out) as b:
                    self.assertEqual(
                        {k: v["tags"] for k, v in json.load(a).items()}, {k: v["tags"] for k, v in json.load(b).items()}
                    )

            # caption files: one made outside the project is left alone unless --force; the export's own are replaced
            with open(os.path.join(image_dir, "0.txt"), "w") as f:
                f.write("hand made\n")
            r = runner.invoke(cli, ["export", project_dir], catch_exceptions=False)
            self.assertIn("0.txt", r.output)
            with open(os.path.join(image_dir, "0.txt")) as f:
                self.assertEqual(f.read(), "hand made\n")
            with open(os.path.join(image_dir, "1.txt")) as f:
                sdxl = f.read()
            runner.invoke(cli, ["configure", project_dir, "--style", "anima", "--preview", "0"], catch_exceptions=False)
            runner.invoke(cli, ["export", project_dir], catch_exceptions=False)
            with open(os.path.join(image_dir, "1.txt")) as f:
                self.assertNotEqual(f.read(), sdxl)
            with open(os.path.join(image_dir, "0.txt")) as f:
                self.assertEqual(f.read(), "hand made\n")
            runner.invoke(cli, ["export", project_dir, "--force"], catch_exceptions=False)
            with open(os.path.join(image_dir, "0.txt")) as f:
                self.assertNotEqual(f.read(), "hand made\n")
            self.assertEqual([n for n in os.listdir(image_dir) if "partial" in n], [])

            # a changed image keeps its old scores, with a warning, until update re-tags it alone
            os.utime(os.path.join(image_dir, "1.png"), (1_000, 1_000))
            project = Project(project_dir)
            project.sync()
            project.close()
            with self.assertLogs("picurate.tagger.cli", level="WARNING") as logs:
                runner.invoke(cli, ["export", project_dir], catch_exceptions=False)
            self.assertTrue(any("1.png" in m for m in logs.output))
            with mock.patch.object(cli_mod, "run_pipeline", wraps=cli_mod.run_pipeline) as pipe:
                runner.invoke(cli, update, catch_exceptions=False)
                self.assertEqual([i.path for i in pipe.call_args.args[1]], ["1.png"])


class CombineTests(unittest.TestCase):
    def test_modes(self):
        tags = Generated(["1girl", "long hair", "smile"], 0.0)
        self.assertEqual(combine("Long_Hair, red eyes\n", tags, "skip", ", "), ("Long_Hair, red eyes\n", "imported"))
        self.assertEqual(combine("Long_Hair, red eyes\n", tags, "overwrite", ", "), ("1girl, long hair, smile", "tags"))
        self.assertEqual(
            combine("Long_Hair, red eyes\n", tags, "append", ", "), ("Long_Hair, red eyes, 1girl, long hair, smile", "combined")
        )
        self.assertEqual(combine("Long_Hair, red eyes\n", tags, "merge", ", "), ("Long_Hair, red eyes, 1girl, smile", "combined"))
        self.assertEqual(combine(None, tags, "skip", ", "), ("1girl, long hair, smile", "tags"))
        self.assertEqual(combine("keep", None, "overwrite", ", "), ("keep", "imported"))
        self.assertEqual(combine("1girl, smile, long hair", tags, "append", ", "), ("1girl, smile, long hair", "imported"))


class RemoteDaemonAndConfigTests(unittest.TestCase):
    def test_tqdm_handler_writes_to_stderr_not_stdout(self):
        import io
        import logging

        from picurate.common.log import TqdmHandler

        out_buf, err_buf = io.StringIO(), io.StringIO()
        handler = TqdmHandler()
        rec = logging.LogRecord("test", logging.INFO, __file__, 1, "hello stderr", (), None)
        with mock.patch("sys.stdout", out_buf), mock.patch("sys.stderr", err_buf):
            handler.emit(rec)
        self.assertEqual(out_buf.getvalue(), "")
        self.assertIn("hello stderr", err_buf.getvalue())

    def test_config_clamps_tagger_batch_size_and_settings_preserves_unmodified_values(self):
        from picurate.common.config import (
            load_global_config,
            resolve_siglip_backend,
            resolve_tagger_backend,
            set_backend_config,
        )

        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = os.path.join(tmp, "config.toml")
            with mock.patch.dict(os.environ, {"PICURATE_CONFIG": cfg_file}):
                set_backend_config("batch_size", 128)
                set_backend_config("siglip_seq_len", 8192)
                self.assertEqual(resolve_siglip_backend().batch_size, 128)
                with self.assertLogs("picurate.common.config", level="WARNING") as logs:
                    tag_cfg = resolve_tagger_backend()
                self.assertEqual(tag_cfg.batch_size, 64)
                self.assertTrue(any("clamping to 64" in m for m in logs.output))

                try:
                    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
                    from PySide6.QtWidgets import QApplication
                except ImportError:
                    return
                from picurate.gui.settings import SettingsDialog

                _app = QApplication.instance() or QApplication([])
                # Save without an edit writes nothing: a hand-written file keeps its comment and the path as written
                text = (
                    "# my settings\n[backend]\nbatch_size = 128  # for dedupe\nsiglip_seq_len = 8192\n"
                    'tagger_model_dir = "~/models/tagger"\n'
                )
                Path(cfg_file).write_text(text)
                SettingsDialog(project=None)._save()
                self.assertEqual(Path(cfg_file).read_text(), text)
                # one edited field: the others keep their values, values above the form's usual range included
                dlg = SettingsDialog(project=None)
                dlg.device_edit.setText("cpu")
                dlg._save()
                self.assertEqual(
                    load_global_config()["backend"],
                    {"batch_size": 128, "siglip_seq_len": 8192, "tagger_model_dir": "~/models/tagger", "device": "cpu"},
                )
                # the path is expanded where it is used, not where it is stored
                os.environ.pop("PICURATE_NATIVE_ENDPOINT", None)
                self.assertEqual(resolve_tagger_backend(batch_size=4).native_model_dir, os.path.expanduser("~/models/tagger"))

    def test_client_retries_only_what_another_attempt_can_fix(self):
        import http.client

        from picurate.common.native_client import NativeDaemonClient, NativeDaemonError

        class Response:
            def __init__(self, status: int, body: bytes, headers: dict[str, str]):
                self.status, self.body, self.headers = status, body, headers

            def read(self) -> bytes:
                return self.body

            def getheader(self, name: str, default=None):
                return self.headers.get(name, default)

        class ScriptedConnection:
            """Each request gets the next outcome: an exception to raise instead of a response, or a response."""

            sock = object()  # counts as connected
            timeout = 10.0

            def __init__(self, outcomes):
                self.outcomes = list(outcomes)
                self.sent = 0

            def request(self, *_args, **_kwargs):
                self.sent += 1

            def getresponse(self):
                outcome = self.outcomes.pop(0)
                if isinstance(outcome, BaseException):
                    raise outcome
                return outcome

            def close(self):
                pass

        ok = Response(200, b'{"data":[]}', {})

        def error(status: int, code: str, **headers: str) -> Response:
            return Response(status, json.dumps({"error": {"message": code, "code": code}}).encode(), headers)

        def attempt(outcomes, *, samples: int = 1):
            """One request after a first success (the daemon is known to be reachable). Returns the result or the
            error, the waits between attempts and how often the request was sent."""
            client = NativeDaemonClient("http://127.0.0.1:9", timeout=10.0, max_retries=5, max_retry_duration=60.0)
            conn = ScriptedConnection([ok, *outcomes])
            waits: list[float] = []
            with (
                mock.patch.object(client, "_get_connection", return_value=conn),
                mock.patch.object(client._cancelled, "wait", side_effect=lambda seconds: waits.append(seconds) or False),
                self.assertNoLogs("picurate.common.native_client", level="ERROR"),
            ):
                client._request_json("GET", "/v1/models")
                try:
                    result = client._request_json("POST", "/v1/tag", {}, n_samples=samples, retry_timeouts=samples == 1)
                except NativeDaemonError as exc:
                    result = exc
            return result, waits, conn.sent - 1

        retried = {
            "upload timeout": error(408, "upload_timeout"),
            "queue full": error(429, "queue_full", **{"Retry-After": "7"}),
            "draining": error(503, "server_draining"),
            "daemon timeout of one sample": error(504, "request_timeout"),
            "client timeout of one sample": TimeoutError("timed out"),
            "connection closed before the response": http.client.RemoteDisconnected("closed"),
            "connection closed inside the response": http.client.IncompleteRead(b"{", 99),
            "connection reset": ConnectionResetError("reset"),
        }
        for name, failure in retried.items():
            with self.subTest(name):
                result, waits, sent = attempt([failure, ok])
                self.assertEqual((result, sent), ({"data": []}, 2))
        # upload timeout retries for multi-sample requests too
        result_408_batch, _, sent_408_batch = attempt([error(408, "upload_timeout"), ok], samples=4)
        self.assertEqual((result_408_batch, sent_408_batch), ({"data": []}, 2))
        # the daemon's own Retry-After counts, not the short default wait for a full queue
        self.assertGreaterEqual(attempt([retried["queue full"], ok])[1][0], 7.0)

        # not retried: an error of the request itself, and a timeout of several samples (the caller splits those)
        for name, failure, samples in (
            ("bad request", error(400, "invalid_request_error"), 1),
            ("server error", error(500, "internal_error"), 1),
            ("daemon timeout of a batch", error(504, "request_timeout"), 4),
            ("client timeout of a batch", TimeoutError("timed out"), 4),
        ):
            with self.subTest(name):
                result, waits, sent = attempt([failure, ok], samples=samples)
                self.assertIsInstance(result, NativeDaemonError)
                self.assertEqual((sent, waits), (1, []))

        # the retries end: the error of the last attempt is reported
        result, waits, sent = attempt([error(503, "server_draining")] * 9)
        self.assertEqual((getattr(result, "status", None), sent), (503, 6))  # the first attempt and max_retries more

    def test_timed_out_batch_is_split_in_order_and_its_size_is_not_sent_again(self):
        import base64

        from picurate.common.native_client import NativeDaemonClient, NativeDaemonError

        client = NativeDaemonClient("http://127.0.0.1:9", max_request_samples=64)
        sizes: list[int] = []

        def daemon(_method, _route, payload, *, n_samples, retry_timeouts):
            """Times out on more than two samples. Answers with the items in reverse, each with its ``index``; the
            first probability is the one byte of the sample, so a result names the sample it belongs to."""
            samples = [base64.b64decode(url.split(",", 1)[1])[0] for url in payload["input"]]
            sizes.append(len(samples))
            self.assertEqual((n_samples, retry_timeouts), (len(samples), len(samples) == 1))
            if len(samples) > 2:
                raise NativeDaemonError("request timed out", status=504, code="request_timeout")
            data = [
                {"index": i, "probs_base64": base64.b64encode(np.array([value, 0], "<f4").tobytes()).decode()}
                for i, value in enumerate(samples)
            ]
            return {"data": data[::-1]}

        with (
            mock.patch.object(client, "_request_json", side_effect=daemon),
            self.assertLogs("picurate.common.native_client", level="WARNING"),
        ):
            probs, _ = client.tag_image_bytes([(bytes([i]), "image/png") for i in range(29)])
            self.assertEqual(probs[:, 0].tolist(), list(range(29)))
            # 29 timed out: at most 14 from then on, and so on down to 1. No size above the cap in force is sent, so
            # each size that timed out was sent once.
            self.assertEqual([n for n in sizes if n > 2], [29, 14, 7, 3])
            self.assertEqual(sizes[4:], [1] * 29)
            # the next batch starts at the learned size
            sizes.clear()
            probs, _ = client.tag_image_bytes([(bytes([i]), "image/png") for i in range(5)])
            self.assertEqual((sizes, probs[:, 0].tolist()), ([1] * 5, list(range(5))))


class _FakeTaggerDaemon:
    """An in-process stand-in for ``picurate-cpu serve --tagger-dir``. An image filled with the colour ``(8 * k, 0, 0)``
    scores the general tag ``img<k>``, so a caption or a database row tells which image the daemon was given.

    * more than two images in one request: HTTP 504, as a daemon that is too slow for the batch;
    * an image sent as WebP or one that does not decode: HTTP 400 for the whole request;
    * ``drop``: image numbers whose first two requests end without a response (a daemon that restarts);
    * ``fail``: image numbers whose requests get HTTP 500.

    ``requests`` lists ``(image numbers, status)``; a number is None for an image that did not decode.
    """

    GENERAL = 32
    TAGS = [f"img{i}" for i in range(GENERAL)] + ["chr0", "cpy0", "art0", "met0", "rating:g", "rating:s", "rating:q", "rating:e"]
    VOCABULARY = {
        "tags": TAGS,
        "tags_split": [["general", GENERAL], ["character", 1], ["copyright", 1], ["style", 1], ["meta", 1], ["rating", 4]],
        "category_best_threshold": {},
    }

    def __init__(self):
        import base64
        import io
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        daemon = self
        self.requests: list[tuple[list[int | None], int]] = []
        self.drop: dict[int, int] = {}
        self.fail: set[int] = set()
        self.lock = threading.Lock()

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _format, *_args):
                pass

            def answer(self, status: int, obj: dict) -> None:
                raw = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/v1/models":
                    model = {"id": "pixai-tagger-v1.0", "precision": "fp32", "dtype_name": "native-fp32"}
                    model.update(bound_database_model_id="fake@1", image_size=56, num_classes=len(daemon.TAGS))
                    self.answer(200, {"data": [model]})
                else:
                    self.answer(200, daemon.VOCABULARY)

            def do_POST(self):
                inputs = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["input"]
                numbers: list[int | None] = []
                sizes = []
                for url in inputs:
                    head, _, data = url.partition(",")
                    try:
                        if "image/webp" in head:
                            raise ValueError("no WebP decoder")
                        with PIL.Image.open(io.BytesIO(base64.b64decode(data))) as im:
                            numbers.append(im.convert("RGB").getpixel((0, 0))[0] // 8)
                            sizes.append(im.size)
                    except Exception:  # noqa: BLE001 - any undecodable input
                        numbers.append(None)
                with daemon.lock:
                    dropped = [k for k in numbers if daemon.drop.get(k, 0) > 0]
                    for k in dropped:
                        daemon.drop[k] -= 1
                    status = 504 if len(inputs) > 2 else 500 if daemon.fail & set(numbers) else 400 if None in numbers else 200
                    daemon.requests.append((numbers, 0 if dropped else status))
                if dropped:
                    self.close_connection = True
                    return
                if status != 200:
                    code = {504: "request_timeout", 500: "internal_error", 400: "invalid_request_error"}[status]
                    self.answer(status, {"error": {"message": code, "code": code}})
                    return
                results = []
                for index, (k, (width, height)) in enumerate(zip(numbers, sizes)):
                    probs = np.zeros(len(daemon.TAGS), "<f4")
                    probs[k] = 0.9
                    probs[daemon.GENERAL + 4] = 0.8
                    item = {"index": index, "width": width, "height": height, "format": "PNG"}
                    results.append({**item, "probs_base64": base64.b64encode(probs.tobytes()).decode()})
                self.answer(200, {"data": results[::-1]})  # any order is allowed: ``index`` names the input

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.endpoint = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "_FakeTaggerDaemon":
        self.thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.server.shutdown()
        self.server.server_close()

    def answered(self, start: int = 0) -> set[int]:
        """The images that got scores in the requests from index ``start`` on."""
        return {k for numbers, status in self.requests[start:] if status == 200 for k in numbers}

    @staticmethod
    def write_image(path: str, number: int, **save) -> None:
        PIL.Image.new("RGB", (48, 32), (8 * number, 0, 0)).save(path, **save)


class RemoteTaggerTests(unittest.TestCase):
    def test_run_gives_each_file_its_own_caption_and_resumes_after_a_daemon_error(self):
        files = {  # relative path -> image number; equal names in two folders, and formats that need the fallbacks
            "a/x.png": 1,
            "a/y.png": 2,
            "a/z.webp": 3,  # the daemon rejects it: sent again alone, then decoded here and sent as a bitmap
            "b/w.tiff": 4,  # never sent as TIFF: decoded here first
            "b/x.png": 5,
            "b/y.png": 6,
            "b/z.png": 7,
            "c/x.png": 8,
            "c/y.png": 9,
            "c/z.png": 10,
        }
        with tempfile.TemporaryDirectory() as tmp, _FakeTaggerDaemon() as daemon:
            for name, number in files.items():
                os.makedirs(os.path.dirname(os.path.join(tmp, name)), exist_ok=True)
                daemon.write_image(os.path.join(tmp, name), number, **({"lossless": True} if name.endswith(".webp") else {}))
            with open(os.path.join(tmp, "a", "bad.jpg"), "wb") as f:
                f.write(b"\xff\xd8not-a-valid-jpeg")
            run = ["run", tmp, "-r", "--native-endpoint", daemon.endpoint, "-b", "4", "--existing", "skip"]
            runner = CliRunner()

            def captioned() -> dict[str, list[str]]:
                found = {}
                for name in files:
                    path = Path(tmp, name).with_suffix(".txt")
                    if path.exists():
                        found[name] = [e for e in path.read_text(encoding="utf-8").strip().split(", ") if e.startswith("img")]
                return found

            # the daemon fails on one image: the command stops with the error and the way to resume, not a traceback
            daemon.fail = {9}
            daemon.drop = {6: 2}
            res = runner.invoke(cli, run)
            self.assertEqual(res.exit_code, 1, res.output)
            self.assertIsInstance(res.exception, SystemExit, res.output)
            self.assertIn("--existing skip to resume", res.output)
            first = captioned()
            self.assertNotIn("c/y.png", first)
            self.assertEqual(first, {name: [f"img{files[name]}"] for name in first})

            # the second run tags what is left, and nothing twice
            daemon.fail = set()
            mark = len(daemon.requests)
            res = runner.invoke(cli, run, catch_exceptions=False)
            self.assertEqual(res.exit_code, 0, res.output)
            self.assertEqual(captioned(), {name: [f"img{number}"] for name, number in files.items()})
            self.assertFalse(Path(tmp, "a", "bad.txt").exists())
            self.assertEqual(daemon.answered(mark), {files[name] for name in files if name not in first})
            # the checks above are about batches: some request held two images and was answered
            self.assertTrue(any(status == 200 and len(numbers) == 2 for numbers, status in daemon.requests), daemon.requests)

            # a daemon error for an image that was decoded here ends the run too: the image is not skipped as unreadable
            os.remove(os.path.join(tmp, "a", "z.txt"))
            daemon.fail = {files["a/z.webp"]}
            res = runner.invoke(cli, run)
            self.assertEqual(res.exit_code, 1, res.output)
            self.assertFalse(Path(tmp, "a", "z.txt").exists())
            daemon.fail = set()
            self.assertEqual(runner.invoke(cli, run, catch_exceptions=False).exit_code, 0)
            self.assertEqual(captioned()["a/z.webp"], ["img3"])

    def test_update_stores_each_image_under_its_own_item_and_resumes_after_a_daemon_error(self):
        with tempfile.TemporaryDirectory() as tmp, _FakeTaggerDaemon() as daemon:
            tmp = os.path.realpath(tmp)
            image_dir, project_dir = os.path.join(tmp, "img"), os.path.join(tmp, "project")
            os.makedirs(image_dir)
            numbers = {f"{n}.png": n for n in range(1, 8)}
            for name, number in numbers.items():
                daemon.write_image(os.path.join(image_dir, name), number)
            project = Project(project_dir, create=True)
            project.import_images([image_dir])
            items = {row["path"]: item for item, row in project.items.items()}
            project.close()
            update = ["update", project_dir, "--native-endpoint", daemon.endpoint, "-b", "2"]
            runner = CliRunner()

            def stored() -> dict[bytes, list[int]]:
                """item -> the general tags stored for it."""
                with TagDB(os.path.join(project_dir, "tags.sqlite"), readonly=True) as db:
                    rows = {item: [] for item in db.load_index()}
                    for k in numbers.values():
                        for item, _ in db.tag_scores(k):
                            rows[item].append(k)
                    return rows

            daemon.fail = {6}
            res = runner.invoke(cli, update)
            self.assertEqual(res.exit_code, 1, res.output)
            self.assertIsInstance(res.exception, SystemExit, res.output)
            self.assertIn("run 'picurate tag update' again to resume", res.output)
            first = stored()
            self.assertNotIn(items["6.png"], first)

            daemon.fail = set()
            mark = len(daemon.requests)
            res = runner.invoke(cli, update, catch_exceptions=False)
            self.assertEqual(res.exit_code, 0, res.output)
            self.assertEqual(stored(), {items[name]: [number] for name, number in numbers.items()})
            self.assertEqual(daemon.answered(mark), {number for name, number in numbers.items() if items[name] not in first})


if __name__ == "__main__":
    unittest.main()
