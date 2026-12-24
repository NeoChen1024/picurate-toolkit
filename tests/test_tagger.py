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


class CliTests(unittest.TestCase):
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

            # CaptionWriter.write independently enforces suffix and protected-path guards (`PG-01`)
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

            # Same-stem collision in one folder (`a.png` + `a.jpg`) is refused for sidecars, allowed with -o (`PG-06`)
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

            # Legacy TagDB missing decode_policy is refused by both bind() and readonly=True until reset (`PG-04`)
            legacy_path = os.path.join(tmp, "legacy_tag.sqlite")
            with TagDB(legacy_path) as db:
                db.bind(Binding("m@1", "fp16", 0.3), vocab)
                db.store([(rec, SCENE)], vocab)
                db.conn.execute("DELETE FROM meta WHERE key = 'decode_policy'")
                db.conn.commit()
            with self.assertRaises(TagDBMismatchError):
                TagDB(legacy_path, readonly=True)
            with TagDB(legacy_path) as db:
                with self.assertRaises(TagDBMismatchError):
                    db.bind(Binding("m@1", "fp16", 0.3), vocab)
                db.bind(Binding("m@1", "fp16", 0.3), vocab, reset_on_mismatch=True)
                self.assertEqual(db.get_meta("decode_policy"), "rgb8-exif-white255-v1")
                self.assertEqual(len(db), 0)


class UpdateExportTests(unittest.TestCase):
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

                    from picurate.gui.settings import SettingsDialog

                    _app = QApplication.instance() or QApplication([])
                    dlg = SettingsDialog(project=None)
                    dlg._save()
                    saved = load_global_config()["backend"]
                    self.assertEqual(saved["batch_size"], 128)
                    self.assertEqual(saved["siglip_seq_len"], 8192)
                    dlg.close()
                except ImportError:
                    pass

    def test_retry_after_honors_values_above_one_second(self):
        from picurate.common.native_client import NativeDaemonClient

        slept: list[float] = []
        calls = {"n": 0}

        class FakeResp:
            def __init__(self, status: int, body: bytes, headers: dict[str, str]):
                self.status = status
                self._body = body
                self._headers = headers

            def read(self) -> bytes:
                return self._body

            def getheader(self, name: str, default=None):
                return self._headers.get(name, default)

        class FakeConn:
            sock = None
            timeout = 10.0

            def request(self, *_args, **_kwargs):
                pass

            def getresponse(self):
                calls["n"] += 1
                if calls["n"] == 1:
                    return FakeResp(429, b'{"error":{"message":"busy","code":"queue_full"}}', {"Retry-After": "7"})
                return FakeResp(200, b'{"data":[]}', {})

            def close(self):
                pass

        client = NativeDaemonClient("http://127.0.0.1:9999", timeout=10.0, max_retries=3, max_retry_duration=30.0)
        with (
            mock.patch.object(client, "_get_connection", return_value=FakeConn()),
            mock.patch("picurate.common.native_client.time.sleep", side_effect=slept.append),
        ):
            res = client._request_json("GET", "/v1/models")
        self.assertEqual(res, {"data": []})
        self.assertTrue(slept and slept[0] >= 7.0, slept)

    def test_remote_tagger_daemon_split_retry_fallback_and_file_mapping(self):
        import base64
        import io
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        state = {
            "batch_sizes": [],
            "single_timeout_injected": False,
            "disconnect_injected": False,
            "lock": threading.Lock(),
        }

        class FakeTaggerHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _fmt, *_args):
                pass

            def _send_json(self, status: int, obj: dict, extra_headers: dict[str, str] | None = None):
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/v1/models":
                    self._send_json(
                        200,
                        {
                            "data": [
                                {
                                    "id": "pixai-tagger-v1.0",
                                    "precision": "w8a8",
                                    "dtype_name": "native-w8a8",
                                    "image_size": 56,
                                    "num_classes": len(TAGS),
                                    "max_body_bytes": 64 * 1024 * 1024,
                                    "max_samples_per_request": 64,
                                    "max_queued_bytes": 64 * 1024 * 1024,
                                    "max_image_pixels": 64_000_000,
                                    "max_queue_depth": 64,
                                }
                            ]
                        },
                    )
                elif self.path == "/v1/tagger/vocabulary":
                    self._send_json(200, CONFIG)
                else:
                    self._send_json(404, {"error": {"message": "not found"}})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                inputs = body["input"]
                with state["lock"]:
                    state["batch_sizes"].append(len(inputs))
                    # 1) Force timeout split when batch > 2
                    if len(inputs) > 2:
                        self._send_json(504, {"error": {"message": "timed out", "code": "request_timeout"}})
                        return
                    # 2) Inject one transient post-connect disconnect and one single-sample 504
                    if len(inputs) == 1 and not state["single_timeout_injected"]:
                        state["single_timeout_injected"] = True
                        self._send_json(504, {"error": {"message": "busy", "code": "request_timeout"}})
                        return
                    if len(inputs) == 2 and not state["disconnect_injected"]:
                        state["disconnect_injected"] = True
                        self.close_connection = True
                        return

                results = []
                for idx, data_url in enumerate(inputs):
                    b64 = data_url.split(",", 1)[1]
                    raw = base64.b64decode(b64)
                    try:
                        with PIL.Image.open(io.BytesIO(raw)) as im:
                            rgb = im.convert("RGB")
                            w, h = rgb.size
                            fmt = (im.format or "PNG").upper()
                            mean = np.asarray(rgb, dtype=np.float32).mean(axis=(0, 1))
                    except Exception:
                        self._send_json(400, {"error": {"message": "bad image", "code": "invalid_image"}})
                        return
                    # Map dominant RGB color to distinct verifiable tags
                    if mean[0] > 180 and mean[1] < 80 and mean[2] < 80:
                        probs = _probs(**{"1girl": 0.95}, rating__g=0.9)
                    elif mean[2] > 180 and mean[0] < 80 and mean[1] < 80:
                        probs = _probs(**{"2boys": 0.95}, rating__g=0.9)
                    elif mean[1] > 180 and mean[0] < 80 and mean[2] < 80:
                        probs = _probs(smile=0.95, rating__g=0.9)
                    else:
                        probs = _probs(solo=0.95, rating__g=0.9)
                    results.append(
                        {
                            "index": idx,
                            "width": w,
                            "height": h,
                            "format": fmt,
                            "probs_base64": base64.b64encode(probs.astype("<f4").tobytes()).decode("ascii"),
                        }
                    )
                self._send_json(200, {"data": results})

        server = ThreadingHTTPServer(("127.0.0.1", 0), FakeTaggerHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                os.makedirs(os.path.join(tmp, "sub1"))
                os.makedirs(os.path.join(tmp, "sub2"))
                # Distinct colors across subdirs with identical basename + corrupt file + TIFF needing PIL fallback
                PIL.Image.new("RGB", (64, 64), (240, 10, 10)).save(os.path.join(tmp, "sub1", "dup.png"))  # -> 1girl
                PIL.Image.new("RGB", (64, 64), (10, 10, 240)).save(os.path.join(tmp, "sub2", "dup.png"))  # -> 2boys
                PIL.Image.new("RGB", (64, 64), (10, 240, 10)).save(
                    os.path.join(tmp, "sub1", "green.tiff"), format="TIFF"
                )  # -> smile
                PIL.Image.new("RGB", (64, 64), (200, 200, 200)).save(os.path.join(tmp, "sub2", "grey.png"))  # -> solo
                with open(os.path.join(tmp, "sub1", "corrupt.jpg"), "wb") as f:
                    f.write(b"\xff\xd8not-a-valid-jpeg")

                runner = CliRunner()
                res = runner.invoke(
                    cli,
                    [
                        "run",
                        tmp,
                        "-r",
                        "--native-endpoint",
                        f"http://127.0.0.1:{port}",
                        "-b",
                        "4",
                        "--style",
                        "anima",
                        "--threshold",
                        "0.5",
                        "--no-artist",
                    ],
                    catch_exceptions=False,
                )
                self.assertEqual(res.exit_code, 0, res.output)
                # Exact file-to-caption mapping preserved across same basenames, corrupt file, and TIFF fallback
                self.assertIn("1girl", Path(tmp, "sub1", "dup.txt").read_text(encoding="utf-8"))
                self.assertNotIn("2boys", Path(tmp, "sub1", "dup.txt").read_text(encoding="utf-8"))
                self.assertIn("2boys", Path(tmp, "sub2", "dup.txt").read_text(encoding="utf-8"))
                self.assertNotIn("1girl", Path(tmp, "sub2", "dup.txt").read_text(encoding="utf-8"))
                self.assertIn("smile", Path(tmp, "sub1", "green.txt").read_text(encoding="utf-8"))
                self.assertIn("solo", Path(tmp, "sub2", "grey.txt").read_text(encoding="utf-8"))
                self.assertFalse(Path(tmp, "sub1", "corrupt.txt").exists())
                # Adaptive cap learned after first 4->2 split: at most one batch of size 4 was ever attempted
                self.assertEqual(sum(1 for n in state["batch_sizes"] if n > 2), 1, state["batch_sizes"])
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
