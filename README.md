# picurate-toolkit

My own toolkit for image collections so large that `ls` in the directory takes more than 5 seconds, born from
dissatisfaction with off-the-shelf solutions (most of them are either slow or not suitable for my own image
directories). It started as a small CLIP-based deduplicator (`clip-image-deduper`) and grew into the rest of my
dataset pipeline.

Batch processing on the command line first; a GUI where a human actually has to look. Everything sits under one
`picurate` CLI (`picurate <group> <command>`) and one dark-themed desktop workspace (`picurate gui`), with the
standalone Rust engine (`picurate-cpu`) alongside it.

![picurate GUI (Culling workspace)](docs/images/gui-culling.png)

## What's in here

* `picurate project` ([docs](docs/project.md)): create a dataset project, import image/caption pairs, sync changes,
  inspect status, roll back, or trash excluded files.
* `picurate dedupe` ([docs](docs/dedupe.md)): find duplicates by SigLIP2 similarity, confirm them pixel by pixel, and
  exclude the extra copies.
* `picurate tag` ([docs](docs/tagger.md)): Danbooru-tag captions with PixAI Tagger v1.0, in Anima or sd-scripts (SDXL)
  layout.
* `picurate gui` ([curation](docs/curate.md), [dataset editor](docs/dataset-editor.md)): unified PySide6 desktop
  workspace with five views in one window: **Overview** (project status, sources, and background runners for Sync,
  Dedupe, Calibrate, Tag Update, Trash/GC and Rollback), **Duplicates**, **Culling** (browser-first contact sheet
  with metadata filters, `NOT` criteria, live score histogram, and instant `R`/`K`/`U`/`Ctrl+Z` triage), **Tagging**
  (live caption preview), and **Editor** (captions with Danbooru/e621 completion, crops, and watermark removal).
* `picurate config`: shared two-layer inference backend defaults (`~/.config/picurate/config.toml` plus per-project
  overrides in `project.json`), used automatically by both CLI and GUI.
* `picurate-cpu` ([docs](native/README.md)): standalone Rust x86-64 CPU inference engine and HTTP/UDS server (`AVX2` /
  `AVX-VNNI` / `AVX512`, FP32 and W8A8 INT8) for EmbeddingGemma 2, SigLIP2 NaFlex and PixAI Tagger, plus the optional
  `picurate_native` Python extension.

## Installation

Requirements for the Python tools: Python 3.11+, enough RAM/VRAM for your collection, and a working PyTorch install
(CUDA strongly recommended if you run models in PyTorch). Models download from Hugging Face on first use (~1.6 GiB for
SigLIP2, ~1.9 GiB for the tagger).

Git clone, `uv pip install`... you know the drill. I recommend `uv` to manage the venv (it is going to take quite a
bit of disk space because of PyTorch):

```shell
git clone https://github.com/NeoChen1024/picurate-toolkit
cd picurate-toolkit
uv venv && source .venv/bin/activate
uv pip install -e '.[gui]'
```

Plain `python -m venv .venv` + `pip install -e .` works too; leave out `[gui]` if you only want the CLI tools, or
use `'.[all]'` to pull in every optional runtime extra (`gui`, `repair`, `training`, and `golden` for
`native/tools/`). `[training]` installs the extra dependencies for the CLIP fine-tuning scripts under
`src/clip_training` ([notes](docs/training-clip.md)), and `[repair]` is for the editor's Hi-SAM / LaMa watermark
repair.

If you want the native Rust image prefetcher, fast CPU similarity kernels, or in-process zero-PyTorch CPU inference
inside the Python tools, build the companion wheel into the same `.venv`:

```shell
maturin develop --release --manifest-path native/Cargo.toml
```

If you only want the standalone CPU server or benchmark binary without Python or PyTorch at all, download a static
Linux release tarball or `cargo build --release --bin picurate-cpu` inside `native/` (see
[native/README.md](native/README.md)).

## Quickstart

### Deduplication and culling

Everything works on a project (a library is just a project over your image folders):

```shell
picurate project init library
picurate project import library -r ~/pictures
picurate project status library
picurate dedupe run library -k highest-quality
```

A few things I want from anything touching my own pictures:

* Nothing is ever deleted. Extra copies are only marked excluded in the project; `picurate project gc --trash-excluded`
  moves them to trash when you are sure, and `rollback` puts them back.
* The default distance threshold (`0.1`) is deliberately conservative: it catches re-encodes, not lossy edits or heavy
  downscales. `picurate dedupe calibrate` shows where variants land on your collection.
* Every automatic match passes a pixel check first, so a signed, cropped or revised copy is never excluded without a
  human, no matter how close its embedding is.
* Keeping rules (`largest`, `highest-quality`, `newest`, or custom TOML) decide which copy survives.

For borderline cases, match with a looser review threshold and decide in the GUI, or check incoming downloads against
an existing library before importing them:

```shell
picurate dedupe run library --review-threshold 1.5
picurate gui library --workspace duplicates
picurate dedupe import -i incoming library --trash-dir trash
```

### Tagging

```shell
picurate tag run dataset --style anima --prefix "masterpiece, best quality"
picurate tag update library                                      # scores into tags.sqlite, resumable
picurate tag configure library --style sdxl --combine merge      # render captions from scores, no GPU
picurate tag export library                                      # write .txt next to images
```

Uses [pixai-tagger-v1.0](https://huggingface.co/pixai-labs/pixai-tagger-v1.0), reimplemented cleanly without
`trust_remote_code`. `update` commits per batch and skips images whose mtime already matches, so you can Ctrl-C at
any time and pick up where it stopped, which is the thing I missed most in kohya's tagging script.

### Desktop workspace (`picurate gui`)

If you prefer clicking over remembering subcommands, open the project in the unified GUI (or run `picurate gui`
without arguments to pick from recent projects):

```shell
picurate gui library                          # opens Overview; switch workspaces on the left rail
picurate gui library --workspace culling      # jump straight to browser-first Culling
picurate gui my-dataset --workspace editor    # jump straight to Dataset Editor
```

From **Overview**, you can trigger Import, Sync, Dedupe, Dedupe-Import, Calibrate, Tag Update, Trash/GC (with dry-run
preview) and Rollback as non-blocking background jobs with a live log drawer and safe `SIGINT` cancel. Source images
are only referenced, never edited in place; captions, crops and watermark masks live in the project and render out
cleanly on export.

### Native CPU engine (`picurate-cpu`)

PyTorch is heavy and slow to warm up on CPU-only boxes, so I wrote a native x86-64 inference engine in Rust for
EmbeddingGemma 2 (text/image/audio), SigLIP2 NaFlex (text/image) and PixAI Tagger v1.0. It runs offline from packed
`safetensors` directories (FP32 or calibrated W8A8 INT8) and exposes an OpenAI-compatible `/v1/embeddings` endpoint
plus `/v1/tag`:

```shell
picurate-cpu serve --siglip2-dir ./models/siglip2-int8 --tagger-dir ./models/pixai-tagger-int8 --port 8000
picurate config set native_endpoint http://127.0.0.1:8000        # shared by all picurate CLI & GUI commands
picurate dedupe run library
picurate tag update library
```

You can also pass `--native-model-dir <dir>` to run in-process through `picurate_native` without starting a daemon or
importing PyTorch. Full server, deployment, quantization and benchmark details live in
[native/README.md](native/README.md) and [docs/cpu-engine.md](docs/cpu-engine.md).

## Rough Numbers

* Dedupe matching: ~100k images against each other take about 1 second on an RTX 4080-class GPU; 1M images need ~2.3
  GiB of RAM and VRAM.
* Tagging (GPU): ~14 img/s on an RTX 4080-class GPU with `--compile`, ~1 GiB VRAM at batch 1.
* Packed W8A8 CPU models: ~605 MiB for PixAI Tagger, ~1.2 GiB for EmbeddingGemma 2, ~2.0 GiB for SigLIP2.

## Docs and Roadmap

* Detailed behavior, schemas and defaults: [dedupe](docs/dedupe.md), [curate](docs/curate.md), [tagger](docs/tagger.md),
  [project](docs/project.md), [dataset editor](docs/dataset-editor.md), [CPU engine](docs/cpu-engine.md).
* Open items and future ideas: [docs/TODO.md](docs/TODO.md).

## License

GNU GPL version 3 or later; see [LICENSE](LICENSE).

## Credits

* Google's [SigLIP 2 NaFlex](https://huggingface.co/google/siglip2-so400m-patch16-naflex) and
  [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) models.
* [PixAI](https://huggingface.co/pixai-labs/pixai-tagger-v1.0) for the tagger.
* [Anima](https://huggingface.co/circlestone-labs/Anima)'s prompt layout and kohya's
  [sd-scripts](https://github.com/kohya-ss/sd-scripts) WD14 tagger.
* DraconicDragon's [Danbooru/e621 tag lists](https://github.com/DraconicDragon/dbr-e621-lists-archive) for caption
  completion.
* [Hi-SAM](https://github.com/ymy-k/Hi-SAM), [SAM 2](https://github.com/facebookresearch/sam2) and
  [LaMa](https://github.com/advimman/lama) for watermark repair.
