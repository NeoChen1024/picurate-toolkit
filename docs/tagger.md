# Tagging (`picurate tag`)

Writes Danbooru-tag captions (`image.txt` next to `image.png`) for training, with
[pixai-labs/pixai-tagger-v1.0](https://huggingface.co/pixai-labs/pixai-tagger-v1.0) (1.9 GiB download, 30877 tags in
general/character/copyright/artist/meta/rating). It shares the decoder pipeline with the deduper.
`picurate tag <subcommand> --help` lists every option.

## Usage

`run` tags a plain directory and writes the captions next to its images in one go:

```shell
picurate tag run dataset --style anima --prefix "masterpiece, best quality"   # tag + write captions in one go
picurate tag run dataset --style sdxl -r --existing skip                       # sd-scripts WD14-style captions
```

Each caption file is written under a temporary name and renamed into place, so an interrupted run never leaves a
half-written one; `--existing skip` carries on after an interruption. `run` refuses image extensions for
`--caption-extension` (including multi-dot suffixes such as `.b.png`), and refuses runs where two images in the same
folder share a caption stem (`a.png` and `a.jpg`) unless `-o` writes a single JSON or JSONL file. If `run` cannot read
or write a caption file, it logs a warning naming the file and the image, skips that image, and continues. A run that
skipped a caption ends with exit status 1. If the file system is full, over quota or read-only, `run` stops at once;
`--existing skip` carries on later.

## Tagging a project

For a [project](project.md), the scores go into the project's `tags.sqlite` once, and the captions are rendered from
them whenever the project is read: the editor, its export and `export` below all see the same caption, and changing
the options needs no GPU.

```shell
picurate tag update library                                          # GPU or configured native backend; Ctrl-C to resume
picurate tag configure library --style anima --combine merge --prefix "masterpiece"  # CPU, shows a few captions
picurate tag export library -n                                       # .txt next to the source images
```

`update` tags the images that take part: present, and not excluded (a duplicate a decided group does not keep, an
image a person excluded, anything in the trash), so cull before tagging unless the scores should inform the culling.
It commits every batch as it finishes and skips images whose mtime matches their row, so an interrupted run
(Ctrl-C, crash, power loss) loses at most the batch on the GPU. Rows of excluded and missing images are kept; rows of
images no longer in the project are dropped.

`configure` records the caption options (every option of `run` that shapes the caption) and how the result is
combined with an image's imported caption:

| `--combine` | with an imported caption | without one |
|---|---|---|
| `skip` (default) | the imported caption | the tags |
| `overwrite` | the tags | the tags |
| `append` | the imported caption, then the tags it lacks, compared exactly (sd-scripts' `--append_tags`) | the tags |
| `merge` | the same, compared like the editor's duplicate highlighting (case, underscores, escapes ignored) | the tags |

The options given replace the recorded ones (left out: the defaults); without any, `configure` only shows them.
Thresholds below the database's score floor are refused. A caption a person edited in the editor always wins; an
image without scores keeps its imported caption. When an image changed after it was tagged (as `picurate project
sync` records), its old scores are still used, and the editor and `export` warn until `update` re-tags it. Captions
match `run`'s up to the order of near-tied tags (fp16 results depend slightly on which images share a batch).

`export` writes each included image's caption as a same-stem `.txt` next to it, for training on the source folders
directly; `-o captions.json(l)` collects them in one file instead. An existing caption file is replaced only when it
holds the caption imported from it or the one the last export wrote; one edited or created outside the project is
skipped and listed unless `--force`. `-n` lists what would be written. If two included images in one folder share a
caption stem (`a.png` and `a.jpg`), `export` writes no caption file and names the images. `-o` still writes one entry
for each image.

## Caption styles

* `--style anima` follows [Anima](https://huggingface.co/circlestone-labs/Anima)'s order,
  `[prefix/meta/safety] [1girl/1boy/1other] [character] [series] [@artist] [general]`: spaces instead of underscores,
  `@` before artists, safety as `safe/sensitive/nsfw/explicit`. Quality and year tags are not something a tagger
  can know; put them in `--prefix`. The prefix goes first on purpose, before meta: that is where the training target
  usually belongs.
* `--style sdxl` reproduces sd-scripts' `tag_images_by_wd14_tagger.py --remove_underscore --character_tags_first
  --character_tag_expand --use_rating_tags_as_last_tag --always_first_tags "1girl,1boy"`: characters as
  `name, series`, general tags in Danbooru popularity order, `general/sensitive/questionable/explicit` last, and like
  sd-scripts the last always-first tag ends up first (`1boy, 1girl, ...`). Series and artists (no `@`) follow the
  characters, and meta tags precede the rating, as WD14 has no such categories.

## Choosing tags

* Thresholds default to the checkpoint's per-category F1-optimal values (general 0.17, character 0.27, copyright
  0.24, artist 0.15, meta 0.17). `--threshold` sets all of them but the artist one, which has its own
  `--artist-threshold`. `--no-artist` turns artists off; `--override-artist-tag "name"` writes that artist
  (comma-separated for several) for every image instead.
* Meta tags are filtered to the ones describing the image (`--meta all` keeps Danbooru bookkeeping such as
  `md5 mismatch` and drawing-software tags), and `lowres/highres/absurdres` come from the pixel size by Danbooru's
  rules (`--resolution`).
* `run` skips hidden (dot) files and directories unless `--include-hidden` is given.
* `--existing overwrite|skip|append` (`run`), `--undesired-tags`, `--tag-replacement`, `-o captions.json(l)`,
  `--frequency` and `--debug` behave like their sd-scripts counterparts.

## Score database (`tags.sqlite`)

Tables `meta`, `tags(id, name, category)`, `images(id, item, source_id, path, mtime, size, width, height, format)`
and `scores(image_id, tag_id, prob)`; `item` is the [item ID](project.md#sources-and-identity), `width` and `height`
are EXIF-oriented, and transparency composites onto white `(255, 255, 255)`
([image decoding policy](cpu-engine.md#image-and-audio-preprocessing)). Every tag scoring at least `--score-floor` (default 0.05) is kept, plus all
ratings: about 60 rows per image. `sidecars(item, digest)` holds the BLAKE3 of the caption file `export` last wrote
for each image, and `meta` the options `configure` recorded. The database binds `model_id`, `dtype`, `score_floor`,
`decode_policy` (`rgb8-exif-white255-v1`), and `schema_version`. `update` refuses a database that is bound to other
values. A database with another `schema_version` is not usable. The same applies to a database that holds scores of
another `decode_policy` or of none. `update`, `configure`, `export` and the export of the
[dataset editor](dataset-editor.md#export) stop with an error on such a database. `picurate tag update --force-update`
rebuilds the database and keeps the caption options.

## Model

The network is reimplemented in `src/picurate/tagger/model.py` without `trust_remote_code`, pinned to a verified
checkpoint revision; fp32 outputs match the checkpoint's own code to 2e-6. Rotary position embeddings stay in fp32, so
fp16 (the default on CUDA) stays within ~1e-3 of fp32. On CUDA, fp16 and bf16 transformer blocks fuse `mlp.fc1` with
exact GELU and fuse `mlp.fc2` and global `attn.proj` with residual addition in Triton (with fp32 accumulation), and
eager runs also fuse QKV splitting with 2D axial RoPE; this brings eager fp16 to ~16.5-17.5 img/s (~1.4x faster at
batch 16, ~2.4 GiB peak VRAM) on an RTX 4080-class GPU. Explicit fp32 on CUDA lets matmuls use TF32
(`torch.set_float32_matmul_precision("high")`), within ~3e-4 of full fp32. `--batch-size` accepts `1` to `64` and
defaults to `16` on CUDA and `4` on CPU (a larger shared backend `batch_size` in `config.toml` or `project.json` is
clamped to `64` for tagging).

`--model` also accepts a packed `picurate-cpu` W8A8 INT8 tagger directory or Hugging Face repo (such as
`NeoChen1024/pixai-tagger-v1.0-picurate`, ~605 MiB). On CUDA SM >= 7.5, transformer block linears share the same
architecture with fused Triton W8A8 kernels (with `torch._int_mm` fallback) while patch embedding, attention pooling,
and the classification head stay in fp16 (or `--dtype bf16|fp32`). This cuts model VRAM to ~0.6 GiB (~1.9 GiB peak at
batch 16), reaches ~20.5-23.5 img/s eager and ~23-27 img/s with `--compile` on an RTX 4080-class GPU, and keeps tag F1
at ~0.995 against fp16. `tags.sqlite` binds these runs to `dtype = w8a8-fp16` (or `w8a8-bf16` / `w8a8-fp32`). On CPU,
use `--native-model-dir` instead of PyTorch W8A8 for SIMD execution.

When `picurate_native` is installed, directory scanning, batch mtime checks, image decoding, white-background alpha
compositing, letterboxing, and caption rendering run in Rust without holding the GIL. For PyTorch runs, decoded images
stream into a double-buffered pinned `uint8` ring with on-GPU normalization, avoiding full-resolution float32 CPU
buffers. Passing `--native-model-dir <dir>` (packed with `native/tools/pack_model.py --model pixai-tagger`, FP32 or
W8A8 INT8) runs the entire tagger in-process on CPU through `picurate_native` without importing PyTorch
([native CPU engine](cpu-engine.md)), binding `tags.sqlite` to `dtype = native-fp32` or `native-w8a8`. Passing
`--native-endpoint <http://host:port|unix:///path/to.sock>` talks to a running `picurate-cpu serve --tagger-dir`
daemon with the same zero-PyTorch execution and database binding. `--compile` compiles one static shape and pads the
last batch: about 1.4x-1.5x faster with zero graph breaks.
