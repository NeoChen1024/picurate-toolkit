# Deduplication (`picurate dedupe`)

Finds duplicates among the images of a [project](project.md) by CLIP image-embedding distance and confirms them pixel
by pixel. A library is cleaned as a project over the library folders. Embeddings live in the project's
`embeddings.sqlite` and are updated incrementally, so a re-run only encodes what changed; duplicate groups go to its
`review.sqlite`. Nothing is moved: the images a decided group does not keep count as excluded, the editor does not
export them, and `picurate project gc --trash-excluded` moves them out of the library when you are sure. Everything is held in memory during matching: about 2.3 KiB per image in FP16 for the default
1152-dimensional model, so a million images need about 2.3 GiB of RAM and VRAM.

`picurate dedupe <subcommand> --help` lists every option. Groups the pixel check does not settle are decided by a
human in [curation](curate.md).

## Usage

Find the duplicate groups of a project (`picurate project sync` first picks up new and changed files):

```shell
picurate dedupe run library                                        # only what the pixel check decides
picurate dedupe run library --review-threshold 1.5                 # also store looser groups for review
picurate dedupe status library
```

Move the images of an incoming directory that the project already has to a trash directory, before adding the rest
to the library:

```shell
picurate dedupe import -i incoming library --trash-dir trash --import-db incoming.sqlite
picurate dedupe update-db library --reuse-from incoming.sqlite     # after moving incoming into the library and syncing
```

Only (re)encode a project into its database, or print the distance matrix of a few images to pick a threshold:

```shell
picurate dedupe update-db library
picurate dedupe encode-test a.jpg a_copy.png b.jpg
```

Calibrate a threshold from the collection itself: sample images, synthesize lossy copies of them, and print
histograms of how far the copies land from the stored embedding next to how far the nearest *different* image is:

```shell
picurate dedupe calibrate library -s 200 --seed 0 --variants jpeg90,half,quarter
```

## What takes part

Every image of the project that is present (not marked missing by the last sync) and not excluded by a person
(force exclude in the editor) takes part. Duplicate losers, including those already moved to the project's
[trash](project.md#trash), stay in matching from `trash/` so group membership does not shift (`picurate gui` hides
groups with fewer than two non-trashed members outside `Show -> in the trash`).
Rows of missing and excluded images stay in `embeddings.sqlite`, so they are not encoded again if they come back;
rows of images no longer in the project are dropped. `dedupe` writes `review.sqlite`, so it refuses to start while
`picurate gui` has the project's review database open (running Dedupe from inside the GUI coordinates the lock
automatically); encoding does not hold that lock, but matching needs it.

**Starting status.** `dedupe` stores every group found at `--review-threshold` (default: `--threshold`):

* If every pair passes the pixel check and all members have identical pixel dimensions `(width, height)`, the group
  starts *decided* with the keeping policy's winner kept. Its other members are excluded.
* Every other group, including resized or upscaled pixel-same copies, starts *pending* even within `--threshold`.
  Artist revisions, resizes, and pages of one pixiv set therefore reach a human.
* With `--no-pixel-check`, groups entirely within `--threshold` start decided instead.
* Groups holding several pages of one work (the policy's [page variants](#keeping-policies)) start pending either way,
  with a copy of each page kept.

A looser `--review-threshold` answers "worth a human look", not "safe to merge"; it may well be looser than anything
`calibrate` would suggest.

**Re-running.** Groups are identified by their members. A re-run (after adding images, or with another threshold) keeps
the decisions of groups whose membership did not change and marks the others stale; a stale group excludes nothing. A
group that a run does not find again goes stale, also when some of its members are in the trash. If `-k` is not passed
on the command line and `review.sqlite` already records a policy, `dedupe run` uses the recorded policy. Every run
derives the keeps and the status of an untouched group again, with the policy of that run. It reuses pixel results for
unchanged files. An untouched group with a member in the trash keeps its keeps. It goes back to pending if it no longer
meets the rule that decided it. A human-decided group with a member that changed on disk (size, dimensions, format, or
mtime) reopens to pending while keeping the reviewer's ticks. This applies to kept and to rejected members. A new group
that shares members with a group the reviewer changed starts pending with that group's keeps, and is never re-derived: a
human decision is only replaced by another one.

## Options worth knowing

* `-t, --threshold` (default `0.1`): Euclidean distance at or below which two images are duplicates. With the default
  model, two encodings of the same file are at most 0.008 apart with the batch sizes 4, 8, 16 and 32; another batch
  size can move a file by more than 0.1 (the measurement follows this list). A JPEG q90 re-save or a 50% downscale
  of the same picture lands around 0.2-0.5, a 25% downscale up to about 2.4, and different pictures at 5.5 and
  above. The default is deliberately far below the lossy copies: raise it if you want those caught too, or send
  them to the review GUI.
  `calibrate` measures these distributions on your own collection and model, `encode-test` does the same for a
  handful of files by hand.
* `calibrate`: `-s, --samples` (default 200) images are drawn with `--seed` (default 0), so an unchanged directory
  gives the same sample again (not promised across versions). `--variants` picks the lossy copies to synthesize
  (`jpeg90`, `jpeg75`, `webp80`, `half`, `quarter`), synthesized in the same `-j` decoder processes `update` uses; `-t` may
  be repeated to see what several thresholds would catch.
  The suggestion is the largest variant distance rounded up, provided it is below the nearest different image.
* `--pixel-check/--no-pixel-check` (default on): compare the pixels of every pair within the threshold. A group is
  only decided automatically when every pair differs by compression alone, so an edited or revised copy goes to a
  human, and `picurate dedupe import` never counts one as already present.
* `--pixel-buffer` (default 2048 MiB): decoded pixels the pixel check keeps across all its processes, so an image
  shared by several pairs is decoded once.
* `-k, --keeping-logic` (default `highest-quality`) and `--keeping-config`: see [keeping policies](#keeping-policies).
* `picurate dedupe import`: `--trash-dir` (omit it to only report) and `-n, --dry-run`. Images of the project that are
  excluded do not count as already present. `--import-db` keeps the import side's embeddings for the next run or for
  `update-db --reuse-from`; without it they go to a temporary file. `-f` also rebuilds the `--import-db` database.
  Duplicates within the import directory are not looked for. An incoming file that is the same file on disk as an
  image of the project (a hard link, or a bind mount of a source folder) is never moved. With `--no-pixel-check`, an
  image of the project counts only while its file has the size and mtime recorded when it was encoded.
* `-m, --model-id`: the image tower, by default the SigLIP2 so400m NaFlex checkpoint
  (`naflexvit_so400m_patch16_siglip.v2_webli`); or the path of a `clip-train export` file, whose name then
  identifies the model. A database is bound to the model it was encoded with; switching models on an existing
  database requires `-f, --force-update`, which re-encodes everything.
* `--seq-len` (default `1024`): the patch budget per image (at most this many 16x16 patches, aspect ratio kept).
  1024 costs the same as a 512px fixed model; lower it on small GPUs. Part of the database binding.
* `--native-model-dir` (or `$PICURATE_NATIVE_MODEL_DIR`) and `--native-isa` (or `$PICURATE_NATIVE_ISA`, default `auto`):
  encode images in-process with the optional [`picurate_native`](cpu-engine.md#in-process-python-extension-picurate_native)
  Rust extension using a packed SigLIP2 directory, without importing PyTorch. Binds `embeddings.sqlite` to the same
  precision-qualified ID as `--native-endpoint` (`naflexvit_so400m_patch16_siglip.v2_webli:native-fp32@<seq_len>` or
  `...:native-w8a8+<isa>@<seq_len>`), so databases are interchangeable between in-process and daemon runs.
  A W8A8 ID names the ISA tier of the engine (`avx2`, `avx_vnni`, `avx512f` or `avx512_vnni`). W8A8 vectors of one
  image differ between tiers: 0.21 to 0.43 between `avx2` and `avx512_vnni` for 9 encodings of 6 pictures, which is
  above the default threshold. A W8A8 database of another tier is therefore refused like another precision. FP32
  vectors of the same encodings differ by less than 0.00004, so an FP32 ID has no tier.
  A W8A8 ID does not name the version of the engine. A new engine version can change the W8A8 vectors, and the tool
  does not detect this. After an update of `picurate_native` or `picurate-cpu`, rebuild a W8A8 database with
  `--force-update`.
* `--native-endpoint` (or `$PICURATE_NATIVE_ENDPOINT`): encode images through a running
  [`picurate-cpu serve`](cpu-engine.md) daemon over HTTP (`http://127.0.0.1:8000`) or a Unix domain socket
  (`unix:///path/to.sock`). The client requests raw unnormalized vectors (`normalize=false`) and binds
  `embeddings.sqlite` to the daemon's precision (`naflexvit_so400m_patch16_siglip.v2_webli:native-fp32@<seq_len>` or
  `...:native-w8a8+<isa>@<seq_len>`), so PyTorch FP16, native FP32, and native W8A8 vectors never mix without
  `--force-update`.
* `-b, --batch-size`: images per forward pass (default: `16` on CUDA, `4` on CPU or native). On CUDA in FP16 the
  batch size changes the embeddings; the measurement follows this list.
* `--dtype`: PyTorch model precision (`fp32`, `fp16`, or `bf16`; default `fp16` on CUDA, `fp32` on CPU). Pass
  `--dtype fp32` on CUDA to avoid the FP16 batch-size drift below.
* `-j, --workers`: image decoder threads or processes (default: one per CPU). When `picurate_native` is installed, GPU
  encoding prefetches files sequentially in Rust, decodes and resizes on Rayon threads, and streams `uint8` patches
  into a double-buffered pinned host ring with on-GPU normalization.
* `--compile`: `torch.compile` the 27 transformer blocks as one dynamic-shape graph. On CUDA in `fp16` or `bf16`
  without `flash-attn`, inference automatically packs valid patches and calls PyTorch's built-in variable-length flash
  attention kernel (`aten._flash_attention_forward`).

On CUDA in FP16, the embedding of a file depends on the size of the batch that encodes it. This is why
near-identical files are not exactly zero apart. A run that is repeated with the same files, file order and batch size
gives the same embeddings. The numbers below are distances between two encodings of one file. They come from an RTX
4080-class GPU with PyTorch's built-in flash attention and `picurate_native` preprocessing.

The first sample has 420 files: 300 large pictures, and a 64 px copy and a wide crop of 60 of them. Eleven runs
encoded the sample with the batch sizes 1, 2, 3, 4, 5, 8, 16 and 32 and with three shuffled file orders:

* The batch sizes 4, 8, 16 and 32 agree. Two of them are at most 0.0080 apart, and the batch sizes 4 and 8 give equal
  embeddings.
* Batch size 16 in three file orders is at most 0.0056 apart.
* The batch sizes 1, 2 and 3 are up to 0.082 from batch size 16 (median 0.015).
* Batch size 5 is up to 0.119 from batch size 16 (median 0.020).
* Over all pairs of the eleven runs, the median is 0.024, the 99th percentile is 0.091 and the maximum is 0.120. Two
  files are above the default threshold of 0.1.

The second sample has 660 files: 66 drawings, their copies scaled down to between 32 and 512 px, and one wide and one
tall crop of each. The same eleven runs give the same structure:

* The batch sizes 4, 8, 16 and 32 are at most 0.0073 apart.
* Batch size 1 is up to 0.229 from batch size 16 (one 44x64 px picture).
* Batch size 5 is up to 0.141 from batch size 16 (1280x180 px crops).
* 13 files are above 0.1 in at least one pair of runs: one 44x64 px picture and five 1280x180 px crops, each more
  than once in the sample. In these crops, 62% to 78% of the 16x16 px tiles are flat colour.
* With batch size 5, the other files of a batch also have an effect. Another file order moved 66 files by more than
  0.008, and the 44x64 px picture by 0.228.

A file meets a batch size that is not the usual one in these situations:

* The last batch of a run holds the files that remain.
* A later update encodes fewer files than one batch.
* `-b` has another value than in the earlier run.

An identical copy can therefore be outside the default threshold if the two files were encoded in batches of different
sizes. In FP32 on the same GPU, the 420 files are at most 0.0040 apart over the same eleven runs. The FP32 runs took
about 3 times the wall time and 2 times the peak GPU memory of the FP16 runs. The cause of the FP16 difference is an
[open item](TODO.md#deduplication).

Which files a project has is decided by its [import](project.md#importing); `picurate dedupe import` skips hidden (dot) files
and directories of the import directory unless `--include-hidden` is given. Files whose extension Pillow does not
recognize are ignored. Files that fail to decode are skipped with a warning and
retried on the next run. Very large images, truncated files and PNGs with bad checksums on metadata chunks (e.g. the
`iCCP` chunk some Pixiv uploads carry) are accepted, like an image viewer would.

## Keeping policies

A policy is an ordered list of criteria over the metadata stored in the database (size, mtime, width, height, pixels,
format, and regexes on the path). Duplicates are sorted by the criteria and the first one is kept. Built in, from
`src/picurate/dedupe/policies.toml`:

| name | keeps |
|---|---|
| `newest` | latest mtime, then larger file |
| `largest` | largest file, then newer |
| `highest-quality` | most pixels, then PNG > TIFF > BMP > WebP > AVIF > JPEG > GIF, then larger file, then newer |
| `pic-dir` | files in a `Wallpaper` folder, then by source site in the filename (Pixiv > yande.re > Danbooru > Konachan), then as `highest-quality`; one copy of every page of a Pixiv work |

`pic-dir` encodes my own collection layout; it is there as an example of a site-specific policy. Add your own or
override a built-in with `--keeping-config my.toml`:

```toml
[policy.originals-first]
description = "Prefer the raw/ folder, then the biggest file"
criteria = [
    { attr = "dirname", match = '^raw/' },
    { attr = "size", prefer = "max" },
]
```

`policies.toml` documents the three criterion kinds (`prefer`, `match`, `order`).

**Page variants.** A policy can also name the pages of one work by filename, as `pic-dir` does for Pixiv
(`12345678_p0.jpg`, `12345678_p1.jpg`): `variants = '<regex>'`, searched in the basename, with the named groups
`work` and `page`. A pixiv set that changes one expression is usually close enough to group, but every page is meant
to stay. When a group holds at least two different pages of one work, each page keeps its own best copy. The other
members (another work, a copy from another site, a file in a wallpaper folder) go with the page they are closest to
along the group's pair distances, and the criteria rank each page's copies separately. Only the work ID and page
number are compared: different works are never treated as pages of each other. Such a group always starts pending,
since attaching the other copies to a page is a guess.

## How it works

**Database.** Table `embeddings` has one row per image: the [item ID](project.md#sources-and-identity) with the source
ID and path (relative to the source folder) it is derived from, `mtime`, `size`, EXIF-oriented `width` and `height`,
`format` as observed at encoding time, `blake3` of the file contents (hashed by the decode worker from the bytes it
reads anyway), and the raw little-endian float16 embedding. Decoders apply EXIF orientation and composite alpha and
`tRNS` transparency onto mid-grey `(128, 128, 128)` across every Python and Rust path
([image decoding policy](cpu-engine.md#image-and-audio-preprocessing)). Table `meta` binds `model_id`, `dim`, `dtype`,
`encoder_dtype`, `decode_policy` (`rgb8-exif-grey128-v1`), and `schema_version`; a database with another model,
precision, decode policy, or schema version is refused unless `--force-update` rebuilds it. With `--skip-update`,
`dedupe run` and `update-db` open no encoder: they check the schema version and the decode policy, and use the model
and precision that the database records. FP16 storage is lossless on CUDA FP16 runs, where every emitted value is
already an FP16 number. On update, stored mtimes are compared with the files on disk; changed
or new images are (re)encoded. Writes are committed per batch, so an interrupted run keeps its progress. `update-db --reuse-from OTHER.sqlite` first hashes the images that need encoding and copies
the embedding of every one whose contents another database of the same model, precision, and decode policy already
holds; this is how images deduplicated with `picurate dedupe import --import-db` and then moved into the library avoid
a second encode.

The review database is described under [curation](curate.md#review-database).

**Matching.** Embeddings are loaded as one `(N, D)` array. Self-dedupe searches the upper triangle of the distance
matrix in blocks of rows (each distance block under 256 MiB), collects every pair under the threshold, and merges them
into connected components, since A~B and B~C does not imply A~C. 100k images take about a second on an RTX 4080-class
GPU. On CUDA with Triton (bundled with PyTorch on Linux), a small kernel reads the FP16 embeddings and computes
`sum((a-b)^2)` in FP32 directly. On CPU with `picurate_native` installed, Rust computes the same direct difference
with `F16C` plus `AVX2` or `AVX512F` kernels without importing PyTorch and without cancellation error. Without Triton
or `picurate_native`, embeddings are upcast to FP32 and matched with `torch.cdist`, whose `|a|^2+|b|^2-2ab` form
cancels near zero distance: on SigLIP2 embeddings (norm about 11), a distance of 0.1 is off by up to about 5e-4, and
the error grows with the square of the norm.

**Pixel check.** Both images are reduced to the smaller one's size (at most 1024 px on the long side, box filter),
blurred with a Gaussian of sigma 1.5 px to remove JPEG block edges and ringing, and compared per pixel (largest
difference over the three channels). The *peak* is the largest mean over 16x16 windows, the *mean* the average over
the whole picture. A pair differs by compression only when the peak is at most 0.5, or when the peak is at most 12,
the mean at most 3 (a global colour change fails here) and the peak at most 20 times the mean (a small mark on an
otherwise identical copy fails here: compression noise is spread out, an edit is not). Pairs whose aspect ratios
differ by more than 1% (crops) and unreadable files never pass; transparency is composited on grey first. On
synthetic variants of real illustrations: JPEG q60-q90, WebP 80, double compression and a halved re-encode pass
94.5-100%; 2%-high text and a 6-level colour shift 0%; 1%-high text and 1.5-3% patches 1-2%. When `picurate_native`
is installed, `check_pixel_pairs` runs this check in Rust on Rayon threads with connected-component scheduling and
per-worker LRU caches; otherwise pairs sharing images go to the same Python worker process, which keeps decoded images
within its share of `--pixel-buffer`.

**Encoding pipeline.** When `picurate_native` is installed, GPU encoding reads files sequentially on one I/O thread,
decodes and resizes on Rayon threads, and streams compact `uint8` patches into a double-buffered pinned host ring with
on-GPU normalization (unsupported or truncated files fall back to Pillow in Python). With `--native-model-dir`, the
entire pipeline runs in-process on CPU in Rust without importing PyTorch. Without `picurate_native`, `--workers`
Python processes each open, decode, and preprocess images, keeping `2 * workers` jobs in flight and committing one
batch while the next runs on the GPU.

**Model.** Only the image tower is needed: SigLIP2 so400m NaFlex, our own implementation
(`picurate.common.siglip_image`, the `vision_model` of `google/siglip2-so400m-patch16-naflex`, following Google's
official implementation; `naflexvit_so400m_patch16_siglip.v2_webli` still identifies the model). NaFlex takes
the image at its own aspect ratio, resized to at most `--seq-len` patches, so nothing is squashed or cropped. On CUDA
in `fp16` or `bf16`, valid patches are packed and attended without padding using `flash-attn` when installed or
PyTorch's built-in `aten._flash_attention_forward` otherwise; on CPU or FP32, padding is masked in SDPA. Images and
the position embedding are resampled bilinearly with antialiasing, as in the official implementation. That is what
keeps lossy copies close: distance to the original / to the nearest different image is 0.5 / 5.6 for a JPEG q90
re-save, 0.4 / 5.6 for a 50% downscale and 2.4 / 5.6 for a 25% one, against 0.7 / 8.7, 1.4 / 8.7 and 4.3 / 8.7 for
the fixed 512px SigLIP tower. PE-Core towers are noticeably more sensitive to compression artifacts: a JPEG q90
re-save lands 5 to 15 away from the original, overlapping with different pictures.
