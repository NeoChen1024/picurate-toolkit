# Native CPU inference engine

## Goal and scope

The `picurate-cpu` crate in `native/` computes text, image, and audio embeddings on x86-64 CPUs for EmbeddingGemma 2 and SigLIP2 NaFlex, plus multi-label anime tagging for `pixai-labs/pixai-tagger-v1.0` (`ViTDetTagger`). General language model runtimes optimize autoregressive token decoding. Embedding and tagger inference runs prefill only, with bidirectional attention and pooling.

- Minimum ISA: `x86-64-v3` (`AVX2` and `FMA`).
- Five runtime SIMD paths: `AVX2` FP32, `AVX512F` FP32, `AVX2` INT8, `AVX-VNNI` INT8, and `AVX512-VNNI` INT8.
- Precision: FP32 end-to-end, or W8A8 INT8 for linear layers and attention `QK^T`/`PV` with FP32 norms, RoPE, softmax state, pooling, and heads.
- Inputs: text, images (`JPEG`, `PNG`, `WebP`, `GIF`, `BMP`, `TIFF`, and `ICO`), and EmbeddingGemma 2 audio (`WAV`, `FLAC`, `MP3`, `OGG`/Vorbis, `M4A`/`AAC`, and `AIFF`).
- Outputs: raw or L2-normalized 768-element vectors for EmbeddingGemma 2 (with MRL truncation to 512, 256, or 128 elements) and 1152-element vectors for SigLIP2.

Out of scope: text generation, KV caches, GPUs, ARM, pre-AVX2 x86 CPUs, AVIF, training, and video.

## Ground truth

Official model releases define the numerical specification: `google/embeddinggemma-2` for EmbeddingGemma 2, `google/siglip2-so400m-patch16-naflex` for SigLIP2 NaFlex, and `pixai-labs/pixai-tagger-v1.0` for PixAI Tagger v1.0. In this repository, `src/picurate/common/siglip_image.py` and `src/picurate/common/siglip_text.py` implement the SigLIP2 reference towers, and `src/picurate/tagger/model.py` plus `src/picurate/tagger/captions.py` implement the tagger and captioner reference. If this document and the official implementation disagree, the official implementation wins.

## EmbeddingGemma 2 specification

The text-only configuration has about 270 million parameters. The full multimodal configuration (`text`, `vision`, and `audio`) has about 740 million parameters. Do not run EmbeddingGemma 2 in FP16 because activations overflow.

Text encoder (bidirectional, Gemma 4 architecture):

| Item | Value |
| --- | --- |
| Layers | 24 total; full attention at layers 5, 11, 17, 23; sliding attention elsewhere |
| Hidden / FFN width | 512 / 2048, gated FFN, `gelu_pytorch_tanh` |
| Query heads | 4 |
| Sliding attention layers | 2 KV heads, `head_dim` 256, RoPE theta 10,000, window `abs(q - k) <= 512` |
| Full attention layers | 1 KV head, `head_dim` 512, RoPE theta 1,000,000 |
| Normalization | RMSNorm `x * rsqrt(mean(x^2) + 1e-6) * w`; learned QK-norm, scale-free V-norm; attention scale 1.0 |
| Per-layer embeddings (PLE) | Projection-only, width 512 per layer, derived once from scaled input embeddings |
| Vocabulary and context | 262,144 tokens (FP32 gather table), 8,192-token context; pad 0, eos 1, bos 2 |
| Output head | Final RMSNorm, linear projection 512 to 768 without bias, masked mean pool, optional L2 normalize |

Vision tower:

| Item | Value |
| --- | --- |
| Layers | 16, all full bidirectional attention over valid patches |
| Hidden / FFN width | 768 / 3072, gated FFN, `gelu_pytorch_tanh`, all linears without bias |
| Heads | 12 MHA heads, `head_dim` 64, attention scale 1.0; learned QK-norm, scale-free V-norm |
| Patch and pool | 16 x 16 RGB patches; valid 3 x 3 patch blocks average into one soft token scaled by `sqrt(768)` |
| Position encoding | Learned `(2, 10240, 768)` table summed over `(x, y)` plus axial RoPE (theta 100, 32 + 32 channels) |
| Soft-token budget | 70, 140, 280 (default), 560, or 1120; `max_patches = 9 * budget`; actual soft tokens `<= budget` |
| Multimodal projector | Scale-free RMSNorm(768) followed by linear projection 768 to 512 without bias |
| Image template tokens | Placeholder 258880 expands to BOI 255999 + `N` copies of 258880 + EOI 258882 |

Audio tower (Universal Speech Model Conformer, `gemma4_audio` architecture):

| Item | Value |
| --- | --- |
| Frontend | 16,000 Hz mono PCM, 30.0 s default cap (480,000 samples), right-padded to a multiple of 128 |
| Spectrogram | Semicausal 160-sample left pad, 320-sample periodic Hann window, 160-sample hop, 512-point RFFT, 128 HTK Mel bins (0 to 8,000 Hz), `ln(mel + 0.001)` |
| Subsampling stem | Two 3 x 3 stride-2 `Conv2d` stages (1 to 128 to 32 channels) with bias-free `LayerNorm` and `ReLU`, then linear projection 1024 to 1024 |
| Conformer layers | 12 layers, hidden width 1024, Macaron half-step SiLU FFNs (width 4096, residual scale 0.5), `gradient_clipping = 1e10` |
| Local self-attention | 8 heads, `head_dim` 128, 12-query blocks, 12-frame past horizon (0 future), 13-row sinusoidal relative position shift, learned `per_dim_scale`, `tanh(x / 50) * 50` softcap |
| LightConv1d | Pre-RMSNorm, `GLU` linear 1024 to 2048, causal depthwise `Conv1d` (`kernel_size` 5, left pad 4), RMSNorm, SiLU, linear 1024 to 1024 |
| Clippable linears | All 120 Conformer linear layers clamp inputs to `[input_min, input_max]` and outputs to `[output_min, output_max]` |
| Output and projector | `output_proj` 1024 to 1536 with bias, scale-free RMSNorm(1536), `embed_audio` linear 1536 to 512 on valid mask frames (up to 750 soft tokens at 30.0 s) |
| Audio template tokens | Placeholder 258881 (`<|audio|>`) expands to BOA 256000 (`<|audio>`) + `N` copies of 258881 + EOA 258883 (`<audio|>`) |

Key model rules:

- The engine scales gathered token embeddings by `sqrt(512)` before PLE and layer 0.
- The PLE module computes `RMSNorm(reshape(proj(inputs_embeds) / sqrt(512), (..., 24, 512)))` once per batch.
- Each text layer applies `g = post_norm(proj(gelu_tanh(gate(h)) * ple_i))` and finishes with `(h + g) * layer_scalar`.
- Mean pooling includes prompt tokens, `<bos>`, `<eos>`, BOI, EOI, BOA, EOA, image soft tokens, and audio soft tokens, and excludes padding.
- Prompts apply to text only: query tasks use `task: {task_description} | query: {text}`, and documents use `title: {title or none} | text: {text}`.

## SigLIP2 NaFlex specification

SigLIP2 so400m has about 1.14 billion parameters across its vision and text towers.

| Item | Vision tower | Text tower |
| --- | --- | --- |
| Layers | 27 | 27 |
| Hidden / MLP width | 1152 / 4304, plain MLP (`fc1`, `gelu_pytorch_tanh`, `fc2`) | 1152 / 4304, plain MLP |
| Heads | 16 MHA heads, `head_dim` 72, scale `1 / sqrt(72)` | 16 MHA heads, `head_dim` 72 |
| Normalization | Pre-norm LayerNorm (`eps = 1e-6`) plus post-LayerNorm | Pre-norm LayerNorm plus final LayerNorm |
| Linear layers | All with bias | All with bias |
| Position encoding | Learned 16 x 16 x 1152 grid, bilinearly resized with antialiasing per spatial shape | Learned absolute table, 64 positions |
| Input | Flattened 16 x 16 x 3 patches (`x / 127.5 - 1`), valid patches masked | Lowercased text, `<eos>`, fixed 64 tokens, no attention mask |
| Pooling and head | Multihead attention probe over valid patches, LayerNorm, residual MLP | Token at index 63 followed by linear projection 1152 to 1152 |
| Output | 1152-element raw or L2-normalized vector | 1152-element raw or L2-normalized vector |

Zero-shot classification scores follow `sigmoid(cosine * exp(logit_scale) + logit_bias)`.

The shared `Siglip2Tokenizer` cuts long texts past 63 tokens at a proven safe boundary, or at a fixed fallback window. This applies to the CLI, the Python extension, and the daemon (see [HTTP and Unix-socket daemon](#http-and-unix-socket-daemon-picurate-cpu-serve)).

## Cost model

EmbeddingGemma 2 text linear layers execute about 0.24 GFLOP per token before PLE.

| Workload | Linear (TFLOP) | Attention (TFLOP) | Total (TFLOP) |
| --- | --- | --- | --- |
| EmbeddingGemma 2 text, 512 tokens | 0.12 | 0.03 | 0.15 |
| EmbeddingGemma 2 text, 8,192 tokens | 1.9 | 2.9 | 4.8 |
| EmbeddingGemma 2 image, budget 70 (630 patches) | 0.14-0.19 | 0.02 | 0.2 |
| EmbeddingGemma 2 image, budget 280 (2,520 patches) | 0.57-0.76 | 0.31 | 1.0 |
| EmbeddingGemma 2 image, budget 1120 (10,080 patches) | 2.3-3.0 | 5.0 | 7.7 |
| SigLIP2 image, 256 patches | - | - | 0.22 |
| SigLIP2 image, 1,024 patches | - | - | 0.97 |
| SigLIP2 text, 64 tokens | - | - | 0.05 |

Long sequences and high patch budgets are bound by attention. Short text queries are bound by streaming model weights from DRAM and benefit from micro-batching.

## Model directory format

`native/tools/pack_model.py` converts pinned HuggingFace checkpoints into self-contained model directories under `native/models/<name>/`. Each directory contains standard files:

- `model.safetensors`: pre-packed tensor weights in standard `safetensors` format, with the header padded so tensor data starts on a 64-byte boundary.
- `config.json`: model kind, precision (`fp32` or `w8a8`), source repository, revision, tower geometry, quantization holdout stats, and model-specific metadata (SigLIP2 logit parameters or PixAI tagger vocabulary and thresholds).
- `tokenizer.json`: the HuggingFace tokenizer definition loaded directly by the `tokenizers` crate (text and multimodal models only; omitted for `pixai_tagger`).

Offline weight layouts in `model.safetensors`:

- 2-D embedding and position lookup tables remain row-major `F32`.
- FP32 linear weights store `<name>.fp32_packed` (`F32`) in 16-column panels `[out_dim / 16, in_dim, 16]`.
- W8A8 INT8 linear weights store `<name>.int8_packed` (`I8`) in 16-column VNNI panels `[out_dim / 16, in_dim / 4, 16, 4]` alongside `.weight_scale`, `.weight_colsum`, and optional `.smooth_inv` (`F32`).

All three INT8 backends (`AVX2`, `AVX-VNNI`, and `AVX512-VNNI`) load the exact same packed `model.safetensors` files without runtime repacking. CLI commands map `model.safetensors` read-only via `mmap` by default (`--ram` opts into RAM loading). The server allocates one 2 MiB-aligned `ModelSet` replica per distinct NUMA node, faults pages on a worker pinned to that node (`MADV_HUGEPAGE` and `MADV_POPULATE_WRITE`), and drops the file page cache via `POSIX_FADV_DONTNEED`.

### Pre-packed Hugging Face models

Pre-packed directories are published on Hugging Face Hub. Each repository stores the calibrated W8A8 INT8 build on `main` and the FP32 reference build on `fp32`:

| Model | Hugging Face repository | `main` (W8A8) | `fp32` | Upstream checkpoint |
| --- | --- | ---: | ---: | --- |
| EmbeddingGemma 2 (multimodal) | [NeoChen1024/embeddinggemma-2-picurate](https://huggingface.co/NeoChen1024/embeddinggemma-2-picurate) | 1.20 GiB | 2.80 GiB | `google/embeddinggemma-2` |
| SigLIP2 SO400M Patch16 NaFlex | [NeoChen1024/siglip2-so400m-patch16-naflex-picurate](https://huggingface.co/NeoChen1024/siglip2-so400m-patch16-naflex-picurate) | 1.97 GiB | 4.26 GiB | `google/siglip2-so400m-patch16-naflex` |
| PixAI Tagger v1.0 | [NeoChen1024/pixai-tagger-v1.0-picurate](https://huggingface.co/NeoChen1024/pixai-tagger-v1.0-picurate) | 604.8 MiB | 1.83 GiB | `pixai-labs/pixai-tagger-v1.0` |

Download a W8A8 model directory with the Hugging Face CLI (add `--revision fp32` for FP32):

```shell
hf download NeoChen1024/embeddinggemma-2-picurate --local-dir ./models/embeddinggemma2-int8
hf download NeoChen1024/siglip2-so400m-patch16-naflex-picurate --local-dir ./models/siglip2-int8
hf download NeoChen1024/pixai-tagger-v1.0-picurate --local-dir ./models/pixai-tagger-int8
```

## SIMD architecture and kernels

The binary compiles for the `x86-64-v3` baseline and dispatches at kernel entry through `#[target_feature]` functions parameterized by two Rust traits: `FloatIsa` (`Avx2F32`, `Avx512F32`) and `Int8Isa` (`Avx2Int8`, `AvxVnniInt8`, `Avx512VnniInt8`). Users select `--isa auto` (default CPUID detection), `--isa avx2`, `--isa avx-vnni`, `--isa avx512f`, or `--isa avx512`. `--isa avx512f` selects the `AVX512F` FP32 kernels with the `AVX2` INT8 kernels. This is the tier that `auto` selects on a CPU with `AVX512F` and without `AVX512-VNNI`. `--isa avx512` selects `AVX512-VNNI` INT8 kernels if the CPU has them. If the host CPU lacks the requested instruction set, startup fails with an explicit error.

| Path | Linear GEMM microkernel | Attention QK microkernel | Attention PV microkernel |
| --- | --- | --- | --- |
| `AVX2` FP32 | 6 rows x 16 cols (`2 x ymm`) | 4 queries x 16 keys | 4 queries x 16 dims |
| `AVX512F` FP32 | 6 rows x 32 cols + 6 x 16 tail (`zmm`) | 8 queries x 16 keys | 8 queries x 32 dims |
| `AVX2` INT8 | 5 rows x 16 cols (precomputed `|x|` + `vpsignb` + `vpmaddubsw` + `vpmaddwd`) | 4 queries x 16 keys (`s8 x s8`) | 4 queries x 16 dims (`(p_u8 ^ 0x80) x s8 + 128 * colsum(V)`) |
| `AVX-VNNI` INT8 | 6 rows x 16 cols (256-bit VEX `{vex} vpdpbusd`, `u8 x s8 - 128 * colsum(W)`) | 6 queries x 16 keys (`u8 K x s8 Q`) | 6 queries x 16 dims (`u8 P x s8 V`) |
| `AVX512-VNNI` INT8 | 8 rows x 32 cols + 8 x 16 tail (512-bit EVEX `vpdpbusd`, `u8 x s8 - 128 * colsum(W)`) | 8 queries x 16 keys (`u8 K x s8 Q`) | 6 queries x 32 / 16 dims (`u8 P x s8 V`) |

Why `AVX2` INT8 uses precomputed `|x|` + `vpsignb`:

- Symmetric signed weights and activations lie in `[-127, 127]`.
- Quantization precomputes `|x|`, `|q|`, and `|(p_u8 ^ 0x80)|` once per row, offloading `vpabsb` from vector ALU ports.
- `vpmaddubsw(|x|, sign(w, x))` sums adjacent byte products up to `2 * 127 * 127 = 32,258 <= 32,767`, so `i16` lanes never saturate.
- For PV, `p_u8 ^ 0x80` shifts unsigned probabilities `[0, 255]` into `[-128, 127]`, and `128 * colsum(V)` restores the exact dot product.

Why `AVX-VNNI` INT8 uses 6 x 16 VEX microkernels:

- `AVX-VNNI` executes 256-bit `{vex} vpdpbusd` (`_mm256_dpbusd_avx_epi32`) on CPUs that lack `AVX-512` EVEX registers.
- Six rows by 16 columns hold 12 `ymm` accumulators, two `ymm` weight vectors, and one broadcast `ymm` register within 16 architectural VEX registers without stack spills.

Results do not depend on the ISA tier:

- One input gives the same bits on `avx2`, `avx_vnni`, `avx512f`, and `avx512_vnni`, in FP32 and in W8A8.
- A W8A8 model rounds activations to INT8 in every layer. A difference of one unit in the last place before a rounding step can become one quantization step after it. Tiers that add floating-point values in another order would therefore give W8A8 embeddings that differ by a large part of the quantization error.
- Integer dot products are exact on every tier. GEMM, attention QK, and attention PV kernels add each output element in element order.
- A floating-point reduction (dot product, sum, variance, softmax row sum) takes 16 elements per step on every tier. The 8-lane kernels keep the low and the high half of each 16-lane accumulator in two vectors. Both lane widths add the lanes in the same tree.
- A scalar remainder uses the operations of the vector body in the same order, with a fused multiply-add where the body has one. `exp` on the forward path is the polynomial of the vector kernel, not the C library function.
- The crate tests compare the tiers of the host bit for bit, kernel by kernel. `check_tiers.py` compares them for whole models.
- The distance kernels of `picurate dedupe` and the score kernels of `picurate curate` are not part of this rule. Their results can differ between tiers in the last bits.

Shared execution mechanisms:

- Linear layers share one 2-D `(row_bands x n_chunks)` Rayon scheduler across FP32 and INT8.
- Fused multi-projection calls (`linear_fused`) pack or quantize input activations once across Q/K/V or gate/up projections.
- Norms, `gelu_tanh`, RoPE, row-max, polynomial `exp`, and online-softmax rescaling run vectorized through `FloatIsa`.
- Attention runs blocked online softmax (32-query x 32-key tiles) with structured window and validity-mask tile skipping.
- An attention job is one block of up to 32 queries that share one key/value head of one item. If an item has fewer than 64 jobs and at least 4 blocks of 32 keys, attention divides its keys into `Split-KV` stripes. The stripe count is 2 to 8 and depends only on the job count and the key block count of that item. Attention merges the partial `(max, sum, out)` states in stripe order, so thread counts and micro-batch shapes do not change the output. `Split-KV` is active in the EmbeddingGemma 2 text layers for a sequence of 97 to 496 tokens in sliding layers and of 97 to 504 tokens in full layers. The sequence length includes image and audio soft tokens. It is also active in the SigLIP2 pooling head if the patch budget is 97 or more. Other sequence lengths and the other attention layers of the three models do not use `Split-KV`.

## Quantization

`native/tools/calibrate.py` runs GPU-accelerated W8A8 calibration in PyTorch with `torch.compile` and feeds `pack_model.py --quantize w8a8` directly without intermediate JSON weight files.

- The calibrator caches pinned Parquet shards locally for images (`nlphuji/flickr30k` and `HuggingFaceM4/COCO`), multilingual text (`wikimedia/wikipedia`), and audio (`google/fleurs`, `ashraq/esc50`, and `openslr/librispeech_asr`), sampling disjoint calibration and holdout sets.
- Each projection group searches SmoothQuant `alpha` over `[0.0, 0.6]` with dead-channel damping, 16-step per-channel weight clipping, and Block-Cholesky GPTQ with a per-row MSE gate.
- Pre-norm groups (`qkv`, `gate_up`, and `fc1`) fold `smooth_inv` offline into the preceding `RMSNorm` or `LayerNorm` weights, omitting runtime `.smooth_inv` tensors and multiplications.
- Audio Conformer `ClippableLinear` layers apply `input_min` and `input_max` clamps between the norm and the linear projection, so they store explicit `.smooth_inv` vectors instead of folding across clamps.
- Internal transformer and Conformer linear groups use symmetric per-output-channel INT8 weights and dynamic per-token INT8 activations.
- Token embedding tables, EmbeddingGemma 2 patch/audio-stem/multimodal/output projections, relative-position key projections, the SigLIP2 text head, the SigLIP2 MAP pooling head, and PixAI Tagger `patch_embed`, `attn_pool`, and 30,877-class linear head remain FP32. PixAI Tagger W8A8 quantizes all 32 ViTDet transformer blocks and calibrates on local image collections (`--image-dir`).
- On W8A8 models, attention `QK^T` subtracts the per-head key mean, quantizes keys per 16-key panel and queries per row, fuses online-softmax row `exp` with dynamic per-block `u8` probability quantization, and runs INT8 `PV` over 32-key blocks.

## Image and audio preprocessing

The engine decodes `JPEG`, `PNG`, `WebP`, `GIF`, `BMP`, `TIFF`, and `ICO` images and `WAV`, `FLAC`, `MP3`, `OGG`/Vorbis, `M4A`/`AAC`, and `AIFF` audio in pure Rust without external C libraries. Python and Rust decoders share one canonical RGB8 image decoding policy (`src/picurate/common/images.py` and `native/src/image/`):

- `peek_image_decode_info`, `peek_image_dimensions`, and `decode_image_with_policy` inspect headers (dimensions, channel count, and bit depth) first and enforce pixel and transient allocation limits through `image::Limits` before allocating pixel buffers.
- The Rust decoder compares the size that the header claims with the size that the encoded stream can produce. If the claim is larger, the decoder rejects the file before it allocates a pixel buffer. The bound is the stream length times the largest expansion of the compression method: deflate 1032, LZW 2731, PackBits 64. An uncompressed `TIFF` or `BMP` must contain every sample. A Group 4 `TIFF` needs one bit for each row. A `JPEG` gets 2048 pixels for each byte plus 4,194,304 pixels. For a `GIF`, the bound applies to the first frame, not to the logical screen.
- `WebP`, run-length `BMP`, and the `GIF` logical screen have no such bound, because a small valid file can fill a large canvas. For these files, only the pixel limit and the allocation limit apply.
- A buffer that the Rust decoder allocates itself reports a failed allocation as an error for that file.
- The decoder libraries allocate their own buffers, and a failed allocation there stops the process. To lower this risk, the Rust decoder first requests one block of the estimated decode memory and releases it at once. The estimate is pixels times the factor in the table below. The request does not write to the memory, so it uses no physical memory. If the host refuses the request, for example because of an address-space limit, the file gets an error and the process continues. This is not a guarantee. The process can still stop in these cases:
  - The estimate is lower than the memory that the decode needs.
  - Several decodes run at the same time.
  - A decoder library requests a block that the host cannot give, although the host gave the estimate.
- Every decoder applies EXIF Orientation `1` through `8`, and reports oriented `(width, height)`. Both decoders read the orientation from the file bytes with the same rules:
  - `JPEG`: the first `Exif` APP1 segment.
  - `PNG`: the last `eXIf` chunk that has a valid checksum, before or after the image data.
  - `WebP`: the first readable `EXIF` chunk. If a `VP8X` header clears the EXIF flag, the decoders ignore the chunk.
  - `TIFF`: IFD0 tag `0x0112`.
  - The field counts only with count 1 and type `SHORT`. A `TIFF` file also accepts type `LONG`. XMP and text-chunk profiles do not count.
- 16-bit channels convert to 8-bit with rounded scaling `((v * 255 + 32767) / 65535)`. The Pillow path reads both bytes of 16-bit colour and alpha samples, so its result does not depend on the extension.
- Alpha channels, 1/2/4/8/16-bit `PNG` `tRNS` transparency, `TIFF` `ExtraSamples=1` associated alpha (unpremultiplied in linear integer arithmetic), and partial-canvas first-frame `GIF` transparency expand to RGBA and composite onto a stage-specific background:
  - Mid-grey `(128, 128, 128)` (`AlphaPolicy::CompositeGrey128`) for SigLIP2, EmbeddingGemma 2, `pixel_check`, and Curation duplicate views.
  - White `(255, 255, 255)` (`AlphaPolicy::CompositeWhite255`) for PixAI Tagger and Dataset Editor.
- If a PNG file carries a corrupt metadata or chunk CRC checksum, the decoder falls back to `png::Decoder` with `ignore_checksums(true)` under the same sub-8-bit/16-bit, `tRNS`, and EXIF rules. Truncated JPEGs missing a `SOS` or `EOI` marker are rejected by the Rust decoder so local Python pipelines fall back to Pillow with `LOAD_TRUNCATED_IMAGES`.
- `peek_image_decode_info` estimates the transient decode memory as pixels times a factor for the format. The daemon adds the size of the model input and compares the sum with `--max-decode-buffer-bytes`. The largest image that the daemon accepts is therefore the smaller of two values: `--max-image-pixels`, and about `--max-decode-buffer-bytes` divided by the factor. With the default 1 GiB, a factor above 5 gives a limit below the default 179 Mpx: for example, about 107 Mpx at factor 10. The factors, in bytes per pixel:

  | Image | Factor |
  | --- | --- |
  | `JPEG`, baseline, 3 components or fewer | 4 |
  | `JPEG`, baseline, 4 components | 7 |
  | `JPEG`, progressive, 3 components or fewer | 10 |
  | `JPEG`, progressive, 4 components | 13 |
  | `PNG`, 8-bit RGBA | 5 |
  | `PNG`, other 8-bit or smaller samples | 6 |
  | `PNG`, 16-bit greyscale, with or without alpha | 7 |
  | `PNG`, 16-bit RGB or RGBA | 11 |
  | `WebP`, lossless with alpha, or lossy without alpha | 6 |
  | `WebP`, lossless without alpha | 8 |
  | `WebP`, lossy with alpha | 11 |
  | `WebP`, animated | 13 |
  | `GIF`, first frame spans the screen width and stays inside the screen | 6 |
  | `GIF`, other first frame | 5 plus 5 times the frame pixels divided by the screen pixels, rounded up |
  | `GIF`, no readable first frame | 10 |
  | `BMP` | 6 |
  | `TIFF` | 2 times the bytes per source pixel plus 3, minimum 10. A source pixel counts as 3 samples or more, and a sample as 1 byte or more. |
  | `ICO` and other containers | 12 |

  Orientation `5` through `8` adds 3. The decoder holds copies of the encoded stream: 1 for a `JPEG`, 3 for a lossy `WebP`, and 2 for a `TIFF` with `JPEG` strips. If these copies exceed 0.75 bytes per pixel, the factor grows by the excess, rounded up.
- Uint8 RGB resizing uses `fast_image_resize` with AVX2 convolution kernels in two 1-D passes to match reference rounding order: horizontal-first `CatmullRom` for EmbeddingGemma 2 and Pillow pass-ordered `Bilinear` for SigLIP2 NaFlex.
- SigLIP2's 16 x 16 x 1152 `f32` position-embedding grid resizes per spatial shape with antialiased FP32 bilinear interpolation and caches results within each batch.
- `symphonia` decodes audio packets and downmixes multi-channel audio to mono by channel averaging. If the source rate differs from 16,000 Hz, `rubato` resamples the mono stream with AVX-accelerated windowed-sinc interpolation; 16,000 Hz mono streams pass through unchanged.
- `realfft` computes the 512-point RFFT for each 320-sample periodic-Hann frame and projects magnitudes onto a cached `f64` HTK `[257, 128]` Mel filterbank. Because the causal Conformer is invariant to right-padding, multi-clip requests encode each clip at its own 128-sample-aligned length.

## Topology, daemon pipeline, Python bindings, and CLI

The runtime discovers physical cores, NUMA nodes, and L3 cache domains natively without external C libraries (`/sys/devices/system/{cpu,node}` and `sched_setaffinity` on Linux, `GetLogicalProcessorInformationEx` and `SetThreadGroupAffinity` on Windows, and an `available_parallelism` fallback elsewhere). `--worker-groups 0` creates one isolated pinned Rayon `WorkerGroup` per NUMA or L3 domain, preventing cross-CCD and cross-socket work-stealing contention. Static `musl` builds use `mimalloc` as the global allocator.

The threads of a `WorkerGroup` do not have the same speed. A hybrid CPU has two core types, an SMT sibling shares its core, and other processes take time from a core. The runtime uses these rules:

- A parallel region makes about 8 tasks for each thread. A fast thread takes more tasks than a slow thread.
- The job of a group starts on the first core of the group. The serial parts of the job run on that core.
- On Linux, the P-cores of a hybrid Intel CPU are the first cores of a group. On Windows, the runtime does not read the core type.
- `--threads 0` starts one thread for each physical core of each core type.
- If `--threads` is larger than the core count, the additional threads use the SMT siblings of the first cores.
- The thread count and the task count do not change the results.

SMT threads help on some CPUs only. On a desktop CPU with 6 P-cores and 8 E-cores, one E-core thread has about one quarter of the speed of one P-core thread. On that CPU, `--threads 20` gives 12% (W8A8) to 18% (FP32) more SigLIP2 images per second than `--threads 0`. On an 8-core CPU with one core type, `--threads 16` gives no gain. Measure with `picurate-cpu bench --threads 0,<logical CPUs>` before you set `--threads` above the core count.

### In-process Python extension (`picurate_native`)

The `native/` directory builds an optional companion wheel `picurate-native` (`import picurate_native`) with `maturin`. Cargo gates the HTTP daemon behind the default `cli` feature and builds the extension with `--no-default-features --features python`, so `picurate_native` has no `axum` or `tokio` dependency. Install it into the repository `.venv` with `maturin develop --release` inside `native/`.

The extension exposes:

- `NativeSiglip2(model_dir, *, seq_len=1024, ram=True, threads=0, worker_groups=0, isa="auto")`: encodes text (`encode_texts`), encoded image bytes (`encode_image_bytes`), RGB payloads (`encode_rgb_images`), and streaming file batches (`stream_files`) across NUMA-pinned `WorkerGroup` replicas. Batch tools (`picurate dedupe`) load 2 MiB THP RAM replicas (`ram=True`), and interactive tools (`picurate gui` Culling) open weights via instant `mmap` (`ram=False`).
- `NativeEmbeddingGemma2(model_dir, *, ram=True, threads=0, worker_groups=0, isa="auto")`: encodes text (`encode_texts`), images (`encode_images`), audio (`encode_audios`), and interleaved tri-modal inputs (`encode_multimodal`) with task prompts and MRL truncation (`128`, `256`, `512`, or `768` dimensions).
- `NativeTagger(model_dir, *, ram=True, threads=0, worker_groups=0, isa="auto")`: runs `pixai-labs/pixai-tagger-v1.0` (`ViTDetTagger`, 32 blocks with window/global axial-RoPE attention, exact `GELU`, `AttentionPool`, and 30,877-class FP32 head) in FP32 or W8A8 INT8 (`predict_u8_chw`, `predict_image_bytes`, and `stream_files`). Used by `picurate tag run` and `picurate tag update` via `--native-model-dir` (or configured backend) without importing PyTorch.
- `list_image_files` and `stat_paths`: GIL-free Rust directory walking and sequential metadata `stat` helpers used by `picurate project import` and `picurate project sync`.
- `SiglipBatchPrefetcher` and `TaggerBatchPrefetcher`: read files sequentially (`io_threads=1` by default so spinning disks do not thrash), compute `BLAKE3` hashes, decode up to 512 Mpx on local collections, apply EXIF orientation and stage alpha compositing (mid-grey `(128, 128, 128)` for SigLIP2, white `(255, 255, 255)` for `ViTDetTagger`), resize on Rayon threads, and copy compact `uint8` batches into caller-supplied pinned staging buffers. Unsupported or truncated files fall back to Pillow in Python.
- `decode_rgb_u8`: decodes encoded image bytes into EXIF-oriented `uint8` RGB `(width, height, format, array)` with `"grey128"` or `"white255"` alpha compositing.
- `check_pixel_pairs`: runs the `pixel_check` algorithm in Rust on Rayon threads with mid-grey `(128, 128, 128)` alpha compositing, `Box` resize, Pillow-matching 3-pass extended box `GaussianBlur(1.5)`, integral-image `16 x 16` stride-8 window peaks, connected-component scheduling, and per-worker byte-budgeted LRU caches.
- `f16_row_norms`, `f16_cosine_scores`, `l2_distance_block_f16`, `l2_distance_block_f32`, `find_close_pairs_f16`, and `find_close_pairs_f32`: `F16C` plus `AVX2` or `AVX512F` direct-difference kernels that let `picurate dedupe` and `picurate gui` Culling run CPU similarity matching and culling without importing PyTorch.

The `isa` parameter selects the process-wide SIMD tier. `"auto"` keeps any tier that the process already selected, or detects the best tier if none is set. Once a process creates its first native engine object, the tier is locked for the rest of the process. A later call that requests a different tier raises `ValueError`. A constructor holds the tier while it loads the model. If the constructor fails and no engine exists, the earlier selection is active again.

### HTTP and Unix-socket daemon (`picurate-cpu serve`)

The `picurate-cpu serve` daemon loads any non-empty subset of EmbeddingGemma 2 (`--embeddinggemma-dir`), SigLIP2 (`--siglip2-dir`), and PixAI Tagger v1.0 (`--tagger-dir`), and runs a four-stage bounded pipeline over TCP, an `flock`-guarded Unix domain socket (`--unix-socket` with companion `<socket>.lock`), or both (`--port 0` disables TCP). The companion `<socket>.lock` must be a regular file; symbolic links are refused. The server leaves `<socket>.lock` on disk after shutdown because removing it races with concurrent starts:

- Connection admission enforces `--max-connections` and a 15 s HTTP/1.1 header read timeout. The default `--max-connections 0` selects 4,096 connections. The ceiling is the `RLIMIT_NOFILE` soft limit minus the open file descriptors minus 24. If the ceiling is smaller than the selected or the set value, the server uses the ceiling. Idle listeners do not hold connection permits. If active connections reach the limit, new connections wait until a connection ends. The server does not refuse them. The server logs a `connection_limit` warning, at most one line per 5 s.
- Stage 0 streams request bodies frame by frame under `--max-body-bytes` (default 256 MiB), `--max-ingress-bytes`, an upload time limit, and `--max-samples-per-request` (default 64).
  - `--max-ingress-bytes` limits the bytes of all in-flight request bodies together. The default `0` selects the larger of `--max-decode-buffer-bytes` and two times `--max-body-bytes`, which is 1 GiB with the other defaults. If the ingress budget is full, the server returns `HTTP 429` immediately.
  - The upload time limit also applies with `--request-timeout-ms 0`. The server returns `HTTP 408` with code `upload_timeout` in three cases. No part of the body arrives for 30 s. After the first 30 s, the body arrives at less than 256 KiB/s on average. The upload takes longer than the body size divided by 256 KiB/s plus 30 s, with a maximum of 600 s.
  - The server reads the JSON body directly into the request and makes no generic JSON tree. An `input` array keeps a maximum of `--max-samples-per-request` entries, and the server only counts the entries after that. The memory for the content parts of one sample, for caption option lists and for replacement maps counts as body bytes: it counts against `--max-body-bytes` (`HTTP 413`) and against the ingress budget (`HTTP 429`).
- Stage 1 runs on a dedicated `--decode-threads` pool with per-request concurrency fairness, gated by `--max-decode-buffer-bytes` (default 1 GiB), header-estimated transient decode bytes, `--max-image-pixels` (default 179 Mpx), `--max-audio-seconds` (default 30.0 s), and multimodal context token checks. The format of an image can lower its pixel limit below `--max-image-pixels` (see the factor table in [Image and audio preprocessing](#image-and-audio-preprocessing)). Image workers decode full-resolution RGB and immediately downscale to exact target `u8` resolution (`<= 768 KiB` for SigLIP2 at 1,024 patches; `<= 1.85 MiB` for EmbeddingGemma 2 at 280 soft tokens; `<= 2.91 MiB` white-composited letterbox CHW for PixAI Tagger at 1008 x 1008). Audio workers decode packets, abort early with `HTTP 413` if duration exceeds `--max-audio-seconds`, resample to 16,000 Hz mono, and immediately extract compact `[T_mel, 128]` `f32` Log-Mel spectrograms (`<= 1.47 MiB` at 30.0 s) before dropping PCM buffers and releasing ingress and decode permits.
  - Stage 1 tokenizes the texts on blocking threads, not on the decode pool, so a text does not wait for an image decode. A maximum of `--decode-threads` tokenizer jobs run at the same time. One job has about 64 KiB of text, or one text that is longer. A request that timed out or lost its client starts no more jobs. The text bytes stay in the ingress budget until the tokenization ends.
  - EmbeddingGemma 2 refuses a sample before tokenization if its text has more than 761,856 bytes (8,192 tokens x 93 bytes, the longest token of the vocabulary). SigLIP2 reads only the first 63 tokens of a text, so the tokenizer reads only the start of a long text. It cuts the text behind these tokens at a position that no vocabulary token and no added token can cover. The tokens before such a position are the tokens of the whole text, and text in a natural language has such a position every few characters. The tokenizer looks for the position in the first 5,859 bytes (63 tokens x 93 bytes), then in the first 11,718 bytes, then in the first 23,436 bytes. If it finds none, it cuts the text after 23,436 bytes or more, at least 5,859 bytes behind the 63 tokens. No proof exists that this last cut gives the tokens of the whole text in every case.
- Stage 2 acquires `--max-queue-depth` (default 64) and post-downscale `--max-queued-bytes` (default 256 MiB) non-blockingly (`HTTP 429` with `Retry-After: 1` when full) and enqueues compact text, pre-downscaled image, pre-extracted Log-Mel audio, or preprocessed tagger requests into a fair scheduler.
- Stage 3 dispatches at most one active job per `WorkerGroup`, coalesces text micro-batches within `--batch-window-ms`, caps heavy sub-batches by sample cost and total tokens, requeues remaining sub-batches at the tail for round-robin fairness, enforces `--request-timeout-ms` (`HTTP 504`), and aborts timed-out or disconnected requests cooperatively between transformer layers. A text batch that holds more than one request stops when all its requests timed out or disconnected. If a worker step panics, the client gets `HTTP 500` with the panic message and the worker group continues with the next job.

On `SIGINT` or `SIGTERM`, the server sends `STOPPING=1` over `$NOTIFY_SOCKET` (`READY=1` on startup), closes TCP and Unix listeners immediately (new connections receive connection refused), drains accepted in-flight requests up to `--drain-timeout-ms` (a second signal skips the remaining drain), emits a shutdown summary, and unlinks any owned Unix socket file. The drain has two parts:

- The server waits until every accepted request has its response. When `--drain-timeout-ms` ends, the requests that still run get `HTTP 504` with code `server_drain_timeout`.
- The server then waits until every connection has delivered its last response and closed. This wait ends when `--drain-timeout-ms` ends, but not earlier than 500 ms after it started. The server then closes the connections that are still open and logs `drain_hard_close`. A response that a client does not read in that time is cut. A connection that has no request in work and no response bytes to deliver closes at once. This includes a connection that sent only a part of a request head.

Daemon observability and request logging:

- The server writes structured `tracing` events to `stderr` in `text` (default) or flattened JSONL (`--log-format json`).
- `--log-level` selects `error`, `warn`, `info` (default), or `debug`, and `RUST_LOG` overrides it. At `info`, the server logs `startup` (including loaded `openai_models`), one `model_ready` event per loaded model, `/v1/embeddings` and `/v1/tag` outcomes, rolling stats, draining, and shutdown; probe routes (`/health`, `/readyz`, `/metrics`, `/v1/models`, `/v1/tagger/vocabulary`) log at `debug` only.
- `--log-timestamps` selects `auto` (default), `on`, or `off`. In `auto` mode, the server omits timestamps in `text` logs when `JOURNAL_STREAM` is set under `systemd`.
- The server preserves a valid printable-ASCII `X-Request-Id` header (up to 128 bytes) or assigns a monotonic ID (`r000001`) on every router response, including probe routes, `HTTP 404`, and `HTTP 405`. It attaches `Server-Timing` (`decode`, `queue`, `compute`, `total`) on `HTTP 200` of `/v1/embeddings` and `/v1/tag`. Unmatched routes (`HTTP 404` fallback and `HTTP 405`) log at `WARN` and increment `picurate_cpu_requests_total{status="not_found"}`. Responses that the HTTP framing layer makes before routing (`HTTP 400` for a malformed request, `HTTP 431` for too many headers, or a half-closed upload) cannot carry `X-Request-Id` and are not counted there; a half-closed upload logs `status=499`.
- Request logs record model, request kind (`text`, `image`, `audio`, or `multimodal`), counts, stage timings, pure-inference throughput (`tok_per_s` and `img_per_s`), worker group, and coalesced batch size. Logs never include user prompts or raw media payloads.
- `--slow-request-ms` logs completed requests at `WARN` with `slow=true` when total latency reaches the threshold. Client disconnects log `status=499` (`code="client_cancelled"`), and requests cut by drain expiry log `status=504` (`code="server_drain_timeout"`). `--stats-interval-secs` emits periodic rolling throughput and queue-peak summaries whenever traffic occurs.

CLI commands (`picurate-cpu`):

- `tokenize --model-dir <dir> --input-file <json> --output <json>`
- `preprocess --model-dir <dir> [--isa auto|avx2|avx-vnni|avx512f|avx512] (--image <path>... | --audio <path>...) --dump-dir <dir>`
- `encode --model-dir <dir> [--isa auto|avx2|avx-vnni|avx512f|avx512] [--ram] [--normalize] --input-file <json> --output <f32>`
- `bench --model-dir <dir> [--workloads auto|text|image|audio|image-dir] [--isa auto] [--threads 0] [--worker-groups 0] [--batch-size 1] [--backing ram] [--image-dir <dir>] [--format table|json|csv]`
- `serve [--embeddinggemma-dir <dir>] [--siglip2-dir <dir>] [--tagger-dir <dir>] [--isa auto|avx2|avx-vnni|avx512f|avx512] [--worker-groups 0] [--decode-threads 0] [--max-audio-seconds 30.0] [--log-format text|json] [--log-level info] [--slow-request-ms 0] [--stats-interval-secs 0] [--unix-socket <path>] --host 127.0.0.1 --port 8000`

Standalone packaging, static `musl` release tarballs, `systemd` units, and Docker Compose deployment instructions live in [native/README.md](../native/README.md).

Built-in benchmarking (`picurate-cpu bench`):

- Runs pure in-process benchmarks on a single packed model directory without Python or HTTP overhead.
- Supports comma-separated parameter sweeps over `--isa`, `--threads`, `--worker-groups`, `--batch-size`, `--backing` (`ram` or `mmap`), `--text-tokens`, `--seq-len`, `--soft-tokens`, and `--audio-seconds`.
- Generates deterministic synthetic text, image, and 16 kHz audio inputs, or reads real images from `--image-dir` (up to `--max-images`) to measure decode, resize, and forward throughput end-to-end.
- Measures multi-`WorkerGroup` concurrent throughput with NUMA-local weight replicas (`--concurrency 0` matches active groups; `--concurrency 1` measures single-stream latency).
- Reports `pre_ms`, `cmp_ms`, `p50_ms`, `p95_ms`, aggregate `tok/s`, `sample/s`, audio real-time factor (`xRT`), minor page fault rate, system CPU share, and RSS in Markdown `table` (default), `json`, or `csv` format on `stdout` while writing progress to `stderr`.

HTTP endpoints:

- `GET /health`: reports daemon status, active ISA, total threads, worker groups, decode threads, NUMA replicas, and live queue/decode gauges.
- `GET /readyz`: returns `HTTP 200` when accepting traffic. It returns `HTTP 503` in three cases: no worker group is alive (`"status": "degraded"`), the queue has no free slot, or the ingress budget has no free unit (`"status": "overloaded"`).
- `GET /metrics`: exposes Prometheus text counters, gauges, per-`(model, kind)` request/sample/token counters, and total-latency and compute-latency histograms (`picurate_cpu_request_duration_seconds` and `picurate_cpu_compute_duration_seconds`).
- `GET /v1/models`: reports loaded models, revisions, `precision` (`fp32` or `w8a8`), `database_model_id`, `dtype_name` and precision-qualified `bound_database_model_id` (`naflexvit_so400m_patch16_siglip.v2_webli:native-fp32@{patch_budget}` or `...:native-w8a8@{patch_budget}`), dimensions, `image_supported`, `audio_supported`, `max_audio_seconds`, and SigLIP2 logit parameters.
- `POST /v1/embeddings`: OpenAI-compatible JSON API supporting `"text"`, `"image_url"`, `"input_audio"` (`{"data": "<base64>", "format": "wav"}`), and `"audio_url"` (`"data:audio/...;base64,..."`) content parts (freely interleaved on `embeddinggemma-2`), `"encoding_format"` (`"float"` or `"base64"`), and `"normalize"` (boolean, default `true`; `false` returns raw unnormalized vectors for `picurate dedupe` and `picurate gui` Culling).
- `GET /v1/tagger/vocabulary`: returns the loaded `pixai-tagger-v1.0` vocabulary (`tags`, `tags_split`, `category_best_threshold`, `tags_best_threshold`, `model_id`, `precision`, `dtype_name`, `image_size`, `num_classes`).
- `POST /v1/tag`: tags one or more base64/data-URL images with `pixai-tagger-v1.0`. `"encoding_format"` selects `"sparse"` (default: tags with `prob >= score_floor`, default `0.05`, plus all 4 rating tags), `"probs_base64"` (base64 little-endian `f32[30877]`, used by `picurate tag --native-endpoint`), or `"caption"` (server-rendered caption text and tag entries). Accepts all `picurate tag` captioning options (`style`: `anima`/`sdxl`, `threshold`, `thresholds`, per-category `*_threshold`, `no_artist`, `override_artist_tag`, `rating`, `meta`, `resolution`, `prefix`, `always_first_tags`, `undesired_tags`, `tag_replacement`, `caption_separator`, plus `include_caption` and `include_scored`), either flat at top-level or nested under `"caption"`. An empty `override_artists` or `override_artist_tag` removes all artist tags; omitting it or passing `null` keeps predicted artists.

Request errors of `POST /v1/embeddings` and `POST /v1/tag` have the body `{"error": {"message", "type", "param", "code"}}`:

- If the body is not valid JSON, the server returns `HTTP 400`. The message starts with `invalid JSON body` and `param` is `null`. Invalid UTF-8 and a nesting depth of 128 levels or more are such errors.
- If a field has a value that the server cannot use, the server returns `HTTP 400` and `param` names the field.
- The server checks `model` before the other fields. A model that is not loaded gives `HTTP 404` with code `model_not_found`.
- If a JSON object has the same key more than one time, the server uses the last value.
- `/v1/embeddings` ignores unknown top-level fields, and a content part uses only the fields of its `type`. `/v1/tag` refuses an unknown field with `param` `caption`.

Python tools in `native/tools/` (run with `.venv/bin/python`):

- `golden.py` and `baseline.py`: generate local FP32 reference fixtures and PyTorch CPU latency baselines under `native/golden/`.
- `pack_model.py` and `calibrate.py`: calibrate W8A8 weights on GPU and pack FP32 or W8A8 model directories.
- `publish_hf.py`: generates Hugging Face Model Cards from packed `config.json` metadata (with privacy checks) and uploads W8A8 (`main` branch) or FP32 (`fp32` branch) directories in one atomic commit (`--dry-run` by default; `--upload --repo-id <ns/repo>` to publish).
- `check_r1.py`, `check_r2.py`, `check_r3.py`, `check_int8.py`, `check_daemon.py`, and `check_python_integration.py`: verify tokenizers, preprocessing, per-layer traces, INT8 cosine gates, daemon backpressure/timeouts/UDS/drain, and `picurate dedupe`/`picurate gui` integration.
- `check_tiers.py`: encodes fixed texts, synthetic images and synthetic audio on every ISA tier of the host and requires the same bits from every tier. It compares the outputs with golden samples in `native/golden/tiers/` (one directory for each file of weights); `--update` writes the samples. One host does not have all tiers: run it on an `AVX512-VNNI` host and on an `AVX-VNNI` host with the same golden directory.
- `shadow_compare.py`, `benchmark.py`, and `server_benchmark.py`: compare raw Euclidean distance geometry on image collections and measure latency, memory, and concurrent throughput.

## Validation targets

| Check | Reference | Target |
| --- | --- | --- |
| Tokenizer | Official `tokenizer.json` | Identical token IDs on 10,000 mixed strings |
| Image preprocessing | Official image processor | `u8` pixels differ by at most 1 |
| Audio preprocessing | `Gemma4AudioFeatureExtractor` | Log-Mel `f32` differs by at most `1e-5`, exact frame mask |
| FP32 per-layer traces | Official PyTorch FP32 hooks (same input features) | Max relative error `<= 1e-4` |
| FP32 final embedding | Official PyTorch FP32 golden | Cosine similarity `>= 0.99999` |
| W8A8 INT8 final embedding | FP32 engine | Mean cosine `>= 0.995`, minimum cosine `>= 0.98` |
| PixAI Tagger FP32 / W8A8 | PyTorch FP32 `ViTDetTagger` / FP32 engine | FP32 rel L2 `<= 1e-4`; W8A8 mean cosine `>= 0.9999`, Danbooru tag F1 `>= 0.99` |
| PixAI Tagger server captions | `src/picurate/tagger/captions.py` | Exact character-for-character match across `anima` and `sdxl` options |
| Determinism | Repeat run on same build across thread counts and micro-batch shapes | Bitwise identical output |
| ISA tiers | Every tier of the host on the same inputs, FP32 and W8A8 (`check_tiers.py`, crate tests) | Bitwise identical output |
| Golden samples | Raw outputs that `check_tiers.py --update` stored for the same weights | Bitwise identical output |

The W8A8 SigLIP2 cosine target applies to photographs and illustrations. Images with large uniform areas can score below `0.98` against FP32 on both `AVX2` and `AVX-512`. A draft map measured `0.9737` at 256 patches and `0.9583` at 64 patches. A two-colour synthetic image measured `0.8970` at 256 patches.

## Agreed future work

- Optional `AMX-INT8` kernels if future profiling on server CPUs justifies them.

## References

- [EmbeddingGemma 2 model card](https://ai.google.dev/gemma/docs/embeddinggemma/model_card_2)
- [google/embeddinggemma-2 config.json](https://huggingface.co/google/embeddinggemma-2/raw/main/config.json)
- [Gemma vision understanding: token budgets](https://ai.google.dev/gemma/docs/capabilities/vision)
- [EmbeddingGemma paper (v1 model)](https://arxiv.org/abs/2509.20354)
- [google/siglip2-so400m-patch16-naflex](https://huggingface.co/google/siglip2-so400m-patch16-naflex)
- [SigLIP 2 paper](https://arxiv.org/abs/2502.14786)
