# Native CPU inference engine

## Goal and scope

The `picurate-cpu` crate in `native/` computes text and image embeddings on x86-64 CPUs for EmbeddingGemma 2 and SigLIP2 NaFlex. General LLM runtimes optimize autoregressive token decoding. Embedding inference runs prefill only, with bidirectional attention and sequence pooling.

- Minimum ISA: `x86-64-v3` (`AVX2` + `FMA`).
- Four runtime SIMD paths: `AVX2` FP32, `AVX512F` FP32, `AVX2` INT8, and `AVX512-VNNI` INT8.
- Precision: FP32 end-to-end, or W8A8 INT8 for linear layers and attention `QK^T`/`PV` with FP32 norms, RoPE, softmax state, pooling, and heads.
- Inputs: text and images.
- Outputs: L2-normalized 768-element vectors for EmbeddingGemma 2 (with MRL truncation to 512, 256, or 128 elements) and 1152-element vectors for SigLIP2.

Out of scope: text generation, KV caches, GPUs, ARM, pre-AVX2 x86 CPUs, training, and video.

## Ground truth

Google's official model releases define the numerical specification: `google/embeddinggemma-2` for EmbeddingGemma 2 and `google/siglip2-so400m-patch16-naflex` for SigLIP2 NaFlex. In this repository, `src/picurate/common/siglip_image.py` and `src/picurate/common/siglip_text.py` implement the SigLIP2 reference towers. If this document and the official implementation disagree, the official implementation wins.

## EmbeddingGemma 2 specification

The text-only configuration has about 270 million parameters. The full text-and-vision configuration has about 440 million parameters. Do not run EmbeddingGemma 2 in FP16 because activations overflow.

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
| Output head | Final RMSNorm, linear projection 512 to 768 without bias, masked mean pool, L2 normalize |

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

Key model rules:

- The engine scales gathered token embeddings by `sqrt(512)` before PLE and layer 0.
- The PLE module computes `RMSNorm(reshape(proj(inputs_embeds) / sqrt(512), (..., 24, 512)))` once per batch.
- Each text layer applies `g = post_norm(proj(gelu_tanh(gate(h)) * ple_i))` and finishes with `(h + g) * layer_scalar`.
- Mean pooling includes prompt tokens, `<bos>`, `<eos>`, BOI, EOI, and image soft tokens, and excludes padding.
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
| Output | 1152-element L2-normalized vector | 1152-element L2-normalized vector |

Zero-shot classification scores follow `sigmoid(cosine * exp(logit_scale) + logit_bias)`.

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

`native/tools/pack_model.py` converts pinned HuggingFace checkpoints into self-contained model directories under `native/models/<name>/`. Each directory contains three standard files:

- `model.safetensors`: pre-packed tensor weights in standard `safetensors` format, with the header padded so tensor data starts on a 64-byte boundary.
- `config.json`: model kind, precision (`fp32` or `w8a8`), source repository, revision, tower geometry, and SigLIP2 logit parameters.
- `tokenizer.json`: the HuggingFace tokenizer definition loaded directly by the `tokenizers` crate.

Offline weight layouts in `model.safetensors`:

- 2-D embedding and position lookup tables remain row-major `F32`.
- FP32 linear weights store `<name>.fp32_packed` (`F32`) in 16-column panels `[out_dim / 16, in_dim, 16]`.
- W8A8 INT8 linear weights store `<name>.int8_packed` (`I8`) in 16-column VNNI panels `[out_dim / 16, in_dim / 4, 16, 4]` alongside `.weight_scale`, `.weight_colsum`, and optional `.smooth_inv` (`F32`).

Both `AVX2` and `AVX512` load the exact same packed `model.safetensors` files with zero runtime repacking. CLI commands map `model.safetensors` read-only via `mmap` by default (`--ram` opts into RAM loading). The HTTP server loads `model.safetensors` into a 2 MiB-aligned anonymous mapping backed by Linux Transparent Huge Pages (`MADV_HUGEPAGE` and `MADV_POPULATE_WRITE`) and drops the file page cache via `POSIX_FADV_DONTNEED`.

## SIMD architecture and kernels

The binary compiles for the `x86-64-v3` baseline and dispatches at kernel entry through `#[target_feature]` functions parameterized by two Rust traits: `FloatIsa` (`Avx2F32`, `Avx512F32`) and `Int8Isa` (`Avx2Int8`, `Avx512VnniInt8`). Users can select `--isa auto` (default runtime CPUID detection), `--isa avx2`, or `--isa avx512`. If the host CPU lacks `AVX512F` (or lacks `AVX512-VNNI` for a W8A8 model when `--isa avx512` is requested), startup fails with an explicit error.

| Path | Linear GEMM microkernel | Attention QK microkernel | Attention PV microkernel |
| --- | --- | --- | --- |
| `AVX2` FP32 | 6 rows x 16 cols (`2 x ymm`) | 4 queries x 16 keys | 4 queries x 16 dims |
| `AVX512F` FP32 | 6 rows x 32 cols + 6 x 16 tail (`zmm`) | 8 queries x 16 keys | 8 queries x 32 dims |
| `AVX2` INT8 | 5 rows x 16 cols (precomputed `|x|` + `vpsignb` + `vpmaddubsw` + `vpmaddwd`) | 4 queries x 16 keys (precomputed `|q|`, `s8 x s8`) | 4 queries x 16 dims (precomputed `|p|`, `(p_u8 ^ 0x80) x s8 + 128 * colsum(V)`) |
| `AVX512-VNNI` INT8 | 8 rows x 32 cols + 8 x 16 tail (`vpdpbusd`, `u8 x s8 - 128 * colsum(W)`) | 8 queries x 16 keys (`u8 K x s8 Q`) | 6 queries x 32 / 16 dims (`u8 P x s8 V`) |

Why `AVX2` INT8 uses precomputed `|x|` + `vpsignb`:

- Symmetric signed weights and activations lie in `[-127, 127]`.
- Quantization precomputes `|x|`, `|q|`, and `|(p_u8 ^ 0x80)|` once per row, offloading `vpabsb` from saturated vector ALU ports.
- `vpmaddubsw(|x|, sign(w, x))` sums adjacent byte products up to `2 * 127 * 127 = 32,258 <= 32,767`, so `i16` lanes never saturate.
- For PV, `p_u8 ^ 0x80` shifts unsigned probabilities `[0, 255]` into `[-128, 127]`; the max pair sum `2 * 128 * 127 = 32,512 <= 32,767` also avoids `i16` saturation, and `128 * colsum(V)` restores the exact dot product.

Shared execution mechanisms:

- Linear layers share one 2-D `(row_bands x n_chunks)` Rayon scheduler across FP32 and INT8, so both large batches and short single-query requests parallelize across cores.
- Linear layers block output panels for L2 cache locality (`NC = 8` panels in FP32) and unroll K-loops with software prefetch.
- Fused multi-projection calls (`linear_fused`) pack or quantize input activations once across Q/K/V or gate/up projections.
- Norms (RMSNorm and LayerNorm), `gelu_tanh`, RoPE, row-max, fast polynomial `exp`, and online-softmax rescaling all run vectorized through `FloatIsa` on both `AVX2` and `AVX512F`.
- Attention uses blocked online softmax (32-query x 32-key tiles) with structured sliding-window and validity-mask tile skipping, prepacked K/V panels per head, and parallel `(head, batch, query_block)` scheduling.
- EmbeddingGemma 2 text attention stacks query heads that share a KV head into one query block before scanning packed K/V panels.

## Quantization

`native/tools/calibrate.py` runs GPU-accelerated W8A8 calibration in PyTorch with `torch.compile` and feeds `pack_model.py --quantize w8a8` directly without intermediate JSON weight files.

- The calibrator caches pinned Parquet shards from `nlphuji/flickr30k`, `HuggingFaceM4/COCO`, and multilingual `wikimedia/wikipedia` locally. It samples disjoint calibration and holdout sets across those local shards.
- Each projection group searches SmoothQuant `alpha` over `[0.0, 0.6]` with dead-channel damping, 16-step per-channel weight clipping, and Block-Cholesky GPTQ with a per-row MSE gate.
- Pre-norm groups (`qkv`, `gate_up`, and `fc1`) fold `smooth_inv` offline into the preceding `RMSNorm` or `LayerNorm` weights, omitting runtime `.smooth_inv` tensors and multiplications.
- Internal transformer linear groups use symmetric per-output-channel INT8 weights and dynamic per-token INT8 activations.
- Token embedding tables, EmbeddingGemma 2 patch/vision/output projections, the SigLIP2 text head, and the SigLIP2 MAP pooling head remain FP32.
- On W8A8 models, attention `QK^T` subtracts the per-head key mean (`smooth_k`), quantizes keys per 16-key panel and queries per row, fuses online-softmax row `exp` with dynamic per-block `u8` probability quantization, and runs INT8 `PV` over 32-key blocks.

## Image decoding and preprocessing

`decode_image` inspects image header dimensions with `image::ImageReader::into_dimensions` and enforces pixel and allocation limits via `image::Limits` before decoding RGB8 pixels.

- Uint8 RGB resizing uses `fast_image_resize` with AVX2 convolution kernels, invoked in two 1-D passes to match reference intermediate `u8` rounding order: horizontal-first `CatmullRom` for EmbeddingGemma 2 (matching Torchvision bicubic antialias) and Pillow pass-ordered `Bilinear` for SigLIP2 NaFlex.
- SigLIP2's 16 x 16 x 1152 `f32` position-embedding grid resizes per spatial shape with antialiased FP32 bilinear interpolation (`resize_f32_bilinear_aa_hwc`) and caches results within each batch.

## Runtime, CLI, and HTTP API

A process-wide Rayon worker pool initializes from `--threads` (`0` binds one worker per physical core through `hwloc2`). Workers reuse bounded thread-local activation scratch (`ScratchVec`, 64 MiB cap per thread).

CLI commands (`picurate-cpu`):

- `tokenize --model-dir <dir> --input-file <json> --output <json>`
- `preprocess --model-dir <dir> [--isa auto|avx2|avx512] --image <path>... --dump-dir <dir>`
- `encode --model-dir <dir> [--isa auto|avx2|avx512] [--ram] [--normalize] --input-file <json> --output <f32>`
- `serve --embeddinggemma-dir <dir> --siglip2-dir <dir> [--isa auto|avx2|avx512] [--siglip-seq-len 1024] [--max-batch-size 8] [--batch-window-ms 2] --host 127.0.0.1 --port 8000`

HTTP endpoints:

- `GET /health`: returns `{"status": "ok", "isa": "...", "threads": N, "max_batch_size": B, "batch_window_ms": W}`.
- `GET /v1/models`: reports loaded models (`embeddinggemma-2`, `siglip2-so400m-patch16-naflex`), revisions, supported dimensions, `image_supported`, SigLIP2 `patch_budget`, and SigLIP2 `logit_scale`/`logit_bias`.
- `POST /v1/embeddings`: OpenAI-compatible JSON API accepting string, string-array, or multimodal `text`/`image_url` (base64 or `data:` URL) content-part inputs. Text-only requests coalesce into micro-batches per model; image and multimodal requests run on dedicated per-model heavy queues.

Python tools in `native/tools/` (run with `.venv/bin/python`):

- `golden.py` and `baseline.py`: generate local FP32 reference fixtures and PyTorch CPU latency baselines under `native/golden/`.
- `pack_model.py`: packs FP32 or `--quantize w8a8` model directories under `native/models/`.
- `calibrate.py`: calibrates W8A8 SmoothQuant, weight clipping, GPTQ, and Pre-Norm folding on GPU and verifies holdout cosine gates.
- `check_r1.py`, `check_r2.py`, `check_r3.py`, and `check_int8.py`: verify tokenizers, preprocessing, per-layer traces, final embeddings, determinism, HTTP validation, and INT8 cosine gates (`--isa {auto,avx2,avx512}`).
- `benchmark.py` and `server_benchmark.py`: measure fixed-shape speedups, startup time, `AnonHugePages` residency, latency percentiles, and concurrent throughput.

## Validation targets

| Check | Reference | Target |
| --- | --- | --- |
| Tokenizer | Official `tokenizer.json` | Identical token IDs on 10,000 mixed strings |
| Image preprocessing | Official image processor | `u8` pixels differ by at most 1 |
| FP32 per-layer traces | Official PyTorch FP32 hooks (same input pixels) | Max relative error `<= 1e-4` |
| FP32 final embedding | Official PyTorch FP32 golden | Cosine similarity `>= 0.99999` |
| W8A8 INT8 final embedding | FP32 engine | Mean cosine `>= 0.995`, minimum cosine `>= 0.98` |
| Determinism | Repeat run on same build and ISA | Bitwise identical output |

## Agreed future work

- Multi-CCD and multi-socket NUMA worker groups with per-node weight replicas.
- Split-KV parallelization for single long-context text requests.
- Shadow comparison against the Python encoders on real image collections before repository database integration.
- Optional `AVX-VNNI` (256-bit VNNI), `AMX-INT8`, and EmbeddingGemma 2 audio conformer support if profiling and workflow needs justify them.

## References

- [EmbeddingGemma 2 model card](https://ai.google.dev/gemma/docs/embeddinggemma/model_card_2)
- [google/embeddinggemma-2 config.json](https://huggingface.co/google/embeddinggemma-2/raw/main/config.json)
- [Gemma vision understanding: token budgets](https://ai.google.dev/gemma/docs/capabilities/vision)
- [EmbeddingGemma paper (v1 model)](https://arxiv.org/abs/2509.20354)
- [google/siglip2-so400m-patch16-naflex](https://huggingface.co/google/siglip2-so400m-patch16-naflex)
- [SigLIP 2 paper](https://arxiv.org/abs/2502.14786)
