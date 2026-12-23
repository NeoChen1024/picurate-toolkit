# Native CPU inference engine: design and experiment plan

2026-12-21

## Goal and scope

Motivation: PyTorch inference on CPU is extremely slow for this workload. This engine exists to produce the same
embeddings on CPU in a fraction of the time, for batch encoding and interactive queries.

Build a CPU-only engine that does one thing: produce text and image embeddings on x86-64 for EmbeddingGemma 2
(primary) and SigLIP2 NaFlex (secondary), faster than general-purpose runtimes. vLLM, SGLang and llama.cpp are built
around decode; embedding is prefill-only, with bidirectional attention and pooling.

- ISA: AVX2 + FMA minimum (Haswell / Zen 1 and newer). Optional faster paths: AVX-VNNI, AVX512-VNNI, AMX-INT8.
- Precision: W8A8 INT8 for linear layers and attention QK^T/PV (FP32 dequant and accumulation); FP32 for softmax, norms, RoPE, pooling and output head.
- Inputs: text (incl. code) and images. Audio is undecided; keep the encoder interface open for it.
- Output: L2-normalized vectors; 768-d for EmbeddingGemma 2 with MRL truncation to 512 / 256 / 128 (re-normalized), 1152-d for SigLIP2 so400m.

Non-goals: text generation, KV cache, decode, sampling; GPUs, ARM, pre-AVX2 x86; training or fine-tuning; video (revisit later).

## Ground truth and working rules

Google's official implementations are the spec. For EmbeddingGemma 2, the reference is the official
`google/embeddinggemma-2` release; for SigLIP2 NaFlex, it is Google's official implementation. In this repository,
`src/picurate/common/siglip_image.py` and `src/picurate/common/siglip_text.py` implement the SigLIP2 towers following
the official implementation and are the Python reference for the engine. When this doc and the official code
disagree, the code wins; update this doc.

1. Every numeric change needs a golden test against the official implementation before it lands.
2. Build the FP32 path first. Quantized and SIMD paths are compared against it.
3. Decide the quantization scheme with fake-quant in PyTorch before writing INT8 kernels.
4. Benchmark every kernel change. Record CPU model, ISA path, thread count and shapes.
5. No ISA path beyond AVX2 until the FP32 engine passes the R4/R5 benchmark gates.
6. Hot path: no heap allocation, no locks beyond the per-layer barrier.

Resolved against the official implementation (R0):

- [x] Full-attention layers use full-head default RoPE (`rope_type=default`, theta 1,000,000, `head_dim=512`); sliding layers use theta 10,000, `head_dim=256`. No partial RoPE, and K/V have separate projections (no K = V weight sharing). Attention scaling is `1.0` on every layer, after QK/V RMS-norm.
- [x] QK-norm and V-norm are present: RMSNorm per head; Q/K have a learned scale initialized to ones (`x * w`), V is scale-free (`with_scale=False`). All run in FP32 before RoPE (Q/K) or attention (V).
- [x] RMSNorm is `x * rsqrt(mean(x^2) + eps) * w` (not `x * (1 + w)`), computed in FP32 with `eps=1e-6`. Input token embeddings are scaled by `sqrt(hidden_size) = sqrt(512)`; the PLE projection is scaled by `1/sqrt(512)`; each encoder layer ends with a `layer_scalar` buffer (ones).
- [x] PLE (projection-only): `per_layer_inputs = RMSNorm_learned(reshape(per_layer_model_projection(inputs_embeds) / sqrt(512), (..., 24, 512)))`; it is computed once from the scaled input embeddings. In each layer, after the attention residual and MLP residual: `residual = hidden_states; g = gelu_tanh(per_layer_input_gate(hidden_states)) * per_layer_inputs[:, :, i, :]; g = post_per_layer_input_norm(per_layer_projection(g)); hidden_states = (residual + g) * layer_scalar`. MLP is `down_proj(gelu_tanh(gate_proj(x)) * up_proj(x))`; the layer uses pre/post attention and pre/post feed-forward RMSNorm like Gemma 4.
- [x] `embedding_projection` is `nn.Linear(512, 768, bias=False)` with no activation. The official path projects each token after the final RMSNorm and then mean-pools; because it has no bias/activation, pooling before projecting is algebraically equivalent in FP32.
- [x] Prompt tokens, BOS and EOS all count in mean pooling: the official embedding pipeline's mean pooling uses the `attention_mask` over all non-padding positions with `include_prompt=True`; the tokenizer adds `<bos>` (id 2) and `<eos>` (id 1); query/document prompt text is prepended before tokenization. Image template tokens and image soft tokens are valid and included; padding is excluded.
- [x] Vision tower: 16 blocks, all full bidirectional attention over each image's valid patches (no local/global mix; `global_head_dim` is not used by vision), 12 heads MHA with `head_dim=64`, attention scaling `1.0`. MLP is gated with `gate_proj`/`up_proj`/`down_proj` and `gelu_pytorch_tanh`; all vision linears have `bias=False` (`use_clipped_linears=false`); QK-norm has learned scale, V-norm is scale-free.
- [x] Vision axial RoPE: `head_dim=64` is split into two 32-channel halves, one for coordinate 0 (x) and one for coordinate 1 (y); each axis has 16 frequency pairs (`inv_freq = 1 / (100 ** (arange(0, 32, 2) / 32))`), laid out as `[x, x, y, y]` across the 64 dimensions. Patch coordinates in `image_position_ids` are `(x, y)` and the learned table is `(2, 10240, 768)` with x/y embeddings summed.
- [x] Vision patch embedder and projector after 3x3 pooling: patch pixels in `[0, 1]` are transformed by `2 * (x - 0.5)` then `Linear(768, 768, bias=False)` plus learned position embeddings (padding positions zeroed); the pooler averages valid 3x3 patch groups and multiplies by `sqrt(768)` in FP32. `EmbeddingGemma2MultimodalEmbedder` then applies scale-free RMSNorm(768) and `Linear(768, 512, bias=False)`; `standardize=false` means no post-pooler standardization.
- [x] Image processor: `Gemma4ImageProcessor` with `patch_size=16`, `pooling_kernel_size=3`, `resample=BICUBIC` (antialiased; `resample=3`), `do_rescale=true` by `1/255`, `do_normalize=false` (`image_mean=0`, `image_std=1`), `do_convert_rgb=true`. For `max_patches = max_soft_tokens * 9`: `factor = sqrt(max_patches * 16^2 / (H*W))`, `target_h = floor(factor * H / 48) * 48`, `target_w = floor(factor * W / 48) * 48`, with the zero-dimension edge cases in `get_aspect_ratio_preserving_size`; actual soft tokens = valid patches `// 9` and can be below the budget. Patches are row-major, padded to `max_patches` with zero pixels and `(-1, -1)` positions. The official fast torchvision processor and PIL processor differed by at most one 1/255 step on our test images; the golden uses the release stack's default processor.
- [x] Vision token budget is selected per call with `processor(images=..., max_soft_tokens=budget)` or `processing_kwargs={"image": {"max_soft_tokens": budget}}`; allowed values are `70, 140, 280, 560, 1120` (default 280). `max_patches = 9 * budget`; actual soft tokens are `floor(target_h / 16) * floor(target_w / 16) // 9`.
- [x] Image input template: the tokenizer adds `<bos>` (2) at the start and `<eos>` (1) at the end. Each `<|image|>` placeholder (258880) expands to `<|image>` BOI (255999) + N copies of `<|image|>` (258880) + `<image|>` EOI (258882), where N is that image's actual soft-token count; an image-only input creates one such block. BOI, EOI and image soft tokens all have attention mask 1 and are included in mean pooling. Batches are right-padded; padding is masked out.

## Model summary

Text-only is about 270M parameters; text + image about 440M. Values come from `config.json` and the model docs; confirm them against the code.

Text encoder (bidirectional, Gemma 4 based):

| Item | Value |
| --- | --- |
| Layers | 24; full attention at 5, 11, 17, 23; sliding elsewhere |
| Hidden / FFN | 512 / 2048, gated FFN, `gelu_pytorch_tanh` |
| Q heads | 4 |
| Sliding layers | 2 KV heads, head\_dim 256, RoPE theta 10,000 |
| Full layers | 1 KV head, head\_dim 512, RoPE theta 1,000,000 |
| Sliding mask | `abs(q - k) <= 512` (symmetric, 1024 wide) |
| Norm / scaling | RMSNorm `x*w`, eps 1e-6; learnable QK-norm, scale-free V-norm; attention scaling 1.0 |
| PLE | projection-only, width 512, derived from input embeddings |
| Vocab | 262,144; table 262,144 x 512, gather only |
| Context | 8,192 tokens |
| Special tokens | pad 0, eos 1, bos 2 |
| Output head | final norm, projection 512 to 768, masked mean pool, L2 normalize (FP32) |

Vision tower:

| Item | Value |
| --- | --- |
| Layers | 16 |
| Hidden / FFN | 768 / 3072, `gelu_pytorch_tanh` |
| Heads | 12 (MHA), head\_dim 64, attention scaling 1.0; learnable QK-norm, scale-free V-norm |
| Patches | 16 x 16; gated MLP; each 3 x 3 valid block averaged into one soft token; all 16 layers full attention |
| Position | axial RoPE, theta 100; 32/32 channels for coordinates (x, y) |
| Token budget | max 70 / 140 / 280 (default) / 560 / 1120; max patches = 9 x budget; actual soft tokens <= budget |
| Projector | scale-free RMSNorm(768) then Linear(768 -> 512, bias=False), no activation; `standardize=false` |
| Special tokens | image 258880, boi 255999, eoi 258882; template [BOS, BOI, N image tokens, EOI, ..., EOS] |

Audio (deferred): 12-layer conformer-style tower, hidden 1024, 8 heads, conv kernel 5, chunked local attention (left context only), logit cap 50, SiLU, clipped linears. Input is 16 kHz mono at 25 tokens/s; about 300M parameters.

Prompts apply to text only; images take no prefix.

- Query: `task: search result | query: {text}`. Other tasks: question answering, fact checking, code retrieval, classification, clustering, sentence similarity.
- Document: `title: {title or none} | text: {text}`.

Do not run in FP16: activations overflow. Expect large activation outliers.

## Cost model

An image at the default budget costs about as much as six or seven 512-token text chunks. Figures are estimates from config shapes, assuming max patch count, full attention in every vision layer, and a range for gated vs plain vision MLP.

Text encoder linear layers: about 120M MAC (0.24 GFLOP) per token, plus PLE.

| Input | Linear (TFLOP) | Attention (TFLOP) | Total (TFLOP) |
| --- | --- | --- | --- |
| Text, 512 tokens | 0.12 | 0.03 | 0.15 |
| Text, 8,192 tokens | 1.9 | 2.9 | 4.8 |
| Image, budget 70 (630 patches) | 0.14-0.19 | 0.02 | 0.2 |
| Image, budget 140 (1,260 patches) | 0.28-0.38 | 0.08 | 0.4 |
| Image, budget 280 (2,520 patches) | 0.57-0.76 | 0.31 | 1.0 |
| Image, budget 560 (5,040 patches) | 1.1-1.5 | 1.25 | 2.6 |
| Image, budget 1120 (10,080 patches) | 2.3-3.0 | 5.0 | 7.7 |

Image rows cover the vision tower only; the text-encoder pass over 280 soft tokens adds about 0.08 TFLOP.

- Long text and high-budget images are bound by attention, not GEMM. Most long-text attention cost is in the 4 full-attention layers.
- Once GEMMs are INT8, FP32 vision attention takes about half the time at budget 280.
- Short text queries are bound by streaming about 130 MB of INT8 text weights from DRAM. Micro-batch them.
- Rough planning figure: a 16-core AVX2 desktop at budget 280 handles 1-2 images/s.

## Architecture

Every request becomes one packed token sequence for the text encoder; images pass through the vision tower first.

```
request
 |- text  -> tokenizer + prompt template -----------------------------+
 |- image -> decode -> resize -> patchify -> ViT (16L) -> 3x3 pool -> proj -+
                                                                      v
   splice soft tokens at <|image|>  (BOI + N image tokens + EOI)
   -> packed varlen batch [T_total x 512], cu_seqlens, no padding
   -> embedding gather -> PLE -> 24 encoder layers -> final norm
   -> projection 512->768 -> masked mean pool -> L2 normalize
   -> optional MRL truncate + re-normalize
```

- `ModalityEncoder` interface: input to soft tokens `[n x 512]`. Vision now, audio later. Nothing outside the encoder knows the modality.
- Varlen packing everywhere: linear layers run on concatenated tokens; only attention sees sequence or image boundaries.
- Cost-based batcher: batch by estimated FLOPs (see Cost model), not request count. Separate queues for text and images so image bursts do not stall text queries.
- Pipelining: preprocessing, vision tower and text encoder work on different batches at the same time.

Scheduling modes:

- Throughput: each thread owns a block of 32-64 tokens and computes the full N of every GEMM, so per-token epilogues fuse completely. One barrier per layer, between writing K/V and attention.
- Latency (few tokens): split N across threads, with a barrier before each row-wise op. Add a micro-batch window of a few ms for queries.

## Quantization

Linear layers in both towers are W8A8. Everything numerically sensitive stays FP32.

| Tensor | Format |
| --- | --- |
| Linear weights (incl. PLE projection) | INT8 symmetric, per output channel |
| Linear inputs | INT8 symmetric, per-token dynamic, stored as u8 (`s8 XOR 0x80`) |
| Residual, norms, softmax, RoPE, pooling, output head | FP32 |
| Attention QK^T | INT8 per query row x per 16-key panel (AVX512 VNNI) |
| Attention PV | INT8 u8 P x s8 V per 32-key block / output dim (AVX512 VNNI); FP32 dequant/accumulate |
| Embedding table | FP32 (gather only) |
| Vision patch embedding | FP32 (fallback) |

- Compensation for the u8 shift: `y = (acc - 128*colsum(W)) * s_a * s_w`, with `colsum` precomputed per output channel.
- Quantize inside the previous op (norm or GEMM epilogue) while the row is in L1.
- Smoothing (SmoothQuant style): scale weights by `s` offline; multiply activations by `1/s` in the runtime quantization pass. Do not fold into earlier layers; V-norm or K = V would break the fold.
- Sensitivity sweep: quantize one layer at a time and measure final-embedding cosine. Layers that miss targets fall back to FP32. Check first: text `down_proj`, vision patch embedding, first and last vision layers, vision projector.
- Calibration data: multilingual text incl. Traditional Chinese, code, photos, screenshots, document images, at several lengths and budgets.
- Current W8A8 implementation: SmoothQuant (`alpha=0.5`) is calibrated per projection group, with one shared `smooth_inv` vector per fused QKV or gate/up group. `native/tools/fake_quant.py` calibrates and verifies the PyTorch fake-quant model and writes the frozen `native/quant/{embeddinggemma2,siglip2}.w8a8.json` configs. Internal transformer/tower linear groups are quantized; token embedding tables, EmbeddingGemma 2 embedding/vision projections and patch embedding, SigLIP2 text head and vision attention-pool head stay FP32. The PyTorch fake-quant check on fixed shapes gives minimum cosine `0.9984` (EmbeddingGemma 2) and `0.9975` (SigLIP2), above the `0.995/0.98` mean/min targets. `native/tools/check_int8.py` verifies Rust INT8 final embeddings against FP32 and bitwise repeatability.
- Blob support: `pack_model.py --quant-config ...` writes mixed INT8/FP32 blobs (`*.int8.bin`). Quantized linear weights have four tensors: `<name>.int8_packed` (`i8`, 64-byte aligned), `.weight_scale` (`f32` per output channel), `.weight_colsum` (`f32` per output channel), and `.smooth_inv` (`f32` per input channel); fallback layers keep their FP32 tensor.
- INT8 attention (SageAttention-style QK^T + CPU INT8 PV): Q is quantized per query row (symmetric s8, dynamic scale); K is smoothed by subtracting the per-head mean over valid keys (`smooth_k`; the shift adds a per-query constant to all logits and cancels in softmax) and quantized per 16-key panel to unsigned u8 with offset 128. QK^T uses AVX512 `_mm512_dpbusd_epi32` with K as u8 and Q as s8; `128 * sum(Q_i8)` is a per-query row constant subtracted before multiplying by the row/panel scales. K panels are packed once per head (per sequence) and reused across query blocks. For PV, online-softmax probabilities are quantized per query row and key block to non-negative u8 (dynamic scale = row block max / 255), and V is quantized per 32-key block and output dim to symmetric s8 with per-dim scale; `u8 P x s8 V` runs with `_mm512_dpbusd_epi32` and FP32 dequant/accumulation. V panel packing (including the `head_dim=72` -> padded 80 tail) is done once per head/sequence. The ablation on NeoPortable compared P-only, V-only, P+V, V smoothing, global V scales, and fixed 1/255 P scale: all variants stayed within about `0.0005` cosine of the current INT8 QK-only baseline; with the fused AVX512 softmax/P-quant and 6x32 PV kernels, `native/tools/check_int8.py` gives `text_long` `0.998310`, `image_budget_280` `0.999779`, `image_seq_1024` `0.996725`, `image_seq_256` `0.998957` (mean `0.998443`). V smoothing and global scales gave no accuracy benefit here and are omitted. Softmax/LSE remain FP32; SageAttention's GPU FP16/FP8 PV does not map directly to CPU.
- Weight-only formats (W4A16 etc) are out of scope: prefill is compute-bound.

## Kernels

The INT8 GEMM path is AVX512 VNNI only; CPUs without AVX512 VNNI use the existing AVX2+FMA FP32 path. There is no AVX2 INT8 path and no separate FP32 AVX512 path.

| Option | Multiply-port uops per 32 MAC | Peak vs FP32 FMA | Cost |
| --- | --- | --- | --- |
| A. u8 activation x 7-bit weight, then `vpmaddwd` | 2 | \~2x | 1 bit of weight precision |
| B. s8 x s8 with `vpsignb` | 3 | \~1.33x | extra uop |
| C. 7-bit activation x s8 weight | 2 | \~2x | 1 bit of activation precision |
| VNNI `vpdpbusd` (no saturation) | 1 | \~4x | needs AVX-VNNI or AVX512-VNNI |

Port counts assume Skylake-class cores; measure on Zen. Default: A on AVX2, full 8-bit on VNNI. Compare A and C in fake-quant (R6, only if the FP32 benchmark gate calls for quantization).

GEMM:

- Weight layout `[N/16][K/4][16 cols][4 k]`: one zmm holds 16 output channels x 4 consecutive k bytes. Broadcast 4 activation bytes with `_mm512_set1_epi32` and use `_mm512_dpbusd_epi32` (u8 activation x s8 weight); the u8 offset 128 is removed by `128 * colsum(W)` in the FP32 epilogue.
- Current register tile: 6 tokens x 16 output channels; tune wider N/M tiles and N-panel/row scheduling against memory bandwidth and cache behaviour.
- s32 accumulators; K <= 4304 cannot overflow.
- Pre-pack weights offline into the INT8 blob; the original FP32 checkpoint remains the source for alternative quantization configs.

Epilogue fusion:

- QKV as one GEMM: dequant, QK-norm, RoPE, write Q/K/V.
- Gate + up as one GEMM with interleaved columns: `gelu_tanh(g) * u`, absmax, quantize for `down`.
- O and down: post-norm, residual add, next pre-norm, quantize.
- `gelu_tanh(x) = x * sigmoid(2*sqrt(2/pi) * (x + 0.044715*x^3))`: one vectorized exp.

Attention:

- Mask = per-sequence block-diagonal AND band (`abs(i - j) <= 512` on sliding layers). Skip tiles outside it.
- GQA: stack Q heads that share a KV head as extra rows (2 per KV head on sliding layers, 4 on full layers).
- Text: flash-style online softmax in FP32; size K/V tiles for L2.
- Vision: one head’s K/V at 2,520 patches is about 645 KB in FP32, so it stays in L2. Materialize full score rows per query block and run an exact softmax.
- INT8 QK^T uses per-row Q scales, per-16-key-panel K scales, u8 K with `_mm512_dpbusd_epi32` and a per-query-row `128 * sum(Q_i8)` correction; queries are tiled 8 rows x 16 keys.
- On the INT8 path, the softmax row pass is fused with u8 probability quantization in one AVX512 16-wide exp pass: per-row P scale comes from `exp(block_max - new_max)`, so no FP32 P is written or rescanned. PV uses `micro_6x32_vnni_pv` / `micro_6x16_vnni_pv` with u8 P x s8 V, dequantized and accumulated into FP32, and fuses the online-softmax `alpha` rescale into the PV epilogue (`out = fma(out, alpha, contrib)`). 72-dim SigLIP2 heads pad to 80 output dims with masked output stores. V is prepacked per head/sequence once, parallelized for text. FP32 PV remains for FP32 models and the attention pool, using 8-query x 32-dim AVX512F tiles on VNNI CPUs and the AVX2 4x16 fallback otherwise.
- INT8 image towers flatten `(head, batch, query-block)` attention jobs over shared prepacked K/V buffers so 12/16-head towers can use all worker cores (and fall back to `(head, batch)` packing parallelism); text prepacks K/V in parallel panels/blocks and flattens `(head, query-block)` jobs.

## Image preprocessing

Preprocessing must match the official image processor exactly; otherwise embeddings drift before the model runs. EmbeddingGemma 2 uses an aspect-ratio-preserving BICUBIC resize to multiples of `pooling_kernel_size * patch_size = 48` with antialiasing, rescale `1/255`, no normalize, and patch size 16; SigLIP2 uses the NaFlex binary search to multiples of 16 with bilinear resampling. The Rust engine reproduces the official processors' uint8 pixels on the R0 fixtures; the R0/R3 tools dump and verify both models' processed pixels before the tower runs.

1. Read the official processor source and implement its budget-to-grid mapping, aspect-ratio handling, resampling filter, antialias, rounding to patch multiples and normalization.
2. Golden-test pixel tensors on their own, before testing the vision tower.
3. Decode JPEG with libjpeg-turbo. For large photos, try DCT-scaled decoding (1/2 to 1/8). Keep it only if embedding cosine against the official path stays on target.
4. Handle EXIF orientation, alpha, CMYK, grayscale and 16-bit PNG the same way the official pipeline does.
5. Treat images as untrusted: cap pixel count and file size, and decode in a separate process or sandbox.

## Second model: SigLIP2 NaFlex

SigLIP2 NaFlex (e.g. `google/siglip2-so400m-patch16-naflex`) reuses most of the engine: GEMM, quantization, attention core, threading, batching, image decode and the test harness. It needs its own block variant, preprocessing, pooling and quantization study. The reference is Google's official implementation; in this repo, `src/picurate/common/siglip_image.py` and `src/picurate/common/siglip_text.py` implement the towers.

| Item | Vision tower | Text tower |
| --- | --- | --- |
| Layers | 27 | 27 |
| Hidden / MLP | 1152 / 4304, plain MLP (fc1, act, fc2) | same |
| Heads | 16 (MHA), head\_dim 72 | same |
| Norm | pre-norm LayerNorm | same, plus final LayerNorm |
| Linears | all with bias | all with bias |
| Position | learned 16x16 grid, bilinearly resized per image (antialias) | learned absolute, 64 positions |
| Input | Linear patch embedding over flattened 16x16x3 patches; at most `max_num_patches` (default 256) | Gemma tokenizer, vocab 256,000; lowercased; padded to 64 |
| Pooling | MAP head: learned probe attends over valid patches, then LayerNorm + MLP | last position (index 63), then Linear 1152 to 1152 |
| Output | 1152-d, L2-normalized | 1152-d, L2-normalized |

Scores for zero-shot classification: `sigmoid(cos * exp(logit_scale) + logit_bias)`.

Differences that change the implementation:

- Padded patches are masked out of attention and the MAP head, so pack valid patches only. Never pad to `max_num_patches`.
- The text tower keeps all 64 positions: the pooled vector is the last position, usually a pad token. Text batches are fixed 64-token sequences, not varlen.
- Cache resized vision position embeddings by spatial shape; one `max_num_patches` value yields few shapes. Resize in FP32 and match the official implementation exactly.
- Normalization is `x/127.5 - 1`: fold it into patch-embedding weights and bias, then feed u8 pixels.
- Add biases in the FP32 epilogue after dequant.
- head\_dim 72 is 9 FP32 vectors or 18 INT8 k-groups. MLP width 4304 = 16 x 269, so N tiles wider than 16 need tails.
- About 1.14B parameters: INT8 vision \~430 MB, text \~410 MB, embedding table 295 MB. Per-layer INT8 weights are \~15 MB, 3x EmbeddingGemma 2.
- Run its own fake-quant sweep; do not reuse EmbeddingGemma 2 fallback choices. Check the patch embedding and MAP head first.

Cost estimate: about 0.82 GFLOP per patch in vision linear layers. 1,024 patches cost about the same as EmbeddingGemma 2 at budget 280. A text query costs about 9x a 20-token EmbeddingGemma 2 query, because of fixed length and width.

| Input | Total (TFLOP) |
| --- | --- |
| Image, 256 patches | 0.22 |
| Image, 576 patches | 0.51 |
| Image, 1,024 patches | 0.97 |
| Text, 64 tokens (fixed) | 0.05 |

Code structure: no general graph runtime. Write each model as a short hand-written forward that composes shared fused blocks, configured at compile time so fusion survives. Block parameters: norm (RMSNorm or LayerNorm), bias, MLP (gated or plain), position (RoPE, axial RoPE, learned absolute, none), attention (MHA or GQA, mask kind). One weight converter and one golden-test script per model.

Preprocessing: resize so height and width are multiples of 16, patches <= `max_num_patches`; bilinear (`resample=2`); rescale 1/255; normalize mean 0.5, std 0.5. Golden-test pixels and `spatial_shapes` on their own.

Resolved against the official implementation (R0):

- [x] `hidden_act="gelu_pytorch_tanh"` and `layer_norm_eps=1e-6` are the official class defaults; they are absent from the checkpoint `config.json`. The repository towers use the same values.
- [x] NaFlex target size: binary search with `scale_min = eps/10`, `scale_max = 100`, `eps = 1e-5`; for each scale, `target = max(patch_size, patch_size * ceil(size * scale / patch_size))` per axis, feasible while `(target_h/patch_size) * (target_w/patch_size) <= max_num_patches`; return the target at the converged `scale_min`. The repository `image_size_for_seq` matches the official PIL/fast formula. Both official processors use bilinear (`resample=2`), rescale 1/255 and mean/std 0.5. On our test images the repository PIL preprocessing matches `Siglip2ImageProcessorPil` exactly (max diff 0), while the fast torchvision processor differed by up to one uint8 step after inverse scaling (max normalized diff ~0.00784); use the PIL/repository path as the pixel golden.
- [x] The SigLIP2 text processor pads/truncates to exactly 64 tokens (`padding="max_length"`, `truncation=True`, `max_length=64`) and by default returns only `input_ids` (no `attention_mask`). The tokenizer can emit an attention mask when explicitly asked, and `Siglip2TextModel` accepts and uses it, but the reference path does not pass one: all 64 positions including padding participate, and the pooled vector is the last position (index 63, usually `<pad>`), before the `1152 -> 1152` linear head. Supplying a mask changes embeddings substantially (relative difference ~0.6 on our samples). The repository `TextTower` matches the no-mask path exactly.
- [x] Note: the official SigLIP2 image processor defaults to `max_num_patches=256`, while the deduper's model identity uses `seq_len=1024` (records/DBs are bound to it); the engine should keep the configured budget as part of the model identity.

Validation: zero-shot classification (ImageNet-style) and COCO/Flickr-style retrieval against FP32, plus the same cosine targets as EmbeddingGemma 2.

## Runtime

- Repository: one Cargo package under `native/` (library plus the `picurate-cpu` binary) with `Cargo.lock` committed; Python tools under `native/tools/` run with the repo `.venv` and own checkpoint conversion, quantization calibration and golden dumps. Rust reads a self-contained blob (metadata, model kind, revision, FP32 weights, raw `tokenizer.json` attachment, future ISA/quantization packings and fallback flags); no external tokenizer file is needed at runtime. Fixed processor configs live in the model implementations rather than as runtime files. No PyO3 binding in v1. CLI/dev paths use `Blob::open` file-backed mmap with row-major weights; the server uses `Blob::load_ram`, which reads the blob into owned RAM and repacks each 2-D linear weight in place once when the model loads it (`Blob::linear_exact`), so serving never re-packs weights per request. Linear weights carry a `LinearWeight` layout tag (`RowMajor` or `PackedPanels16`), and all current linear output dimensions are multiples of 16.
- R0 tooling: install `uv pip install --python .venv/bin/python -e '.[golden,dev]'`; `native/tools/golden.py` writes untracked fixtures under `native/golden/{embeddinggemma2,siglip2}/` with per-array digests in each `manifest.json`; `native/tools/baseline.py` writes the PyTorch CPU baseline to `native/golden/baseline.json` (8 threads; the R0 target baseline). `native/tools/baseline.py --threads 1 --out native/golden/baseline_threads1.json` records the matching single-thread baseline for the current single-thread native engine. The tools pin both model revisions and default to CPU FP32.
- R1 tooling: `native/tools/pack_model.py --model siglip2-text` converts the pinned official checkpoint and tokenizer into the packed FP32 mmap blob under `native/blobs/` (about 2.67 GiB including the tokenizer); `native/tools/check_r1.py` checks tokenizer IDs, per-layer activations, final embedding and bitwise determinism against the R0 golden fixtures. The `picurate-cpu` binary exposes `tokenize --blob ...` and `encode --blob ...`; R1 execution is single-threaded FP32 and returns raw tower embeddings unless `--normalize` is passed.
- R2 tooling: `native/tools/pack_model.py --model embeddinggemma2-text` packs the EmbeddingGemma 2 text backbone, projection and tokenizer (about 1.04 GiB); `native/tools/check_r2.py` checks tokenizer parity, golden traces/final embeddings, MRL truncation, and the text API including validation errors. `picurate-cpu serve --embeddinggemma-blob ... --siglip2-blob ... --host 127.0.0.1 --port 8000` serves the R2 text API; EmbeddingGemma 2 API batches use varlen-packed tokens. Linear layers and attention use the hwloc-bound worker pool when more than one thread is available.
- R3 tooling: `native/tools/pack_model.py --model embeddinggemma2` packs the full EmbeddingGemma 2 checkpoint (language model, vision tower and multimodal projector, about 1.66 GiB); `--model siglip2` packs the full SigLIP2 text and NaFlex image towers (about 4.26 GiB). Both blobs include the tokenizer. `native/tools/check_r3.py` verifies preprocessing pixels, every vision/text trace and final embedding on the image golden samples, determinism, and the image/interleaved HTTP API including validation 400s. `picurate-cpu preprocess --blob ... --image path ... --dump-dir ...` dumps processed pixels/positions; full-model `encode --blob ... --input-file ...` accepts JSON string or object records (`text`, `images`, `max_soft_tokens`, `seq_len`). `picurate-cpu serve` accepts `--siglip-seq-len` to fix the SigLIP2 patch budget per deployment (default 1024, reported as `patch_budget` in `/v1/models`). Image inputs accept PNG/JPEG data URLs or raw base64. Server blobs may be text-only (text requests only) or full; `/v1/models` reports `image_supported`. Linear, attention, preprocessing, and elementwise passes use the R5 worker pool when more than one thread is available.
- R4/INT8 benchmark tooling: `native/tools/benchmark.py` launches `picurate-cpu serve` with the full blobs, exercises the same seven fixed shapes as `native/tools/baseline.py` through `POST /v1/embeddings`, and records native median/min latency, throughput, output norm and speedup against `native/golden/baseline.json` in `native/golden/benchmark.json`. It starts a separate deployment for the SigLIP2 `seq_len=256` case (`--siglip-seq-len 256`). `benchmark.py` accepts `--threads` (0 = one per physical core) and defaults to `baseline_threads1.json` for `--threads 1` and `baseline.json` otherwise; pass `--baseline-json` to force a baseline. The report records `threads_match` and warns when thread counts differ. `encode --ram` uses the server's RAM-loaded packed-weight path for profiling. Quantization tooling: `native/tools/fake_quant.py --model {embeddinggemma2,siglip2}` calibrates SmoothQuant and writes `native/quant/*.w8a8.json`; `pack_model.py --model ... --quant-config ...` writes the mixed INT8 blob; `native/tools/check_int8.py` compares INT8 final embeddings against FP32 and checks bitwise repeatability. Setting `PICURATE_CPU_PROFILE=1` for an `encode` command prints accumulated time for linear, linear_pack, attention score/softmax/value, norms, GELU, quantization, RoPE, residual and preprocessing to stderr alongside process wall time.
- Server-level benchmark tooling: `native/tools/server_benchmark.py` starts a server with configurable `--max-batch-size` (1-16) and `--batch-window-ms`, records startup time, `VmRSS`/smaps `AnonHugePages`, single-request p50/p95/p99 for text and image cases, concurrent text throughput, a soak p99 run, and a mixed text-query/image-budget workload into `native/golden/server_benchmark.json`.
- Current R5 runtime status: a process-wide Rayon pool is initialized from `--threads` (0 selects one PU per physical core); `hwloc2` supplies topology/core cpusets and binds workers. Packed linear GEMM splits output row groups across workers with per-thread activation scratch; INT8 VNNI linear selects a balanced 2D row-band/N-panel grid under a 768 KiB activation-band cache target, quantizes activations with AVX512 vector code in parallel, and shares the quantized activations across fused projections. Attention splits independent query heads across workers with per-worker packed K/V and online-softmax scratch (`AttentionWorkspace`) and a parallel head-major scatter; this covers EmbeddingGemma 2 text/vision, SigLIP2 vision/pool, and SigLIP2 text attention. EmbeddingGemma 2 text attention also schedules `(sequence, 32-token query block, head)` jobs into per-job output chunks, so its four-head layers fill an eight-core pool instead of leaving half the workers idle. Preprocessing runs multi-image decode/preprocess across workers, and image resize/filter row passes and patch extraction run in parallel when there is enough work. Norm, residual/axpy, GELU, and RoPE passes split large row/vector ranges across the pool while preserving per-element arithmetic order. `Blob::load_ram` uses the THP-backed anonymous mapping described below. The server has separate bounded queues per model and modality: text-only requests coalesce into micro-batches up to `--max-batch-size` (1-16, default 8) within `--batch-window-ms` (default 2), while image/multimodal requests use a single-worker heavy lane per model so bursts do not create unbounded blocking jobs. Forward activation buffers come from a bounded thread-local `ScratchVec` pool (64 MiB per worker) shared across both models. Packed QKV and gated-MLP gate/up projections use `linear_fused`: one activation-panel packing and one worker dispatch cover all projections of a call, while mmap row-major weights fall back to separate `linear` calls. Remaining R5 work: NUMA/CCD groups and optional text-attention GQA stacking/split-KV. `GET /health` reports the effective worker count and batch settings, and `native/tools/benchmark.py` accepts `--threads`.
- Language: Rust. Kernels with intrinsics; JIT only if intrinsics fall short.
- Thread pool pinned to physical cores through hwloc topology/cpusets. Benchmark with SMT on and off.
- Optional future BLAS backends: Intel MKL (or another tuned GEMM) may be linked behind an opt-in runtime path later; the hand-written AVX2 path remains the portable reference, and no single-microarchitecture tuning is baked into the default engine.
- Intel hybrid CPUs: small work blocks with work stealing, or P-cores only.
- AMD multi-CCD and multi-socket: one worker group per CCD or NUMA node, each on its own batches. No cross-group sync inside a GEMM. One weight copy per NUMA node.
- Weight memory: the server loads blobs eagerly with `Blob::load_ram` into a 2 MB-aligned anonymous mapping (`mmap(MAP_PRIVATE | MAP_ANONYMOUS)`), calls `madvise(MADV_HUGEPAGE)`, and pre-populates the mapping (`MADV_POPULATE_WRITE`, with a page-touch fallback) before reading the file with ordinary buffered I/O (`O_DIRECT` is not required). Linear weights are repacked in place once at model load. After reading, `posix_fadvise(POSIX_FADV_DONTNEED)` releases the file page cache so only the THP-backed copy remains resident. Keep file-backed mmap (`Blob::open`) for CLI/dev, lazy loading and multi-process sharing. `PICURATE_CPU_MEMORY_REPORT=1` reports the mapping details; verify THP backing with `/proc/self/smaps` (`AnonHugePages`). Future activation arenas and preallocated per-thread scratch use the same 2 MB huge-page policy.
- ISA dispatch at startup via CPUID: AVX2, then AVX-VNNI, AVX512-VNNI, AMX-INT8.
- Tokenizer in process (`tokenizers` crate or tokenizers-cpp) on its own threads. Prompt templates built in.
- Memory: text encoder \~130 MB INT8, vision tower \~170 MB INT8, embedding table 134 MB INT8 or 268 MB BF16.

### API

- `POST /v1/embeddings` is OpenAI-compatible and dispatches on `model`: `embeddinggemma-2` or `siglip2-so400m-patch16-naflex`. Both return L2-normalized embeddings over HTTP; internal `encode` may return unnormalized tower output for repository databases.
- `input` accepts OpenAI strings (`string` for one text item, `string[]` for a text batch) and additive content-part objects: `{"type":"text","text":"..."}` and `{"type":"image_url","image_url":{"url":"data:image/...;base64,..."}}` (or a bare `image_url` string). A flat content-part array is one multimodal sample; nested arrays (`[[part, ...], [part, ...]]`) represent a batch of multimodal samples. Image bytes must be base64 data URLs or raw base64; remote URLs are not fetched. `encoding_format` accepts `float` (default) and `base64` (little-endian f32); `usage.prompt_tokens` and `usage.total_tokens` count real non-padding tokens (image soft tokens/patches included). EmbeddingGemma 2 rejects sequences longer than its 8,192-token context limit with HTTP 400. `task` is case-insensitive and accepts `query`, `document`, `question answering`, `fact checking`, `code retrieval`, `classification`, `clustering` and `sentence similarity` (spaces, underscores and hyphens are interchangeable); absent `task` embeds raw text. `title` is valid only with `task=document` and defaults to `none`; SigLIP2 rejects `task` and `title`.
- EmbeddingGemma 2: OpenAI `input` strings plus additive content-part objects for images; interleaved text and images are supported. `task` and `title` select the task prompt (raw text when `task` is absent); `max_soft_tokens` is optional and accepts 70, 140, 280 (default), 560 or 1120; `dimensions` accepts 768, 512, 256 and 128 (MRL truncation and re-normalization).
- SigLIP2 NaFlex: text through OpenAI `input` strings (lowercase, `<eos>`, padded to 64) and images through a single image content part per input entry; an input entry cannot mix text and image or interleave them, and multiple image parts in one entry are rejected. Text and image entries can be batched together (each entry is validated on its own). `dimensions` accepts only 1152; `max_soft_tokens` is rejected. The image patch budget (`seq_len`, default 1024) is fixed per server deployment and reported by `/v1/models`, as are `logit_scale` and `logit_bias` for `sigmoid(cos * exp(logit_scale) + logit_bias)`.
- Image inputs are data URLs or base64 only; the server does not fetch remote URLs. Optional exact-match cache keyed by input hash.
- `GET /v1/models` reports model name, checkpoint revision, database model id, dimensions, patch budget and the SigLIP2 score parameters; `GET /health`. Separate text/image and per-model queues keep a SigLIP2 image burst from stalling EmbeddingGemma 2 queries; models may be loaded lazily or restricted by server configuration.

## Validation and acceptance criteria

Targets are starting points; adjust them after the first measurements.

| Check | Compared against | Target |
| --- | --- | --- |
| Tokenizer | official tokenizer | identical ids on 10k mixed strings (multilingual, code, emoji) |
| Image preprocessing | official image processor | u8 pixels before normalization differ by at most 1 |
| FP32 engine, per layer | official implementation (PyTorch) FP32 hooks | max relative error <= 1e-4 |
| FP32 engine, final embedding | official implementation FP32 | cosine >= 0.99999 |
| INT8 engine, final embedding | FP32 engine | mean cosine >= 0.995, min >= 0.98 |
| Text retrieval | FP32 on an MTEB subset (multilingual, code, Chinese) | nDCG@10 drop <= 0.5 pt |
| Cross-modal retrieval | FP32 on text-to-image tasks (MIEB-lite subset, COCO/Flickr-style) | Recall@k drop <= 1 pt |
| Determinism | same input, same build | bitwise identical output |

Benchmarks: tokens/s and images/s at fixed shapes, plus p50/p99 latency for single short queries. Compare against PyTorch FP32, ONNX Runtime dynamic INT8, OpenVINO, and llama.cpp Q8\_0 (text). Record CPU model, ISA path and thread count.

## Milestones

- Each milestone ends when its checks in Validation pass. The order keeps a runnable FP32 engine on the official embeddings before quantized kernels or threading add failure modes, and proves the optimized FP32 engine against PyTorch before committing to quantization. Current status: R0, R1, R2, R3 and the main R4 FP32 core are complete; R5 has a process-wide hwloc-bound Rayon pool, row-parallel packed linear GEMM, parallel per-head/query-block attention/preprocessing/elementwise passes, THP-backed server weight loading, per-model/modality request queues with `<=16`-sample text micro-batching, and thread-local activation buffer reuse. R6 W8A8 INT8 is implemented for both models on AVX512 VNNI (fake-quant configs, packed INT8/FP32 blobs, VNNI linear and fused QKV/gate-up paths, and INT8-vs-FP32 checks); AVX2 INT8 and FP32 AVX512 paths are intentionally absent. The Rust engine currently has cache-blocked FP32 GEMM with 6x16 register microkernel (partial-row tiles supported, so packed weights serve all row counts), packed weight panels stored persistently after one-time load-time repacking in server RAM builds, fused packed QKV and gate/up projection calls sharing one activation packing and worker dispatch, and MR-panel-packed activations (packed once per linear call and reused across N/K blocks); online-softmax FP32 attention with structured mask tile skipping, a packed transposed-key QK kernel, prepacked per-head K/V for image towers (contiguous V and `[head_dim][padded_keys]` K reused across query blocks), 32-query blocks, vectorized exp/row-max/RoPE; fused gate+GELU+multiply and RMSNorm+residual vector epilogue passes; and a phase profiler with separate linear GEMM and weight-pack timers. Fusing elementwise GELU/factor work inside the 6x16 GEMM tile was measured slower (cache/register pressure), so those passes stay outside the microkernel. Remaining R5 work: NUMA/CCD groups and optional text-attention GQA stacking/split-KV.

1. **R0 Reference and scaffold.** Create the `native/` Cargo package and Python golden tools; generate golden dumps for both models on a fixed sample set; resolve the open questions against the official implementation; record the PyTorch CPU baseline. Databases encoded with bicubic resampling share the model id and must be rebuilt before Rust integration; the engine supports the official bilinear path only.
   Exit: golden fixtures reproducible; baseline recorded; open questions resolved.
2. **R1 Shared FP32 core and SigLIP2 text.** Blob loader, tokenizer, naive FP32 GEMM/norm/GELU/attention, single-thread runtime; SigLIP2 text tower (LayerNorm, bias, MHA, fixed 64 tokens, learned positions, output head) end to end.
   Exit: tokenizer, per-layer and final-embedding checks pass.
3. **R2 EmbeddingGemma 2 text and text API.** RMSNorm, gated MLP, RoPE, GQA, sliding and full masks, varlen packing, PLE, masked mean pooling, 512→768 projection, MRL truncation and re-normalization; text-only HTTP MVP for both models (`/v1/embeddings`, `/v1/models`).
   Exit: FP32 golden checks pass; API returns OpenAI-shaped responses and validates `model`, `dimensions`, `task` and `title`.
4. **R3 FP32 images and image API.** Rust decode and official preprocessing; EmbeddingGemma 2 vision tower, 3×3 pooling/projection and soft-token splicing; SigLIP2 image tower with valid-patch packing, bilinear position-embedding resample, attention pool and NaFlex preprocessing; image and interleaved API inputs for EmbeddingGemma 2 and image inputs for SigLIP2 (mixed SigLIP2 entries rejected).
   Exit: preprocessing and golden checks pass; both models work through HTTP.
5. **R4 FP32 benchmark and optimized core.** Run `native/tools/benchmark.py` against the PyTorch baseline for all seven fixed shapes; implement blocked AVX2+FMA FP32 GEMM with cache blocking and weight packing, fused linear epilogues (QKV, gate+up, down/norm, attention out), and allocation-free scratch buffers. Re-run the benchmark after each kernel group and profile text versus image, vision versus text tower, and preprocessing separately.
   Exit: benchmark records exist for every shape with CPU, ISA, thread count and shapes; the bottleneck list is measured rather than guessed.
6. **R5 FP32 attention, threading and runtime.** Attention kernels (flash-style text, L2-resident vision, GQA stacking, sliding-band tile skipping, `head_dim` 72, position-embedding cache); pinned thread pool, per-layer barriers, arenas, FLOPs-based batching, separate model and modality queues, and the server's 2 MB THP weight buffers.
   Exit: determinism and FP32 benchmarks pass against the PyTorch baseline; if FP32 throughput/latency is sufficient, R6 is skipped or deferred.
7. **R6 Optional quantization study and AVX512 VNNI INT8.** PyTorch fake-quant per model with per-token activation/per-output-channel weight W8A8, SmoothQuant diagonal scaling, optional low-rank activation-subspace bypass, FP32 fallback selection; freeze one quantization config per model; weight packer and mixed INT8 blob; AVX512 VNNI INT8 GEMM with u8 shift compensation and fused projection paths. AVX2 INT8 and FP32 AVX512 paths are out of scope.
   Exit: INT8 accuracy targets and microbenchmarks pass; FP32 path remains selectable.
8. **R7 Server hardening and repository integration.** Input size and pixel limits, backpressure, lazy model loading and enable configuration; finalize both models' HTTP surface; `picurate-cpu encode` for batch use; shadow comparison against the Python encoder on real images and projects before any dedupe/curate integration, with no silent database replacement.
   Exit: shadow comparison passes; API limits and documentation complete.
9. **R8 Optional ISA and audio.** AVX-VNNI and AMX-INT8 GEMM paths; INT8 PV attention experiments; NUMA/CCD groups and huge pages; audio encoder (mel frontend and conformer ops) if taken up.
   Exit: only where profiling shows a gain; existing gates remain.

## References

- [EmbeddingGemma 2 model card](https://ai.google.dev/gemma/docs/embeddinggemma/model_card_2)
- [google/embeddinggemma-2 config.json](https://huggingface.co/google/embeddinggemma-2/raw/main/config.json)
- [Gemma vision understanding: token budgets](https://ai.google.dev/gemma/docs/capabilities/vision)
- [EmbeddingGemma paper (v1 model)](https://arxiv.org/abs/2509.20354)
- [google/siglip2-so400m-patch16-naflex](https://huggingface.co/google/siglip2-so400m-patch16-naflex)
- [SigLIP 2 paper](https://arxiv.org/abs/2502.14786)
