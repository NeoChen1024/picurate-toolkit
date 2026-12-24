# picurate-cpu

`picurate-cpu` is a standalone x86-64 CPU inference engine and HTTP server written in Rust. It runs **EmbeddingGemma 2** (text, image, and audio), **SigLIP2 NaFlex** (text and image), and **PixAI Tagger v1.0** (`ViTDetTagger` Danbooru image tagging) with zero GPU, Python, or external shared library dependencies.

## Features

- **Runtime SIMD dispatch**: compiles for `x86-64-v3` (`AVX2` + `FMA`) and dispatches automatically to `AVX2`, `AVX-VNNI`, `AVX512F`, or `AVX512-VNNI` (`--isa` overrides selection).
- **FP32 and W8A8 INT8**: loads packed `safetensors` directories without runtime repacking.
- **OpenAI-compatible embeddings and tagging daemon (`serve`)**: loads any non-empty subset of EmbeddingGemma 2, SigLIP2 NaFlex, and PixAI Tagger v1.0 over TCP and Unix domain sockets, with bounded queues, Stage-1 image downscaling and audio Log-Mel extraction, graceful drain, `systemd` notify integration, structured logs (`text` or JSONL), `X-Request-Id`, `Server-Timing`, and Prometheus `/metrics`.
- **Built-in benchmarking (`bench`)**: runs in-process synthetic and real-image sweeps over ISA, threads, worker groups, batch sizes, and weight backing (`ram` vs `mmap`).
- **Topology-aware scaling**: discovers physical cores, NUMA nodes, and L3 domains natively without `libhwloc`, pinning isolated worker groups to NUMA-local 2 MiB THP replicas.

For model specifications, kernel layouts, and quantization rules, see [docs/cpu-engine.md](../docs/cpu-engine.md).

## Installation

### Pre-built static Linux binary

Download `picurate-cpu-<version>-linux-x86_64-v3-static.tar.gz` and its `.sha256` file from GitHub Releases:

```shell
sha256sum -c picurate-cpu-<version>-linux-x86_64-v3-static.tar.gz.sha256
tar -xzf picurate-cpu-<version>-linux-x86_64-v3-static.tar.gz
sudo install -m 0755 picurate-cpu-*-linux-x86_64-v3-static/picurate-cpu /usr/local/bin/picurate-cpu
```

The static musl binary has no external shared library dependencies and runs on any `x86-64-v3` Linux distribution.

### Build from source

Requirements: Rust 1.85+ (edition 2024). No external C libraries are required.

```shell
cd native
cargo build --release --locked --bin picurate-cpu
```

### Docker

Build the static multi-stage container image from `native/`:

```shell
docker build -t picurate-cpu native/
```

## Model directories

`picurate-cpu` runs strictly offline and reads model directories from local disk. Each packed model directory contains `config.json`, `model.safetensors`, and (for text/multimodal models) `tokenizer.json`. Download pre-packed directories with the Hugging Face CLI (default `main` branch holds W8A8 INT8 weights; add `--revision fp32` for FP32 reference weights):

```shell
hf download NeoChen1024/embeddinggemma-2-picurate --local-dir ./models/embeddinggemma2-int8
hf download NeoChen1024/siglip2-so400m-patch16-naflex-picurate --local-dir ./models/siglip2-int8
hf download NeoChen1024/pixai-tagger-v1.0-picurate --local-dir ./models/pixai-tagger-int8
```

For branch sizes, upstream commits, and local packing with `native/tools/pack_model.py`, see [docs/cpu-engine.md](../docs/cpu-engine.md#pre-packed-hugging-face-models).

## Running the server

Load any non-empty subset of models. Passing only the models you need avoids loading unused weights into RAM.

### Single model (EmbeddingGemma 2)

```shell
picurate-cpu serve \
  --embeddinggemma-dir /path/to/embeddinggemma2-int8 \
  --host 127.0.0.1 --port 8000
```

### Single model (SigLIP2 NaFlex)

```shell
picurate-cpu serve \
  --siglip2-dir /path/to/siglip2-int8 \
  --siglip-seq-len 1024 \
  --host 127.0.0.1 --port 8000
```

### Single model (PixAI Tagger v1.0)

```shell
picurate-cpu serve \
  --tagger-dir /path/to/pixai-tagger-int8 \
  --host 127.0.0.1 --port 8000
```

### Multiple models together

```shell
picurate-cpu serve \
  --embeddinggemma-dir /path/to/embeddinggemma2-int8 \
  --siglip2-dir /path/to/siglip2-int8 \
  --tagger-dir /path/to/pixai-tagger-int8 \
  --host 127.0.0.1 --port 8000 \
  --slow-request-ms 2000 \
  --stats-interval-secs 60
```

At startup, the server logs `event="startup"` with `openai_models="..."` and one `event="model_ready"` line per loaded model showing its exact API `"model"` identifier, precision, modalities, and dimensions:

| Loaded directory flag | API `model` ID | Endpoint | Modalities | Output |
| --- | --- | --- | --- | --- |
| `--embeddinggemma-dir` | `embeddinggemma-2` | `POST /v1/embeddings` | `text`, `image`, `audio` (or `text` only) | `768`-d (MRL: `512`, `256`, `128`) |
| `--siglip2-dir` | `siglip2-so400m-patch16-naflex` | `POST /v1/embeddings` | `text`, `image` (or `text` only) | `1152`-d |
| `--tagger-dir` | `pixai-tagger-v1.0` | `POST /v1/tag`, `GET /v1/tagger/vocabulary` | `image` | `30877` Danbooru tag probabilities (`sparse` or `probs_base64`) |

## API examples

List loaded models and capabilities:

```shell
curl -s http://127.0.0.1:8000/v1/models | jq
```

Text embeddings with `curl`:

```shell
curl -s http://127.0.0.1:8000/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "embeddinggemma-2",
    "input": ["semantic search on CPU"],
    "task": "query",
    "dimensions": 768
  }' | jq '.usage, (.data[0].embedding | length)'
```

Python `openai` SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")
resp = client.embeddings.create(
    model="embeddinggemma-2",
    input=["hello world"],
)
print(len(resp.data[0].embedding), resp.usage.prompt_tokens)
```

Image and audio inputs accept OpenAI-style content parts (`{"type": "image_url", ...}`, `{"type": "input_audio", ...}`, and `{"type": "audio_url", ...}`). Set `"normalize": false` to receive raw unnormalized vectors for Euclidean distance retrieval.

Image tagging with `POST /v1/tag`:

```shell
IMG_B64=$(base64 -w0 sample.png)
# Sparse probabilities (default):
curl -s http://127.0.0.1:8000/v1/tag \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"pixai-tagger-v1.0\",\"input\":[\"data:image/png;base64,${IMG_B64}\"],\"score_floor\":0.15}" \
  | jq '.data[0].tags[:10]'

# Server-rendered caption (supports all picurate tag style/threshold/filter options):
curl -s http://127.0.0.1:8000/v1/tag \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"pixai-tagger-v1.0\",
    \"input\": [\"data:image/png;base64,${IMG_B64}\"],
    \"encoding_format\": \"caption\",
    \"style\": \"anima\",
    \"prefix\": \"masterpiece, best quality\",
    \"no_artist\": false
  }" | jq '.data[0].caption'
```

`encoding_format` accepts `"sparse"` (default), `"caption"` (returns formatted `caption` and `entries`, plus per-category `scored` when `include_scored: true`), or `"probs_base64"` (full 30,877-element little-endian `f32` vector used by `picurate tag --native-endpoint`). All `picurate tag` captioning options (`style`, `threshold`, `general_threshold`, `character_threshold`, `copyright_threshold`, `meta_threshold`, `artist_threshold`, `no_artist`, `override_artist_tag`, `rating`, `meta`, `resolution`, `prefix`, `always_first_tags`, `undesired_tags`, `tag_replacement`, `caption_separator`) can be passed flat at the top level or under a `"caption"` object. Fetch the full vocabulary and per-category F1 thresholds once from `GET /v1/tagger/vocabulary`.

## Built-in benchmarking

```shell
# Sweep worker groups and batch sizes on SigLIP2
picurate-cpu bench \
  --model-dir /path/to/siglip2-int8 \
  --workloads text,image \
  --seq-len 256,1024 \
  --worker-groups 1,2 \
  --batch-size 1,4

# Benchmark real images end-to-end (decode + resize + forward)
picurate-cpu bench \
  --model-dir /path/to/siglip2-int8 \
  --image-dir /path/to/images \
  --max-images 128 \
  --batch-size 4

# Machine-readable JSON or CSV output
picurate-cpu bench --model-dir /path/to/embeddinggemma2-int8 --format json
```

## Deployment

### systemd

1. Install `picurate-cpu` to `/usr/local/bin/picurate-cpu` and create a service user (`picurate`).
2. Copy `deploy/picurate-cpu.env.example` to `/etc/picurate-cpu/picurate-cpu.env` and set your model paths.
3. Copy `deploy/picurate-cpu.service` to `/etc/systemd/system/picurate-cpu.service`.
4. Reload and enable the service:

```shell
sudo systemctl daemon-reload
sudo systemctl enable --now picurate-cpu
journalctl -u picurate-cpu -f
```

The unit uses `Type=notify`, raises `LimitNOFILE=65536`, and integrates with `READY=1` / `STOPPING=1` notifications. In default `--log-timestamps auto` mode, `picurate-cpu` detects `JOURNAL_STREAM` and omits duplicate timestamps in `text` logs.

### Docker Compose

Place your packed model directories under `native/models/`, edit the model flags in `native/docker-compose.yml`, and run:

```shell
cd native
docker compose up -d
```

## License

GNU GPL version 3 or later. See [LICENSE](../LICENSE).
