# picurate-cpu

`picurate-cpu` is a standalone x86-64 CPU embedding engine and OpenAI-compatible HTTP server written in Rust. It runs **EmbeddingGemma 2** (text, image, and audio) and **SigLIP2 NaFlex** (text and image) with zero GPU, Python, or external shared library dependencies.

## Features

- **Runtime SIMD dispatch**: compiles for `x86-64-v3` (`AVX2` + `FMA`) and dispatches automatically to `AVX2`, `AVX-VNNI`, `AVX512F`, or `AVX512-VNNI` (`--isa` overrides selection).
- **FP32 and W8A8 INT8**: loads packed `safetensors` directories without runtime repacking.
- **OpenAI-compatible embeddings daemon (`serve`)**: supports single-model or dual-model loading, TCP and Unix domain sockets, bounded queues, Stage-1 image downscaling and audio Log-Mel extraction, graceful drain, `systemd` notify integration, structured logs (`text` or JSONL), `X-Request-Id`, `Server-Timing`, and Prometheus `/metrics`.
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

Each model directory contains three files: `config.json`, `tokenizer.json`, and `model.safetensors`. You can either download pre-packed model directories or convert official HuggingFace checkpoints with `native/tools/pack_model.py` (see [docs/cpu-engine.md](../docs/cpu-engine.md)).

## Running the OpenAI-compatible server

Load one model or both. Passing only the model you need avoids loading unused weights into RAM.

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

### Dual model (both models together)

```shell
picurate-cpu serve \
  --embeddinggemma-dir /path/to/embeddinggemma2-int8 \
  --siglip2-dir /path/to/siglip2-int8 \
  --host 127.0.0.1 --port 8000 \
  --slow-request-ms 2000 \
  --stats-interval-secs 60
```

At startup, the server logs `event="startup"` with `openai_models="..."` and one `event="model_ready"` line per loaded model showing its exact OpenAI API `"model"` identifier, precision, modalities, and dimensions:

| Loaded directory flag | OpenAI API `model` ID | Modalities | Dimensions |
| --- | --- | --- | --- |
| `--embeddinggemma-dir` | `embeddinggemma-2` | `text`, `image`, `audio` (or `text` only) | `768` (MRL: `512`, `256`, `128`) |
| `--siglip2-dir` | `siglip2-so400m-patch16-naflex` | `text`, `image` (or `text` only) | `1152` |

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

The unit uses `Type=notify` and integrates with `READY=1` / `STOPPING=1` notifications. In default `--log-timestamps auto` mode, `picurate-cpu` detects `JOURNAL_STREAM` and omits duplicate timestamps in `text` logs.

### Docker Compose

Place your packed model directories under `native/models/`, edit the model flags in `native/docker-compose.yml`, and run:

```shell
cd native
docker compose up -d
```

## License

GNU GPL version 3 or later. See [LICENSE](../LICENSE).
