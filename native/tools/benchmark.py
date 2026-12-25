"""Benchmark the native FP32 HTTP engine against the recorded PyTorch CPU baseline."""

from __future__ import annotations

import argparse
import base64
import http.client
import io
import json
import math
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from _common import (
    EG2_LONG_TEXT,
    EG2_QUERY_TEXT,
    EG2_SLIDING_WINDOW_TEXT,
    SIGLIP2_TEXTS,
    host_info,
    make_audio,
    make_image,
    write_wav_f32,
)

MODEL_GEMMA = "embeddinggemma-2"
MODEL_SIGLIP2 = "siglip2-so400m-patch16-naflex"
BIN = Path(__file__).resolve().parents[1] / "target" / "release" / "picurate-cpu"
DEFAULT_MODELS = Path(__file__).resolve().parents[1] / "models"


@dataclass(frozen=True)
class BenchCase:
    model: str
    name: str
    kind: str
    model_id: str
    payload: dict[str, Any]
    server_seq_len: int = 1024


def _image_data_url() -> str:
    image = make_image("landscape_320x240")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _image_input(data_url: str) -> list[dict[str, Any]]:
    return [{"type": "image_url", "image_url": {"url": data_url}}]


def _audio_wav_base64(name: str = "chirp_2s") -> str:
    with tempfile.TemporaryDirectory(prefix="picurate-bench-aud-") as td:
        wav_path = Path(td) / f"{name}.wav"
        write_wav_f32(wav_path, make_audio(name))
        return base64.b64encode(wav_path.read_bytes()).decode("ascii")


def _audio_input(wav_b64: str) -> list[dict[str, Any]]:
    return [{"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}]


def build_cases() -> list[BenchCase]:
    data_url = _image_data_url()
    chirp_b64 = _audio_wav_base64("chirp_2s")
    chord_b64 = _audio_wav_base64("chord_1s")
    return [
        BenchCase(
            "embeddinggemma2",
            "text_query",
            "text",
            MODEL_GEMMA,
            {"model": MODEL_GEMMA, "input": EG2_QUERY_TEXT, "task": "query"},
        ),
        BenchCase(
            "embeddinggemma2",
            "text_long",
            "text",
            MODEL_GEMMA,
            {"model": MODEL_GEMMA, "input": EG2_LONG_TEXT},
        ),
        BenchCase(
            "embeddinggemma2",
            "text_sliding_window",
            "text",
            MODEL_GEMMA,
            {"model": MODEL_GEMMA, "input": EG2_SLIDING_WINDOW_TEXT},
        ),
        BenchCase(
            "embeddinggemma2",
            "image_budget_70",
            "image",
            MODEL_GEMMA,
            {
                "model": MODEL_GEMMA,
                "input": _image_input(data_url),
                "max_soft_tokens": 70,
            },
        ),
        BenchCase(
            "embeddinggemma2",
            "image_budget_280",
            "image",
            MODEL_GEMMA,
            {
                "model": MODEL_GEMMA,
                "input": _image_input(data_url),
                "max_soft_tokens": 280,
            },
        ),
        BenchCase(
            "embeddinggemma2",
            "audio_chirp_2s",
            "audio",
            MODEL_GEMMA,
            {
                "model": MODEL_GEMMA,
                "input": _audio_input(chirp_b64),
            },
        ),
        BenchCase(
            "embeddinggemma2",
            "interleaved_image_audio",
            "multimodal",
            MODEL_GEMMA,
            {
                "model": MODEL_GEMMA,
                "input": [
                    [
                        {"type": "text", "text": "Compare "},
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": " with "},
                        {"type": "input_audio", "input_audio": {"data": chord_b64, "format": "wav"}},
                        {"type": "text", "text": " in the test."},
                    ]
                ],
                "max_soft_tokens": 70,
            },
        ),
        BenchCase(
            "siglip2",
            "text_64",
            "text",
            MODEL_SIGLIP2,
            {"model": MODEL_SIGLIP2, "input": SIGLIP2_TEXTS[0]},
        ),
        BenchCase(
            "siglip2",
            "image_seq_256",
            "image",
            MODEL_SIGLIP2,
            {"model": MODEL_SIGLIP2, "input": _image_input(data_url)},
            server_seq_len=256,
        ),
        BenchCase(
            "siglip2",
            "image_seq_1024",
            "image",
            MODEL_SIGLIP2,
            {"model": MODEL_SIGLIP2, "input": _image_input(data_url)},
            server_seq_len=1024,
        ),
    ]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_server(port: int, process: subprocess.Popen[Any], log_path: Path) -> dict[str, Any]:
    deadline = time.time() + 90.0
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if process.poll() is not None:
            log = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
            raise RuntimeError(f"picurate-cpu server exited ({process.returncode})\n{log}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as response:
                if response.status == 200:
                    payload = json.loads(response.read().decode("utf-8"))
                    if not isinstance(payload, dict):
                        raise RuntimeError("health response is not an object")
                    return payload
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(0.2)
    log = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
    raise RuntimeError(f"picurate-cpu server did not become healthy\n{log}")


class NativeServer:
    def __init__(
        self,
        binary: Path,
        gemma_dir: Path,
        siglip_dir: Path,
        siglip_seq_len: int,
        log_dir: Path,
        threads: int = 0,
        isa: str = "auto",
        max_batch_size: int | None = None,
        batch_window_ms: int | None = None,
        worker_groups: int | None = None,
    ) -> None:
        self.port = _free_port()
        self.log_path = log_dir / f"server-{siglip_seq_len}-{self.port}.log"
        self._log = self.log_path.open("w", encoding="utf-8")
        command = [
            str(binary),
            "serve",
            "--embeddinggemma-dir",
            str(gemma_dir),
            "--siglip2-dir",
            str(siglip_dir),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--siglip-seq-len",
            str(siglip_seq_len),
            "--threads",
            str(threads),
            "--isa",
            isa,
        ]
        if max_batch_size is not None:
            command.extend(["--max-batch-size", str(max_batch_size)])
        if batch_window_ms is not None:
            command.extend(["--batch-window-ms", str(batch_window_ms)])
        if worker_groups is not None:
            command.extend(["--worker-groups", str(worker_groups)])
        self.process = subprocess.Popen(
            command,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            health = _wait_for_server(self.port, self.process, self.log_path)
        except Exception:
            self.close()
            raise
        self.connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1800)
        self.siglip_seq_len = siglip_seq_len
        self.threads = int(health.get("threads", 0) or 0)
        self.worker_groups = int(health.get("worker_groups", 1) or 1)
        self.isa = str(health.get("isa", isa))
        self.max_batch_size = int(health.get("max_batch_size", 0) or 0)
        self.batch_window_ms = int(health.get("batch_window_ms", 0) or 0)

    def embeddings(self, body: bytes) -> dict[str, Any]:
        self.connection.request(
            "POST",
            "/v1/embeddings",
            body=body,
            headers={"Content-Type": "application/json"},
        )
        response = self.connection.getresponse()
        raw = response.read()
        if response.status != 200:
            message = raw.decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {response.status}: {message}")
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise RuntimeError("embeddings response is not an object")
        return parsed

    def close(self) -> None:
        connection = getattr(self, "connection", None)
        if connection is not None:
            connection.close()
        if getattr(self, "process", None) is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=10)
        log = getattr(self, "_log", None)
        if log is not None and not log.closed:
            log.close()


def _timed(fn: Callable[[], Any], warmup: int, repeats: int) -> tuple[list[float], Any]:
    result: Any = None
    for _ in range(warmup):
        result = fn()
    times: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        result = fn()
        times.append((time.perf_counter() - started) * 1000.0)
    return times, result


def _validate_vector(response: dict[str, Any], expected_dimensions: int | None) -> list[float]:
    data = response.get("data")
    if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
        raise RuntimeError(f"unexpected response data: {response!r}")
    embedding = data[0].get("embedding")
    if not isinstance(embedding, list) or not embedding:
        raise RuntimeError("response embedding is missing or empty")
    if expected_dimensions is not None and len(embedding) != expected_dimensions:
        raise RuntimeError(f"embedding dimension {len(embedding)} != expected {expected_dimensions}")
    values = [float(value) for value in embedding]
    if not all(math.isfinite(value) for value in values):
        raise RuntimeError("embedding contains non-finite values")
    return values


def _baseline_case(baseline: dict[str, Any] | None, model: str, name: str) -> dict[str, Any] | None:
    if baseline is None:
        return None
    for case in baseline.get("cases", []):
        if case.get("model") == model and case.get("name") == name:
            return case
    return None


def _run_case(
    case: BenchCase,
    server: NativeServer,
    baseline: dict[str, Any] | None,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    body = json.dumps(case.payload, ensure_ascii=False).encode("utf-8")
    baseline_case = _baseline_case(baseline, case.model, case.name)
    expected_dimensions = None
    if baseline_case is not None:
        output_shape = baseline_case.get("output_shape")
        if isinstance(output_shape, list) and output_shape:
            expected_dimensions = int(output_shape[-1])

    def request() -> dict[str, Any]:
        response = server.embeddings(body)
        _validate_vector(response, expected_dimensions)
        return response

    times, response = _timed(request, warmup, repeats)
    vector = _validate_vector(response, expected_dimensions)
    norm = math.sqrt(sum(value * value for value in vector))
    shape = baseline_case.get("shape", {}) if baseline_case is not None else {}
    throughput: float | None = None
    throughput_unit: str | None = None
    if baseline_case is not None:
        median_ms = statistics.median(times)
        if case.kind == "text":
            tokens = shape.get("tokens")
            if tokens:
                throughput = float(tokens) / (median_ms / 1000.0)
                throughput_unit = "tokens/s"
        elif case.kind == "image":
            throughput = float(shape.get("images", 1)) / (median_ms / 1000.0)
            throughput_unit = "images/s"

    result: dict[str, Any] = {
        "model": case.model,
        "name": case.name,
        "kind": case.kind,
        "shape": shape,
        "warmup": warmup,
        "repeats_ms": times,
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "throughput": throughput,
        "throughput_unit": throughput_unit,
        "output_shape": [1, len(vector)],
        "output_norm": norm,
        "server_siglip_seq_len": server.siglip_seq_len,
    }
    if baseline_case is not None:
        baseline_median = float(baseline_case["median_ms"])
        baseline_min = float(baseline_case["min_ms"])
        result["baseline_median_ms"] = baseline_median
        result["baseline_min_ms"] = baseline_min
        result["speedup_vs_baseline_median"] = baseline_median / result["median_ms"]
    return result


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=BIN)
    parser.add_argument(
        "--embeddinggemma-dir",
        type=Path,
        default=DEFAULT_MODELS / "embeddinggemma2",
    )
    parser.add_argument("--siglip2-dir", type=Path, default=DEFAULT_MODELS / "siglip2")
    parser.add_argument("--isa", choices=("auto", "avx2", "avx-vnni", "avx512f", "avx512"), default="auto")
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="native worker threads passed to serve; 0 selects one per physical core",
    )
    parser.add_argument(
        "--baseline-json",
        type=Path,
        default=None,
        help=("PyTorch baseline JSON; defaults to baseline_threads1.json for --threads 1 " "and baseline.json otherwise"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=root / "golden" / "benchmark.json",
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("--warmup must be >= 0 and --repeats >= 1")
    if args.threads < 0:
        parser.error("--threads must be >= 0")
    for path in (args.binary, args.embeddinggemma_dir, args.siglip2_dir):
        if not path.exists():
            parser.error(f"required path does not exist: {path}")
    baseline_json = args.baseline_json
    if baseline_json is None:
        baseline_json = root / "golden" / ("baseline_threads1.json" if args.threads == 1 else "baseline.json")
    baseline: dict[str, Any] | None = None
    if baseline_json.exists():
        baseline = json.loads(baseline_json.read_text(encoding="utf-8"))
    else:
        print(f"warning: baseline JSON not found: {baseline_json}", file=sys.stderr)
    baseline_threads = baseline.get("threads") if baseline is not None else None
    native_threads = args.threads
    if native_threads == 0:
        native_threads = baseline_threads if baseline_threads is not None else 0

    version_result = subprocess.run(
        [str(args.binary), "--version"],
        text=True,
        capture_output=True,
        check=False,
    )
    version = version_result.stdout.strip() if version_result.returncode == 0 else None

    cases = build_cases()
    groups: dict[int, list[BenchCase]] = {}
    for case in cases:
        groups.setdefault(case.server_seq_len, []).append(case)

    results: list[dict[str, Any]] = []
    active_isa = args.isa
    with tempfile.TemporaryDirectory(prefix="picurate-benchmark-") as temp:
        log_dir = Path(temp)
        for seq_len, group in groups.items():
            print(f"Starting native server (SigLIP2 patch budget {seq_len}, isa={args.isa})...", flush=True)
            server = NativeServer(
                args.binary,
                args.embeddinggemma_dir,
                args.siglip2_dir,
                seq_len,
                log_dir,
                args.threads,
                isa=args.isa,
            )
            native_threads = server.threads or native_threads
            active_isa = server.isa
            try:
                for case in group:
                    print(f"  {case.model:16} {case.name:20}", end="", flush=True)
                    result = _run_case(case, server, baseline, args.warmup, args.repeats)
                    results.append(result)
                    speedup = result.get("speedup_vs_baseline_median")
                    suffix = f" / {speedup:.3f}x vs baseline" if speedup is not None else ""
                    print(f" {result['median_ms']:10.2f} ms{suffix}", flush=True)
            finally:
                server.close()

    report = {
        "format": 1,
        "engine": "native",
        "reference": "native FP32 engine through POST /v1/embeddings",
        "native": {
            "binary": str(args.binary),
            "version": version,
            "configured_threads": args.threads,
            "compute_threads": native_threads,
            "isa": active_isa,
            "siglip_patch_budgets": sorted(groups),
        },
        "baseline": {
            "path": str(baseline_json),
            "threads": baseline_threads,
            "interop_threads": baseline.get("interop_threads") if baseline is not None else None,
            "torch": baseline.get("torch") if baseline is not None else None,
        },
        "threads_match": baseline_threads == native_threads,
        "host": host_info(),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "cases": results,
    }
    if baseline is not None and baseline_threads != native_threads:
        print(
            f"warning: comparing {native_threads}-thread native engine against "
            f"{baseline_threads}-thread PyTorch baseline ({baseline_json})",
            file=sys.stderr,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\nWrote {args.out}")
    print(f"{'model':16} {'case':20} {'native ms':>10} {'baseline ms':>12} " f"{'speedup':>9} {'throughput'}")
    for case in results:
        baseline_ms = case.get("baseline_median_ms")
        baseline_text = f"{baseline_ms:12.2f}" if baseline_ms is not None else f"{'n/a':>12}"
        speedup = case.get("speedup_vs_baseline_median")
        speedup_text = f"{speedup:8.3f}x" if speedup is not None else f"{'n/a':>9}"
        throughput = case.get("throughput")
        throughput_text = f"{throughput:.3f} {case.get('throughput_unit', '')}" if throughput is not None else "n/a"
        print(
            f"{case['model']:16} {case['name']:20} {case['median_ms']:10.2f} " f"{baseline_text} {speedup_text} {throughput_text}"
        )


if __name__ == "__main__":
    main()
