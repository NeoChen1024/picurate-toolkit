"""Server-level latency, concurrency, mixed-workload and memory benchmark for picurate-cpu."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import http.client
import io
import json
import math
import statistics
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from _common import EG2_LONG_TEXT, EG2_QUERY_TEXT, make_image
from benchmark import BIN, DEFAULT_MODELS, MODEL_GEMMA, MODEL_SIGLIP2, NativeServer


def _image_data_url() -> str:
    image = make_image("landscape_320x240")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile of empty list")
    index = max(0, min(len(ordered) - 1, math.ceil(percentile / 100.0 * len(ordered)) - 1))
    return ordered[index]


def _summary(values: list[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "min_ms": min(values),
        "p50_ms": statistics.median(values),
        "p95_ms": _percentile(values, 95),
        "p99_ms": _percentile(values, 99),
        "max_ms": max(values),
        "mean_ms": statistics.fmean(values),
    }


class Client:
    """One persistent HTTP keep-alive connection; each worker thread owns one."""

    def __init__(self, port: int) -> None:
        self.port = port
        self.local = threading.local()

    def post(self, payload: dict[str, Any], timeout: float = 1800.0) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        connection = getattr(self.local, "connection", None)
        if connection is None:
            connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
            self.local.connection = connection
        try:
            connection.request(
                "POST",
                "/v1/embeddings",
                body=body,
                headers={"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            raw = response.read()
        except (http.client.HTTPException, OSError):
            connection.close()
            connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
            self.local.connection = connection
            connection.request(
                "POST",
                "/v1/embeddings",
                body=body,
                headers={"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            raw = response.read()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {raw.decode('utf-8', errors='replace')}")
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise RuntimeError("embeddings response is not a JSON object")
        return parsed

    def timed(self, payload: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        start = time.perf_counter()
        response = self.post(payload)
        return (time.perf_counter() - start) * 1000.0, response


def _read_process_memory(pid: int) -> dict[str, Any]:
    result: dict[str, Any] = {}
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith(("VmRSS:", "VmHWM:", "VmSize:")):
                key, value = line.split(":", 1)
                result[key] = int(value.strip().split()[0])
    except OSError:
        pass
    anon_huge = 0
    smaps_rss = 0
    huge_mappings = 0
    try:
        current_huge = 0
        for line in Path(f"/proc/{pid}/smaps").read_text(encoding="utf-8").splitlines():
            if line and line[0].isdigit() and " -" in line:
                if current_huge > 0:
                    huge_mappings += 1
                current_huge = 0
            elif line.startswith("Rss:"):
                smaps_rss += int(line.split()[1])
            elif line.startswith("AnonHugePages:"):
                value = int(line.split()[1])
                anon_huge += value
                current_huge += value
        if current_huge > 0:
            huge_mappings += 1
    except OSError:
        pass
    result.update(
        {
            "smaps_rss_kb": smaps_rss,
            "anon_huge_pages_kb": anon_huge,
            "huge_mappings": huge_mappings,
            "thp_share": (anon_huge / smaps_rss) if smaps_rss else None,
        }
    )
    return result


def _single_latency(
    client: Client,
    payload: dict[str, Any],
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    for _ in range(warmup):
        client.post(payload)
    times: list[float] = []
    for _ in range(repeats):
        elapsed, _ = client.timed(payload)
        times.append(elapsed)
    return _summary(times)


def _concurrent_text(
    client: Client,
    payload: dict[str, Any],
    concurrency: int,
    requests_count: int,
    warmup: int,
) -> dict[str, Any]:
    for _ in range(warmup):
        client.post(payload)

    def one(_index: int) -> float:
        elapsed, _ = client.timed(payload)
        return elapsed

    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        latencies = list(executor.map(one, range(requests_count)))
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    summary = _summary(latencies)
    summary.update(
        {
            "concurrency": concurrency,
            "wall_ms": elapsed_ms,
            "throughput_rps": requests_count / (elapsed_ms / 1000.0),
        }
    )
    return summary


def _soak_text(client: Client, payload: dict[str, Any], seconds: float) -> dict[str, Any]:
    times: list[float] = []
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        elapsed, _ = client.timed(payload)
        times.append(elapsed)
    summary = _summary(times)
    summary["seconds"] = seconds
    return summary


def _mixed_workload(
    client: Client,
    text_payload: dict[str, Any],
    image_payload: dict[str, Any],
    text_requests: int,
    text_concurrency: int,
    image_requests: int,
) -> dict[str, Any]:
    def one_text(_: int) -> float:
        return client.timed(text_payload)[0]

    def one_image(_: int) -> float:
        return client.timed(image_payload)[0]

    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=text_concurrency + 1) as executor:
        image_futures = [executor.submit(one_image, index) for index in range(image_requests)]
        text_futures = [executor.submit(one_text, index) for index in range(text_requests)]
        text_latencies = [future.result() for future in text_futures]
        image_latencies = [future.result() for future in image_futures]
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        "wall_ms": elapsed_ms,
        "text": _summary(text_latencies),
        "image": _summary(image_latencies),
        "text_throughput_rps": text_requests / (elapsed_ms / 1000.0),
        "image_throughput_rps": image_requests / (elapsed_ms / 1000.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=BIN)
    parser.add_argument("--embeddinggemma-dir", type=Path, default=DEFAULT_MODELS / "embeddinggemma2")
    parser.add_argument("--siglip2-dir", type=Path, default=DEFAULT_MODELS / "siglip2")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "golden" / "server_benchmark.json")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--worker-groups", type=int, default=None)
    parser.add_argument("--isa", choices=("auto", "avx2", "avx-vnni", "avx512f", "avx512"), default="auto")
    parser.add_argument("--max-batch-size", type=int, default=None)
    parser.add_argument("--batch-window-ms", type=int, default=None)
    parser.add_argument("--single-repeats", type=int, default=10)
    parser.add_argument("--long-repeats", type=int, default=5)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--concurrent-requests", type=int, default=64)
    parser.add_argument("--soak-seconds", type=float, default=5.0)
    parser.add_argument("--mixed-text-requests", type=int, default=32)
    parser.add_argument("--mixed-text-concurrency", type=int, default=4)
    parser.add_argument("--mixed-images", type=int, default=2)
    parser.add_argument("--mixed-image-budget", type=int, default=280)
    args = parser.parse_args()
    if args.concurrency < 1 or args.concurrent_requests < 1:
        parser.error("concurrency and requests must be positive")
    if args.single_repeats < 1 or args.long_repeats < 1:
        parser.error("repeat counts must be positive")
    if args.soak_seconds < 0 or args.mixed_text_requests < 0 or args.mixed_images < 0:
        parser.error("soak and mixed counts must not be negative")

    data_url = _image_data_url()
    query_payload = {"model": MODEL_GEMMA, "input": EG2_QUERY_TEXT, "task": "query"}
    long_payload = {"model": MODEL_GEMMA, "input": EG2_LONG_TEXT}
    siglip_payload = {"model": MODEL_SIGLIP2, "input": "a photo of a cat"}
    image_payload = {
        "model": MODEL_GEMMA,
        "input": [{"type": "image_url", "image_url": {"url": data_url}}],
        "max_soft_tokens": args.mixed_image_budget,
    }

    with tempfile.TemporaryDirectory() as temp_dir:
        started = time.perf_counter()
        server = NativeServer(
            args.binary,
            args.embeddinggemma_dir,
            args.siglip2_dir,
            1024,
            Path(temp_dir),
            threads=args.threads,
            isa=args.isa,
            max_batch_size=args.max_batch_size,
            batch_window_ms=args.batch_window_ms,
            worker_groups=args.worker_groups,
        )
        startup_ms = (time.perf_counter() - started) * 1000.0
        try:
            memory = _read_process_memory(server.process.pid)
            client = Client(server.port)
            report = {
                "format": 1,
                "startup_ms": startup_ms,
                "memory": memory,
                "config": {
                    "threads": server.threads,
                    "worker_groups": server.worker_groups,
                    "isa": server.isa,
                    "max_batch_size": server.max_batch_size,
                    "batch_window_ms": server.batch_window_ms,
                    "siglip_seq_len": server.siglip_seq_len,
                },
                "single": {
                    "text_query": _single_latency(client, query_payload, warmup=3, repeats=args.single_repeats),
                    "text_long": _single_latency(client, long_payload, warmup=1, repeats=args.long_repeats),
                    "siglip2_text": _single_latency(client, siglip_payload, warmup=2, repeats=args.single_repeats),
                },
                "concurrent_text_query": _concurrent_text(
                    client,
                    query_payload,
                    concurrency=args.concurrency,
                    requests_count=args.concurrent_requests,
                    warmup=max(2, args.concurrency // 2),
                ),
                "soak_text_query": _soak_text(client, query_payload, args.soak_seconds),
                "mixed": _mixed_workload(
                    client,
                    query_payload,
                    image_payload,
                    text_requests=args.mixed_text_requests,
                    text_concurrency=args.mixed_text_concurrency,
                    image_requests=args.mixed_images,
                ),
            }
        finally:
            server.close()

    report["host"] = {
        "cpu": (
            Path("/proc/cpuinfo").read_text(encoding="utf-8").split("model name", 1)[1].split(":", 1)[1].splitlines()[0].strip()
            if Path("/proc/cpuinfo").exists()
            else None
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def show(label: str, summary: dict[str, Any]) -> None:
        print(
            f"{label:24} n={summary['count']:<4} p50={summary['p50_ms']:9.2f} ms "
            f"p95={summary['p95_ms']:9.2f} ms p99={summary['p99_ms']:9.2f} ms max={summary['max_ms']:9.2f} ms"
        )

    print(f"startup_ms={startup_ms:.1f} memory={memory}")
    for name, summary in report["single"].items():
        show(f"single:{name}", summary)
    show("concurrent:text_query", report["concurrent_text_query"])
    print(
        f"concurrent throughput: {report['concurrent_text_query']['throughput_rps']:.2f} req/s "
        f"(concurrency {report['concurrent_text_query']['concurrency']})"
    )
    show("soak:text_query", report["soak_text_query"])
    show("mixed:text", report["mixed"]["text"])
    show("mixed:image", report["mixed"]["image"])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
