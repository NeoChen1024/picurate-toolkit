"""Verify W8A8 INT8 final embeddings against the FP32 engine on fixed shapes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import benchmark
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MEAN_COSINE_TARGET = 0.995
MIN_COSINE_TARGET = 0.98


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=benchmark.BIN)
    parser.add_argument("--fp32-embeddinggemma-blob", type=Path, default=ROOT / "blobs" / "embeddinggemma2.bin")
    parser.add_argument("--fp32-siglip2-blob", type=Path, default=ROOT / "blobs" / "siglip2.bin")
    parser.add_argument("--int8-embeddinggemma-blob", type=Path, default=ROOT / "blobs" / "embeddinggemma2.int8.bin")
    parser.add_argument("--int8-siglip2-blob", type=Path, default=ROOT / "blobs" / "siglip2.int8.bin")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--log-dir", type=Path, default=None)
    return parser.parse_args()


def _embed(server: Any, payload: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    response = server.embeddings(json.dumps(payload).encode())
    data = response.get("data")
    if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
        raise RuntimeError(f"unexpected response: {response!r}")
    vector = np.asarray(data[0]["embedding"], dtype=np.float64)
    return vector, response


def main() -> None:
    args = _parse_args()
    for path in (
        args.binary,
        args.fp32_embeddinggemma_blob,
        args.fp32_siglip2_blob,
        args.int8_embeddinggemma_blob,
        args.int8_siglip2_blob,
    ):
        if not path.exists():
            raise SystemExit(f"missing required file: {path}")
    log_dir = args.log_dir or Path("/tmp/picurate-int8-check-logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    cases = {case.name: case for case in benchmark.build_cases()}
    sets = {
        1024: [cases["text_long"], cases["image_budget_280"], cases["image_seq_1024"]],
        256: [cases["image_seq_256"]],
    }
    failures: list[str] = []
    cosines: list[float] = []

    def check(condition: bool, message: str) -> None:
        print(("PASS  " if condition else "FAIL  ") + message, flush=True)
        if not condition:
            failures.append(message)

    for seq_len, seq_cases in sets.items():
        fp32 = benchmark.NativeServer(
            args.binary,
            args.fp32_embeddinggemma_blob,
            args.fp32_siglip2_blob,
            seq_len,
            log_dir,
            threads=args.threads,
            max_batch_size=1,
            batch_window_ms=0,
        )
        int8 = benchmark.NativeServer(
            args.binary,
            args.int8_embeddinggemma_blob,
            args.int8_siglip2_blob,
            seq_len,
            log_dir,
            threads=args.threads,
            max_batch_size=1,
            batch_window_ms=0,
        )
        try:
            for case in seq_cases:
                reference, _ = _embed(fp32, case.payload)
                candidate, response = _embed(int8, case.payload)
                cosine = float(np.dot(reference, candidate) / (np.linalg.norm(reference) * np.linalg.norm(candidate)))
                cosines.append(cosine)
                check(
                    cosine >= MIN_COSINE_TARGET,
                    f"{case.name}: INT8 cosine {cosine:.6f} >= {MIN_COSINE_TARGET}",
                )
                usage = response.get("usage")
                check(
                    isinstance(usage, dict) and int(usage.get("prompt_tokens", 0)) > 0,
                    f"{case.name}: usage.prompt_tokens is present",
                )
                repeat, _ = _embed(int8, case.payload)
                check(
                    bool(np.array_equal(candidate, repeat)),
                    f"{case.name}: INT8 repeat request is bitwise identical",
                )
        finally:
            fp32.close()
            int8.close()

    mean = sum(cosines) / len(cosines) if cosines else 0.0
    check(mean >= MEAN_COSINE_TARGET, f"mean cosine {mean:.6f} >= {MEAN_COSINE_TARGET}")
    if failures:
        print(f"INT8 CHECK FAILED: {len(failures)} failure(s)", file=sys.stderr)
        raise SystemExit(1)
    print("INT8 CHECK PASSED")


if __name__ == "__main__":
    main()
