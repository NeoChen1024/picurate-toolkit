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
SLIDING_WINDOW_MIN_COSINE_TARGET = 0.999


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=benchmark.BIN)
    parser.add_argument("--fp32-embeddinggemma-dir", type=Path, default=ROOT / "models" / "embeddinggemma2")
    parser.add_argument("--fp32-siglip2-dir", type=Path, default=ROOT / "models" / "siglip2")
    parser.add_argument("--int8-embeddinggemma-dir", type=Path, default=ROOT / "models" / "embeddinggemma2-int8")
    parser.add_argument("--int8-siglip2-dir", type=Path, default=ROOT / "models" / "siglip2-int8")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--isa", choices=("auto", "avx2", "avx-vnni", "avx512f", "avx512"), default="auto")
    parser.add_argument("--fp32-isa", choices=("auto", "avx2", "avx-vnni", "avx512f", "avx512"), default=None)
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
        args.fp32_embeddinggemma_dir,
        args.fp32_siglip2_dir,
        args.int8_embeddinggemma_dir,
        args.int8_siglip2_dir,
    ):
        if not path.exists():
            raise SystemExit(f"missing required path: {path}")
    log_dir = args.log_dir or Path("/tmp/picurate-int8-check-logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    fp32_isa = args.fp32_isa or args.isa

    cases = {case.name: case for case in benchmark.build_cases()}
    sets = {
        1024: [
            cases["text_long"],
            cases["text_sliding_window"],
            cases["image_budget_280"],
            cases["audio_chirp_2s"],
            cases["interleaved_image_audio"],
            cases["image_seq_1024"],
        ],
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
            args.fp32_embeddinggemma_dir,
            args.fp32_siglip2_dir,
            seq_len,
            log_dir,
            threads=args.threads,
            isa=fp32_isa,
            max_batch_size=1,
            batch_window_ms=0,
        )
        int8 = benchmark.NativeServer(
            args.binary,
            args.int8_embeddinggemma_dir,
            args.int8_siglip2_dir,
            seq_len,
            log_dir,
            threads=args.threads,
            isa=args.isa,
            max_batch_size=1,
            batch_window_ms=0,
        )
        try:
            for case in seq_cases:
                reference, _ = _embed(fp32, case.payload)
                candidate, response = _embed(int8, case.payload)
                cosine = float(np.dot(reference, candidate) / (np.linalg.norm(reference) * np.linalg.norm(candidate)))
                cosines.append(cosine)
                target_cos = SLIDING_WINDOW_MIN_COSINE_TARGET if case.name == "text_sliding_window" else MIN_COSINE_TARGET
                check(
                    cosine >= target_cos,
                    f"{case.name} (int8 isa={int8.isa} vs fp32 isa={fp32.isa}): cosine {cosine:.6f} >= {target_cos}",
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
