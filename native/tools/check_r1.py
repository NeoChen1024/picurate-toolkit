"""Verify the Rust SigLIP2 tokenizer and text tower against the R0 golden fixtures."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from _common import (
    SIGLIP2_REPO,
    SIGLIP2_REVISION,
    SIGLIP2_TEXTS,
    compare_tensor,
    mixed_corpus,
    read_raw_f32,
    resolve_golden_file,
)
from huggingface_hub import hf_hub_download

LAYER_COUNT = 27
PROJECTION = 1152
MAX_REL_TARGET = 1e-4
MIN_COSINE_TARGET = 0.99999


def _run(command: list[str], timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=True, text=True, capture_output=True, timeout=timeout)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=root / "target" / "release" / "picurate-cpu")
    parser.add_argument("--model-dir", type=Path, default=root / "models" / "siglip2-text")
    parser.add_argument("--golden-root", type=Path, default=root / "golden" / "siglip2")
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--tokenizer-strings", type=int, default=10000)
    parser.add_argument("--isa", choices=("auto", "avx2", "avx-vnni", "avx512f", "avx512"), default="auto")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    binary = args.binary.resolve()
    model_dir = args.model_dir.resolve()
    golden_root = args.golden_root.resolve()
    if not binary.exists():
        parser.error(f"binary {binary} not found; build release first")
    if not model_dir.exists():
        parser.error(f"model directory {model_dir} not found; create it with native/tools/pack_model.py")
    tokenizer_path = (
        args.tokenizer.resolve()
        if args.tokenizer
        else Path(hf_hub_download(SIGLIP2_REPO, "tokenizer.json", revision=SIGLIP2_REVISION))
    )

    manifest = json.loads((golden_root / "manifest.json").read_text(encoding="utf-8"))
    text_sample = next(sample for sample in manifest["samples"] if sample["name"] == "texts")
    golden_path = resolve_golden_file(golden_root, text_sample["file"])
    with np.load(golden_path) as golden:
        golden_tokens = golden["token_ids"].astype(np.int64)
        golden_arrays = {name: golden[name] for name in golden.files}

    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        print(("PASS  " if condition else "FAIL  ") + message)
        if not condition:
            failures.append(message)

    with tempfile.TemporaryDirectory(prefix="picurate-r1-") as temp_dir:
        temp = Path(temp_dir)
        texts_file = temp / "texts.json"
        texts_file.write_text(json.dumps(SIGLIP2_TEXTS, ensure_ascii=False), encoding="utf-8")

        tokens_out = temp / "tokens.json"
        _run(
            [
                str(binary),
                "tokenize",
                "--model-dir",
                str(model_dir),
                "--input-file",
                str(texts_file),
                "--output",
                str(tokens_out),
            ]
        )
        token_payload = json.loads(tokens_out.read_text(encoding="utf-8"))
        rust_tokens = np.asarray(token_payload["input_ids"], dtype=np.int64)
        check(
            rust_tokens.shape == golden_tokens.shape and np.array_equal(rust_tokens, golden_tokens),
            f"tokenizer matches golden ids on fixed texts (shape {rust_tokens.shape})",
        )

        from picurate.common.siglip_text import Tokenizer as PythonTokenizer

        corpus = mixed_corpus(args.tokenizer_strings)
        corpus_file = temp / "corpus.json"
        corpus_file.write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
        corpus_out = temp / "corpus.tokens.json"
        _run(
            [
                str(binary),
                "tokenize",
                "--model-dir",
                str(model_dir),
                "--input-file",
                str(corpus_file),
                "--output",
                str(corpus_out),
            ],
            timeout=120,
        )
        corpus_payload = json.loads(corpus_out.read_text(encoding="utf-8"))
        rust_corpus = np.asarray(corpus_payload["input_ids"], dtype=np.int64)
        py_tokenizer = PythonTokenizer(str(tokenizer_path), 64)
        py_corpus = py_tokenizer(corpus).numpy().astype(np.int64)
        check(
            rust_corpus.shape == py_corpus.shape and np.array_equal(rust_corpus, py_corpus),
            f"tokenizer matches Python reference on {len(corpus)} mixed strings",
        )

        dump_dir = temp / "dump"
        raw_out = temp / "embedding.f32"
        started = time.perf_counter()
        _run(
            [
                str(binary),
                "encode",
                "--model-dir",
                str(model_dir),
                "--isa",
                args.isa,
                "--input-file",
                str(texts_file),
                "--output",
                str(raw_out),
                "--dump-dir",
                str(dump_dir),
            ],
            timeout=600,
        )
        elapsed = time.perf_counter() - started
        print(f"INFO  Rust SigLIP2 text forward (4 x 64 tokens, isa={args.isa}): {elapsed:.2f} s")

        trace_names = ["text_initial_embedding"]
        trace_names.extend(f"text_layer_{i:02d}" for i in range(LAYER_COUNT))
        trace_names.extend(["text_final_norm", "final_raw"])
        layer_results: list[tuple[str, float, float]] = []
        for name in trace_names:
            got = read_raw_f32(dump_dir / f"{name}.f32", list(golden_arrays[name].shape))
            max_abs, max_rel = compare_tensor(got, golden_arrays[name])
            layer_results.append((name, max_abs, max_rel))
            if args.verbose:
                print(f"      {name:24s} max_abs={max_abs:.3e} max_rel={max_rel:.3e}")
        worst = max(layer_results, key=lambda row: row[2])
        check(
            all(rel <= MAX_REL_TARGET for _, _, rel in layer_results),
            f"per-layer max relative error <= {MAX_REL_TARGET:g} (worst {worst[0]}: {worst[2]:.3e}, max_abs {worst[1]:.3e})",
        )

        raw = read_raw_f32(raw_out, [len(SIGLIP2_TEXTS), PROJECTION]).astype(np.float64)
        reference_raw = golden_arrays["final_raw"].astype(np.float64)
        reference_norm = golden_arrays["final_normalized"].astype(np.float64)
        got_norm = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        cosines = (got_norm * reference_norm).sum(axis=1)
        max_raw_abs, max_raw_rel = compare_tensor(raw, reference_raw)
        check(
            cosines.min() >= MIN_COSINE_TARGET,
            f"final embedding cosine >= {MIN_COSINE_TARGET:g} "
            f"(min {cosines.min():.9f}, max_abs_raw {max_raw_abs:.3e}, rel {max_raw_rel:.3e})",
        )
        check(
            bool(np.all(np.isfinite(raw)) and np.allclose(np.linalg.norm(got_norm, axis=1), 1.0, atol=1e-6)),
            "final embedding is finite and normalizes to unit length",
        )

        raw_second = temp / "embedding_second.f32"
        _run(
            [
                str(binary),
                "encode",
                "--model-dir",
                str(model_dir),
                "--isa",
                args.isa,
                "--input-file",
                str(texts_file),
                "--output",
                str(raw_second),
            ],
            timeout=600,
        )
        check(raw_out.read_bytes() == raw_second.read_bytes(), "repeat run is bitwise identical")

    if failures:
        print(f"R1 CHECK FAILED: {len(failures)} failure(s)")
        sys.exit(1)
    print("R1 CHECK PASSED")


if __name__ == "__main__":
    main()
