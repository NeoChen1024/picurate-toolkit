"""Verify the R1 Rust SigLIP2 tokenizer and text tower against the R0 golden fixtures."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from _common import SIGLIP2_REPO, SIGLIP2_REVISION, SIGLIP2_TEXTS, mixed_corpus
from huggingface_hub import hf_hub_download

LAYER_COUNT = 27
TOKEN_SHAPE = [4, 64, 1152]
PROJECTION = 1152
MAX_REL_TARGET = 1e-4
MIN_COSINE_TARGET = 0.99999


def _resolve_golden_file(golden_root: Path, relative: str) -> Path:
    for base in (golden_root, golden_root.parent):
        candidate = base / relative
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"golden file {relative!r} not found under {golden_root} or its parent")


def _run(command: list[str], timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=True, text=True, capture_output=True, timeout=timeout)


def _read_raw_f32(path: Path, shape: list[int]) -> np.ndarray:
    expected = int(np.prod(shape))
    values = np.fromfile(path, dtype="<f4")
    if values.size != expected:
        raise AssertionError(f"{path}: expected {expected} f32 values for shape {shape}, got {values.size}")
    return values.reshape(shape)


def _compare_tensor(name: str, got: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    if got.shape != reference.shape:
        raise AssertionError(f"{name}: shape {got.shape} != golden {reference.shape}")
    diff = np.abs(got.astype(np.float64) - reference.astype(np.float64))
    max_abs = float(diff.max()) if diff.size else 0.0
    ref_scale = float(np.abs(reference.astype(np.float64)).max()) if reference.size else 0.0
    max_rel = max_abs / max(ref_scale, 1e-12)
    return max_abs, max_rel


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=root / "target" / "release" / "picurate-cpu")
    parser.add_argument("--blob", type=Path, default=root / "blobs" / "siglip2-text.bin")
    parser.add_argument("--golden-root", type=Path, default=root / "golden" / "siglip2")
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--tokenizer-strings", type=int, default=10000)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    binary = args.binary.resolve()
    blob = args.blob.resolve()
    golden_root = args.golden_root.resolve()
    if not binary.exists():
        parser.error(f"binary {binary} not found; build with `cargo build --release --manifest-path native/Cargo.toml`")
    if not blob.exists():
        parser.error(f"blob {blob} not found; create it with native/tools/pack_model.py")
    tokenizer_path = (
        args.tokenizer.resolve()
        if args.tokenizer
        else Path(hf_hub_download(SIGLIP2_REPO, "tokenizer.json", revision=SIGLIP2_REVISION))
    )

    manifest = json.loads((golden_root / "manifest.json").read_text(encoding="utf-8"))
    text_sample = next(sample for sample in manifest["samples"] if sample["name"] == "texts")
    golden_path = _resolve_golden_file(golden_root, text_sample["file"])
    with np.load(golden_path) as golden:
        golden_tokens = golden["token_ids"].astype(np.int64)
        golden_arrays = {name: golden[name] for name in golden.files}

    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        if condition:
            print(f"PASS  {message}")
        else:
            print(f"FAIL  {message}")
            failures.append(message)

    with tempfile.TemporaryDirectory(prefix="picurate-r1-") as temp_dir:
        temp = Path(temp_dir)
        texts_file = temp / "texts.json"
        texts_file.write_text(json.dumps(SIGLIP2_TEXTS, ensure_ascii=False), encoding="utf-8")

        # Tokenizer: fixed golden texts.
        tokens_out = temp / "tokens.json"
        _run(
            [
                str(binary),
                "tokenize",
                "--blob",
                str(blob),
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

        # Tokenizer: broad mixed corpus against the repository Python tokenizer.
        from picurate.common.siglip_text import Tokenizer as PythonTokenizer

        corpus = mixed_corpus(args.tokenizer_strings)
        corpus_file = temp / "corpus.json"
        corpus_file.write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
        corpus_out = temp / "corpus.tokens.json"
        _run(
            [
                str(binary),
                "tokenize",
                "--blob",
                str(blob),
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

        # Text tower: one golden pass with per-layer tracing.
        dump_dir = temp / "dump"
        raw_out = temp / "embedding.f32"
        started = time.perf_counter()
        _run(
            [
                str(binary),
                "encode",
                "--blob",
                str(blob),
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
        print(f"INFO  Rust SigLIP2 text forward (4 x 64 tokens): {elapsed:.2f} s")

        trace_names = ["text_initial_embedding"]
        trace_names.extend(f"text_layer_{i:02d}" for i in range(LAYER_COUNT))
        trace_names.extend(["text_final_norm", "final_raw"])
        layer_results: list[tuple[str, float, float]] = []
        for name in trace_names:
            got = _read_raw_f32(dump_dir / f"{name}.f32", list(golden_arrays[name].shape))
            max_abs, max_rel = _compare_tensor(name, got, golden_arrays[name])
            layer_results.append((name, max_abs, max_rel))
            if args.verbose:
                print(f"      {name:24s} max_abs={max_abs:.3e} max_rel={max_rel:.3e}")
        worst = max(layer_results, key=lambda row: row[2])
        check(
            all(rel <= MAX_REL_TARGET for _, _, rel in layer_results),
            f"per-layer max relative error <= {MAX_REL_TARGET:g} " f"(worst {worst[0]}: {worst[2]:.3e}, max_abs {worst[1]:.3e})",
        )

        raw = _read_raw_f32(raw_out, [len(SIGLIP2_TEXTS), PROJECTION]).astype(np.float64)
        reference_raw = golden_arrays["final_raw"].astype(np.float64)
        reference_norm = golden_arrays["final_normalized"].astype(np.float64)
        got_norm = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        cosines = (got_norm * reference_norm).sum(axis=1)
        max_raw_abs, max_raw_rel = _compare_tensor("final_raw", raw, reference_raw)
        check(
            cosines.min() >= MIN_COSINE_TARGET,
            f"final embedding cosine >= {MIN_COSINE_TARGET:g} "
            f"(min {cosines.min():.9f}, max_abs_raw {max_raw_abs:.3e}, rel {max_raw_rel:.3e})",
        )
        check(
            bool(np.all(np.isfinite(raw)) and np.allclose(np.linalg.norm(got_norm, axis=1), 1.0, atol=1e-6)),
            "final embedding is finite and normalizes to unit length",
        )

        # Determinism: second run must produce bitwise-identical output.
        raw_second = temp / "embedding_second.f32"
        _run(
            [
                str(binary),
                "encode",
                "--blob",
                str(blob),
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
