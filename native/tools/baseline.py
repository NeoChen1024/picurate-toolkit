"""Measure the FP32 CPU PyTorch baseline for the native CPU engine's fixed shapes."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable, cast

import numpy as np
import torch
from _common import (
    EG2_LONG_TEXT,
    EG2_QUERY_TEXT,
    EMBEDDINGGEMMA2_REPO,
    EMBEDDINGGEMMA2_REVISION,
    SIGLIP2_TEXTS,
    host_info,
    make_image,
    package_versions,
)


def _timed(fn: Callable[[], Any], warmup: int, repeats: int) -> tuple[list[float], Any]:
    result: Any = None
    for _ in range(warmup):
        result = fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        times.append((time.perf_counter() - start) * 1000.0)
    return times, result


def _case(model: str, name: str, kind: str, shape: dict, fn: Callable[[], Any], warmup: int, repeats: int) -> dict:
    times, result = _timed(fn, warmup, repeats)
    result_array = result.numpy() if torch.is_tensor(result) else np.asarray(result)
    if kind == "text":
        tokens = shape.get("tokens")
        throughput = (tokens / (statistics.median(times) / 1000.0)) if tokens else None
        unit = "tokens/s"
    else:
        throughput = (shape.get("images", 1) / (statistics.median(times) / 1000.0)) if kind == "image" else None
        unit = "images/s"
    case = {
        "model": model,
        "name": name,
        "kind": kind,
        "shape": shape,
        "repeats_ms": times,
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "throughput": throughput,
        "throughput_unit": unit,
        "output_shape": list(result_array.shape),
    }
    return case


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "golden" / "baseline.json")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("--warmup must be >= 0 and --repeats >= 1")
    if args.threads is not None:
        if args.threads < 1:
            parser.error("--threads must be positive")
        torch.set_num_threads(args.threads)

    torch.set_grad_enabled(False)
    from sentence_transformers import SentenceTransformer

    from picurate.common.siglip_image import PATCH, image_size_for_seq, load_image_tower, to_patches
    from picurate.common.siglip_text import load_text_encoder

    print("Loading EmbeddingGemma 2 (official reference, CPU FP32)...", flush=True)
    eg2 = SentenceTransformer(
        EMBEDDINGGEMMA2_REPO,
        revision=EMBEDDINGGEMMA2_REVISION,
        device="cpu",
        model_kwargs={"dtype": torch.float32},
        config_kwargs={"audio_config": None},
        processor_kwargs={"revision": EMBEDDINGGEMMA2_REVISION},
    )
    eg2_transformer = cast(Any, eg2[0])
    query_prompt = eg2.prompts["query"]
    landscape = make_image("landscape_320x240")
    cases = []

    query_features = eg2_transformer.preprocess([EG2_QUERY_TEXT], prompt=query_prompt)
    query_tokens = int(query_features["attention_mask"].sum())
    cases.append(
        _case(
            "embeddinggemma2",
            "text_query",
            "text",
            {"prompt": "query", "tokens": query_tokens, "batch": 1},
            lambda: eg2.encode(
                [EG2_QUERY_TEXT], prompt=query_prompt, normalize_embeddings=True, convert_to_numpy=True, batch_size=1
            ),
            args.warmup,
            args.repeats,
        )
    )
    long_features = eg2_transformer.preprocess([EG2_LONG_TEXT])
    long_tokens = int(long_features["attention_mask"].sum())
    cases.append(
        _case(
            "embeddinggemma2",
            "text_long",
            "text",
            {"tokens": long_tokens, "batch": 1},
            lambda: eg2.encode([EG2_LONG_TEXT], normalize_embeddings=True, convert_to_numpy=True, batch_size=1),
            args.warmup,
            args.repeats,
        )
    )
    for budget in (70, 280):
        processing_kwargs = {"image": {"max_soft_tokens": budget}}
        image_features = eg2_transformer.preprocess([{"image": landscape}], processing_kwargs=processing_kwargs)
        soft_tokens = int((image_features["input_ids"] == 258880).sum())
        shape = {
            "max_soft_tokens": budget,
            "actual_soft_tokens": soft_tokens,
            "padded_patches": int(image_features["pixel_values"].shape[1]),
            "batch": 1,
            "image": "landscape_320x240",
        }
        cases.append(
            _case(
                "embeddinggemma2",
                f"image_budget_{budget}",
                "image",
                shape,
                lambda pk=processing_kwargs: eg2.encode(
                    [{"image": landscape}],
                    processing_kwargs=pk,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    batch_size=1,
                ),
                args.warmup,
                args.repeats,
            )
        )

    print("Loading SigLIP2 reference towers (CPU FP32, sdpa)...", flush=True)
    text_encoder = cast(Any, load_text_encoder(device="cpu", dtype=torch.float32))
    image_tower = cast(Any, load_image_tower(device="cpu", dtype=torch.float32, attention="sdpa"))

    siglip_text = SIGLIP2_TEXTS[0]
    cases.append(
        _case(
            "siglip2",
            "text_64",
            "text",
            {"tokens": 64, "batch": 1, "text": siglip_text},
            lambda: text_encoder.encode([siglip_text]),
            args.warmup,
            args.repeats,
        )
    )

    def encode_siglip_images(seq_len: int) -> Any:
        raw, coord = to_patches(landscape, seq_len)
        n = raw.shape[0]
        patches = torch.zeros((1, seq_len, PATCH * PATCH * 3), dtype=torch.float32)
        coords = torch.zeros((1, seq_len, 2), dtype=torch.int64)
        valid = torch.zeros((1, seq_len), dtype=torch.bool)
        patches[0, :n].copy_(torch.from_numpy((raw.astype(np.float32) / 255.0 - 0.5) / 0.5))
        coords[0, :n].copy_(torch.from_numpy(coord.astype(np.int64)))
        valid[0, :n] = True
        return image_tower({"patches": patches, "patch_coord": coords, "patch_valid": valid}).float().cpu().numpy()

    for seq_len in (256, 1024):
        raw, _ = to_patches(landscape, seq_len)
        height, width = image_size_for_seq(landscape.height, landscape.width, seq_len)
        shape = {
            "seq_len": seq_len,
            "valid_patches": int(raw.shape[0]),
            "resized_hw": [height, width],
            "batch": 1,
            "image": "landscape_320x240",
        }
        cases.append(
            _case(
                "siglip2",
                f"image_seq_{seq_len}",
                "image",
                shape,
                lambda n=seq_len: encode_siglip_images(n),
                args.warmup,
                args.repeats,
            )
        )

    report = {
        "format": 1,
        "reference": "PyTorch CPU FP32 baseline (official EmbeddingGemma 2 pipeline; repository SigLIP2 towers)",
        "host": host_info(),
        "packages": package_versions(),
        "torch": torch.__version__,
        "device": "cpu",
        "dtype": "float32",
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "cases": cases,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}\n")
    print(f"{'model':16} {'case':20} {'median ms':>10} {'min ms':>10} {'shape'}")
    for case in cases:
        print(f"{case['model']:16} {case['name']:20} {case['median_ms']:10.2f} {case['min_ms']:10.2f} {case['shape']}")


if __name__ == "__main__":
    main()
