"""Verify R3 image preprocessing, both vision towers, multimodal trace/final embeddings and the image HTTP API."""

from __future__ import annotations

import argparse
import base64
import json
import math
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from _common import compare_tensor as _compare_diff
from _common import free_port as _free_port
from _common import make_image
from _common import read_raw_f32 as _read_f32
from _common import read_raw_i32 as _read_i32
from _common import read_raw_i64 as _read_i64
from _common import read_raw_u8 as _read_u8
from _common import resolve_golden_file as _resolve_golden_file

MAX_REL_TARGET = 1e-4
MIN_COSINE = 0.99999
U8_TOLERANCE = 1
DEBUG = False


def _compare_tensor(name: str, got: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    if got.shape != reference.shape:
        raise AssertionError(f"{name}: shape {got.shape} != golden {reference.shape}")
    return _compare_diff(got, reference)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum(a.astype(np.float64) * b.astype(np.float64), axis=-1).min())


def _normalize_rows(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values.astype(np.float64), axis=1, keepdims=True)
    return values.astype(np.float64) / norms


def _normalized_truncated(raw: np.ndarray, dimensions: int) -> np.ndarray:
    truncated = raw[:, :dimensions].astype(np.float64)
    return truncated / np.linalg.norm(truncated, axis=1, keepdims=True)


def _image_paths(temp: Path) -> dict[str, Path]:
    paths = {}
    for name in ("landscape_320x240", "portrait_180x320"):
        path = temp / f"{name}.png"
        if not path.exists():
            make_image(name).save(path)
        paths[name] = path
    return paths


def _write_records(path: Path, records: list[Any]) -> None:
    path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")


def _run(command: list[str], timeout: float | None = None) -> float:
    started = time.perf_counter()
    result = subprocess.run(command, text=True, capture_output=True, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed ({result.returncode}): {' '.join(command)}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return time.perf_counter() - started


def _run_encode(
    binary: Path,
    model_dir: Path,
    records: list[Any],
    temp: Path,
    label: str,
    isa: str = "auto",
    dump: bool = False,
) -> tuple[np.ndarray, Path, float]:
    record_file = temp / f"{label}.input.json"
    _write_records(record_file, records)
    output = temp / f"{label}.raw.f32"
    dump_dir = temp / f"{label}.dump"
    command = [
        str(binary),
        "encode",
        "--model-dir",
        str(model_dir),
        "--isa",
        isa,
        "--input-file",
        str(record_file),
        "--output",
        str(output),
    ]
    if dump:
        command.extend(["--dump-dir", str(dump_dir)])
    elapsed = _run(command, timeout=1200)
    if dump_dir.exists():
        dump_dir = dump_dir.resolve()
    return np.fromfile(output, dtype="<f4"), dump_dir, elapsed


def _run_preprocess(
    binary: Path,
    model_dir: Path,
    images: list[Path],
    temp: Path,
    label: str,
    isa: str = "auto",
    max_soft_tokens: int | None = None,
    seq_len: int | None = None,
) -> tuple[Path, float]:
    dump_dir = temp / f"{label}.preprocess"
    command = [str(binary), "preprocess", "--model-dir", str(model_dir), "--isa", isa]
    for image in images:
        command.extend(["--image", str(image)])
    if max_soft_tokens is not None:
        command.extend(["--max-soft-tokens", str(max_soft_tokens)])
    if seq_len is not None:
        command.extend(["--seq-len", str(seq_len)])
    command.extend(["--dump-dir", str(dump_dir)])
    elapsed = _run(command, timeout=300)
    return dump_dir.resolve(), elapsed


def _http(method: str, url: str, payload: Any | None = None, timeout: float = 600.0) -> tuple[int, Any]:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            return response.status, json.loads(body) if body else None
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8")
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            parsed = body
        return error.code, parsed


def _wait_for_server(base_url: str, process: subprocess.Popen[Any], log_path: Path) -> None:
    deadline = time.time() + 60.0
    while time.time() < deadline:
        if process.poll() is not None:
            log = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
            raise RuntimeError(f"server exited early with {process.returncode}\n{log}")
        try:
            status, _ = _http("GET", base_url + "/health", timeout=2.0)
            if status == 200:
                return
        except OSError:
            pass
        time.sleep(0.2)
    log = log_path.read_text(encoding="utf-8") if log_path.exists() else ""
    raise RuntimeError(f"server did not become healthy\n{log}")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=root / "target" / "release" / "picurate-cpu")
    parser.add_argument("--embeddinggemma-dir", type=Path, default=root / "models" / "embeddinggemma2")
    parser.add_argument("--siglip2-dir", type=Path, default=root / "models" / "siglip2")
    parser.add_argument("--golden-root", type=Path, default=root / "golden")
    parser.add_argument("--isa", choices=("auto", "avx2", "avx-vnni", "avx512"), default="auto")
    parser.add_argument("--skip-api", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    binary = args.binary.resolve()
    gemma_blob = args.embeddinggemma_dir.resolve()
    siglip_blob = args.siglip2_dir.resolve()
    golden_root = args.golden_root.resolve()
    for label, path in (("binary", binary), ("EmbeddingGemma 2 dir", gemma_blob), ("SigLIP2 dir", siglip_blob)):
        if not path.exists():
            parser.error(f"{label} {path} not found")

    gemma_manifest = json.loads((golden_root / "embeddinggemma2" / "manifest.json").read_text(encoding="utf-8"))
    siglip_manifest = json.loads((golden_root / "siglip2" / "manifest.json").read_text(encoding="utf-8"))

    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        if condition:
            print(f"PASS  {message}")
        else:
            print(f"FAIL  {message}")
            failures.append(message)

    with tempfile.TemporaryDirectory(prefix="picurate-r3-") as temp_dir:
        temp = Path(temp_dir)
        images = _image_paths(temp)
        landscape = images["landscape_320x240"]
        portrait = images["portrait_180x320"]

        # ---------------- Preprocessing golden checks ----------------
        gemma_pixel_diffs: dict[str, int] = {}
        gemma_preprocess_dumps: dict[str, Path] = {}
        gemma_samples = {
            "image_landscape_280": ([landscape], 280),
            "interleaved_two_70": ([landscape, portrait], 70),
        }
        for sample_name, (sample_images, budget) in gemma_samples.items():
            sample_meta = next(sample for sample in gemma_manifest["samples"] if sample["name"] == sample_name)
            golden_path = _resolve_golden_file(golden_root, sample_meta["file"])
            with np.load(golden_path) as golden:
                golden_pv = golden["pixel_values"]
                golden_pos = golden["image_position_ids"]
                golden_valid = golden["image_valid"]
                golden_soft = golden["image_num_soft_tokens"]
            dump_dir, elapsed = _run_preprocess(
                binary, gemma_blob, sample_images, temp, f"pre_{sample_name}", isa=args.isa, max_soft_tokens=budget
            )
            gemma_preprocess_dumps[sample_name] = dump_dir
            manifest = json.loads((dump_dir / "preprocess.json").read_text(encoding="utf-8"))
            got_pv = np.fromfile(dump_dir / "pixel_values.f32", dtype="<f4").reshape(golden_pv.shape)
            got_pos = _read_i64(dump_dir / "image_position_ids.i64", list(golden_pos.shape))
            got_u8 = np.rint(got_pv * 255.0).astype(np.int64)
            ref_u8 = np.rint(golden_pv * 255.0).astype(np.int64)
            pixel_diff = int(np.abs(got_u8 - ref_u8)[golden_valid].max()) if golden_valid.any() else 0
            gemma_pixel_diffs[sample_name] = pixel_diff
            pos_ok = bool(np.array_equal(got_pos, golden_pos))
            soft_ok = list(map(int, manifest["num_soft_tokens"])) == [int(x) for x in golden_soft.tolist()]
            check(
                pixel_diff <= U8_TOLERANCE,
                f"EmbeddingGemma2 preprocessing {sample_name}: u8 pixel max diff {pixel_diff} <= {U8_TOLERANCE} ({elapsed:.2f}s)",
            )
            check(pos_ok, f"EmbeddingGemma2 preprocessing {sample_name}: image_position_ids match golden")
            check(
                soft_ok, f"EmbeddingGemma2 preprocessing {sample_name}: num_soft_tokens {manifest['num_soft_tokens']} match golden"
            )
            if args.verbose:
                print(f"      target shapes {manifest['target_shapes']}, valid patches {int(golden_valid.sum())}")

        siglip_raw_diffs: dict[str, int] = {}
        siglip_preprocess_dumps: dict[str, Path] = {}
        siglip_samples = {
            "image_landscape_1024": ([landscape], 1024),
            "image_batch_256": ([landscape, portrait], 256),
        }
        for sample_name, (sample_images, seq_len) in siglip_samples.items():
            sample_meta = next(sample for sample in siglip_manifest["samples"] if sample["name"] == sample_name)
            golden_path = _resolve_golden_file(golden_root, sample_meta["file"])
            with np.load(golden_path) as golden:
                golden_raw = golden["raw_patches"]
                golden_raw_coords = golden["raw_coords"]
                golden_patches = golden["patches"]
                golden_coords = golden["patch_coord"]
                golden_valid = golden["patch_valid"]
                golden_offsets = golden["image_offsets"]
                golden_shapes = golden["spatial_shapes"]
            dump_dir, elapsed = _run_preprocess(
                binary, siglip_blob, sample_images, temp, f"pre_{sample_name}", isa=args.isa, seq_len=seq_len
            )
            siglip_preprocess_dumps[sample_name] = dump_dir
            manifest = json.loads((dump_dir / "preprocess.json").read_text(encoding="utf-8"))
            got_raw = _read_u8(dump_dir / "raw_patches.u8", list(golden_raw.shape))
            got_raw_coords = _read_i32(dump_dir / "raw_coords.i32", list(golden_raw_coords.shape))
            got_patches = np.fromfile(dump_dir / "patches.f32", dtype="<f4").reshape(golden_patches.shape)
            got_coords = _read_i64(dump_dir / "patch_coord.i64", list(golden_coords.shape))
            got_valid = _read_u8(dump_dir / "patch_valid.u8", list(golden_valid.shape)).astype(bool)
            got_offsets = _read_i64(dump_dir / "image_offsets.i64", list(golden_offsets.shape))
            got_shapes = np.asarray(manifest["spatial_shapes"], dtype=np.int64)
            raw_diff = int(np.abs(got_raw.astype(np.int64) - golden_raw.astype(np.int64)).max()) if got_raw.size else 0
            siglip_raw_diffs[sample_name] = raw_diff
            patch_diff = float(np.abs(got_patches - golden_patches).max()) if got_patches.size else 0.0
            check(
                raw_diff <= U8_TOLERANCE,
                f"SigLIP2 preprocessing {sample_name}: raw u8 patch max diff {raw_diff} <= {U8_TOLERANCE} ({elapsed:.2f}s)",
            )
            check(
                patch_diff <= (U8_TOLERANCE / 127.5) + 1e-6,
                f"SigLIP2 preprocessing {sample_name}: normalized patch max diff {patch_diff:.3e}",
            )
            check(
                bool(np.array_equal(got_raw_coords, golden_raw_coords.astype(np.int32))),
                f"SigLIP2 preprocessing {sample_name}: raw_coords match golden",
            )
            check(bool(np.array_equal(got_coords, golden_coords)), f"SigLIP2 preprocessing {sample_name}: patch_coord match golden")
            check(bool(np.array_equal(got_valid, golden_valid)), f"SigLIP2 preprocessing {sample_name}: patch_valid match golden")
            check(
                bool(np.array_equal(got_offsets, golden_offsets)),
                f"SigLIP2 preprocessing {sample_name}: image_offsets match golden",
            )
            check(
                bool(np.array_equal(got_shapes, golden_shapes)), f"SigLIP2 preprocessing {sample_name}: spatial_shapes match golden"
            )

        # ---------------- EmbeddingGemma2 multimodal traces/finals ----------------
        gemma_records = {
            "image_landscape_280": [{"images": [str(landscape)], "max_soft_tokens": 280}],
            "interleaved_two_70": [
                {
                    "text": "Compare <|image|> with <|image|> in the test.",
                    "images": [str(landscape), str(portrait)],
                    "max_soft_tokens": 70,
                }
            ],
        }
        gemma_trace_names = ["vision_patch_embedding"]
        gemma_trace_names.extend(f"vision_layer_{i:02d}" for i in range(16))
        gemma_trace_names.extend(["vision_pooled_tokens", "vision_soft_tokens"])
        gemma_trace_names.extend(["text_embeddings_scaled", "text_ple"])
        gemma_trace_names.extend(f"text_layer_{i:02d}" for i in range(24))
        gemma_trace_names.extend(["text_final_norm", "text_projected", "projected_tokens", "final_raw"])

        for sample_name, records in gemma_records.items():
            sample_meta = next(sample for sample in gemma_manifest["samples"] if sample["name"] == sample_name)
            golden_path = _resolve_golden_file(golden_root, sample_meta["file"])
            with np.load(golden_path) as golden:
                golden_arrays = {name: golden[name] for name in golden.files}
            raw, dump_dir, elapsed = _run_encode(binary, gemma_blob, records, temp, f"eg2_{sample_name}", isa=args.isa, dump=True)
            raw = raw.reshape(golden_arrays["final_raw"].shape)
            layer_results: list[tuple[str, float, float]] = []
            for name in gemma_trace_names:
                got = _read_f32(dump_dir / f"{name}.f32", list(golden_arrays[name].shape))
                max_abs, max_rel = _compare_tensor(name, got, golden_arrays[name])
                layer_results.append((name, max_abs, max_rel))
                if args.verbose:
                    print(f"      {name:26s} max_abs={max_abs:.3e} max_rel={max_rel:.3e}")
            worst = max(layer_results, key=lambda item: item[2])
            cosine = _cosine(_normalize_rows(raw), golden_arrays["final_normalized"])
            raw_abs, raw_rel = _compare_tensor("final_raw", raw, golden_arrays["final_raw"])
            check(
                all(rel <= MAX_REL_TARGET for _, _, rel in layer_results),
                f"EmbeddingGemma2 {sample_name}: all vision/text traces max relative error <= {MAX_REL_TARGET:g} "
                f"(worst {worst[0]} rel {worst[2]:.3e}, abs {worst[1]:.3e}; {elapsed:.2f}s)",
            )
            check(
                cosine >= MIN_COSINE,
                f"EmbeddingGemma2 {sample_name}: final normalized cosine {cosine:.9f} >= {MIN_COSINE:g} "
                f"(raw max_abs {raw_abs:.3e}, rel {raw_rel:.3e})",
            )
            check(
                bool(
                    np.all(np.isfinite(raw))
                    and np.allclose(np.linalg.norm(raw, axis=1), np.linalg.norm(golden_arrays["final_raw"], axis=1), rtol=1e-4)
                ),
                f"EmbeddingGemma2 {sample_name}: final raw output finite and same order as golden",
            )

        # EmbeddingGemma2 determinism (repeat the smaller interleaved sample).
        first_raw, _, _ = _run_encode(binary, gemma_blob, gemma_records["interleaved_two_70"], temp, "eg2_det_a", isa=args.isa)
        second_raw, _, _ = _run_encode(binary, gemma_blob, gemma_records["interleaved_two_70"], temp, "eg2_det_b", isa=args.isa)
        check(first_raw.tobytes() == second_raw.tobytes(), "EmbeddingGemma2 repeat run is bitwise identical")

        # ---------------- SigLIP2 image traces/finals ----------------
        siglip_records = {
            "image_landscape_1024": [{"images": [str(landscape)], "seq_len": 1024}],
            "image_batch_256": [{"images": [str(landscape), str(portrait)], "seq_len": 256}],
        }
        siglip_trace_names = ["image_patch_embedding"]
        siglip_trace_names.extend(f"image_layer_{i:02d}" for i in range(27))
        siglip_trace_names.extend(["image_final_norm", "image_pool_projection"])

        _ = (gemma_pixel_diffs, gemma_preprocess_dumps)
        siglip_py_tower = None
        for sample_name, records in siglip_records.items():
            sample_meta = next(sample for sample in siglip_manifest["samples"] if sample["name"] == sample_name)
            golden_path = _resolve_golden_file(golden_root, sample_meta["file"])
            with np.load(golden_path) as golden:
                golden_arrays = {name: golden[name] for name in golden.files}
            raw, dump_dir, elapsed = _run_encode(binary, siglip_blob, records, temp, f"sig_{sample_name}", isa=args.isa, dump=True)
            raw = raw.reshape(golden_arrays["final_raw"].shape)
            trace_reference = golden_arrays
            trace_source = "golden"
            if 0 < siglip_raw_diffs[sample_name] <= U8_TOLERANCE:
                # When `fast_image_resize` produces a valid 1-LSB u8 rounding difference against PIL,
                # verify every intermediate layer trace against the PyTorch reference tower fed with
                # those exact preprocessed patches (while still checking final cosine >= 0.99999
                # against the recorded PIL-pixel golden below).
                import torch

                from picurate.common.siglip_image import load_image_tower

                if siglip_py_tower is None:
                    siglip_py_tower = load_image_tower(device="cpu", dtype=torch.float32, attention="sdpa")
                pre_dir = siglip_preprocess_dumps[sample_name]
                py_patches = torch.from_numpy(
                    np.fromfile(pre_dir / "patches.f32", dtype="<f4").reshape(golden_arrays["patches"].shape).copy()
                )
                py_coords = torch.from_numpy(_read_i64(pre_dir / "patch_coord.i64", list(golden_arrays["patch_coord"].shape)))
                py_valid = torch.from_numpy(
                    _read_u8(pre_dir / "patch_valid.u8", list(golden_arrays["patch_valid"].shape)).astype(bool)
                )
                captures: dict[str, np.ndarray] = {}
                handles = [
                    siglip_py_tower.embeds.register_forward_hook(
                        lambda _m, _a, out: captures.__setitem__("image_patch_embedding", out.detach().cpu().numpy().copy())
                    ),
                    siglip_py_tower.norm.register_forward_hook(
                        lambda _m, _a, out: captures.__setitem__("image_final_norm", out.detach().cpu().numpy().copy())
                    ),
                    siglip_py_tower.attn_pool.register_forward_hook(
                        lambda _m, _a, out: captures.__setitem__("image_pool_projection", out.detach().cpu().numpy().copy())
                    ),
                ]
                for idx, block in enumerate(siglip_py_tower.blocks):
                    handles.append(
                        block.register_forward_hook(
                            lambda _m, _a, out, i=idx: captures.__setitem__(
                                f"image_layer_{i:02d}", out.detach().cpu().numpy().copy()
                            )
                        )
                    )
                try:
                    with torch.no_grad():
                        _ = siglip_py_tower({"patches": py_patches, "patch_coord": py_coords, "patch_valid": py_valid})
                finally:
                    for h in handles:
                        h.remove()
                trace_reference = captures
                trace_source = "PyTorch FP32 on preprocessed patches"

            layer_results: list[tuple[str, float, float]] = []
            for name in siglip_trace_names:
                got = _read_f32(dump_dir / f"{name}.f32", list(trace_reference[name].shape))
                max_abs, max_rel = _compare_tensor(name, got, trace_reference[name])
                layer_results.append((name, max_abs, max_rel))
                if args.verbose:
                    print(f"      {name:26s} max_abs={max_abs:.3e} max_rel={max_rel:.3e} ({trace_source})")
            worst = max(layer_results, key=lambda item: item[2])
            cosine = _cosine(_normalize_rows(raw), golden_arrays["final_normalized"])
            raw_abs, raw_rel = _compare_tensor("final_raw", raw, golden_arrays["final_raw"])
            check(
                all(rel <= MAX_REL_TARGET for _, _, rel in layer_results),
                f"SigLIP2 {sample_name}: all image traces max relative error <= {MAX_REL_TARGET:g} vs {trace_source} "
                f"(worst {worst[0]} rel {worst[2]:.3e}, abs {worst[1]:.3e}; {elapsed:.2f}s)",
            )
            check(
                cosine >= MIN_COSINE,
                f"SigLIP2 {sample_name}: final normalized cosine {cosine:.9f} >= {MIN_COSINE:g} "
                f"(raw max_abs {raw_abs:.3e}, rel {raw_rel:.3e})",
            )
            final_raw_dump = _read_f32(dump_dir / "final_raw.f32", list(golden_arrays["final_raw"].shape))
            check(np.array_equal(final_raw_dump, raw), f"SigLIP2 {sample_name}: dumped final_raw matches output file")

        first_raw, _, _ = _run_encode(binary, siglip_blob, siglip_records["image_batch_256"], temp, "sig_det_a", isa=args.isa)
        second_raw, _, _ = _run_encode(binary, siglip_blob, siglip_records["image_batch_256"], temp, "sig_det_b", isa=args.isa)
        check(first_raw.tobytes() == second_raw.tobytes(), "SigLIP2 repeat image batch run is bitwise identical")

        # ---------------- HTTP API tests ----------------
        if not args.skip_api:
            port = _free_port()
            log_path = temp / "server.log"
            server_command = [
                str(binary),
                "serve",
                "--embeddinggemma-dir",
                str(gemma_blob),
                "--siglip2-dir",
                str(siglip_blob),
                "--isa",
                args.isa,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ]
            log_stream = log_path.open("w", encoding="utf-8")
            server = subprocess.Popen(server_command, stdout=log_stream, stderr=subprocess.STDOUT, text=True)
            base_url = f"http://127.0.0.1:{port}"
            try:
                _wait_for_server(base_url, server, log_path)
                status, models_body = _http("GET", base_url + "/v1/models")
                models_data = {item["id"]: item for item in models_body["data"]}
                check(
                    status == 200
                    and models_data["embeddinggemma-2"]["image_supported"] is True
                    and models_data["siglip2-so400m-patch16-naflex"]["image_supported"] is True,
                    "/v1/models reports full image support for both models",
                )
                landscape_url = "data:image/png;base64," + base64.b64encode(landscape.read_bytes()).decode("ascii")
                portrait_url = "data:image/png;base64," + base64.b64encode(portrait.read_bytes()).decode("ascii")

                def image_part(url: str) -> dict[str, Any]:
                    return {"type": "image_url", "image_url": {"url": url}}

                # EmbeddingGemma2 image-only request using a flat content-part array (default budget 280).
                started = time.perf_counter()
                status, body = _http(
                    "POST",
                    base_url + "/v1/embeddings",
                    {
                        "model": "embeddinggemma-2",
                        "input": [image_part(landscape_url)],
                    },
                )
                elapsed = time.perf_counter() - started
                ok = (
                    status == 200
                    and body.get("model") == "embeddinggemma-2"
                    and body.get("object") == "list"
                    and len(body.get("data", [])) == 1
                )
                check(ok, f"API EmbeddingGemma2 image-only request succeeds in {elapsed:.2f}s")
                if ok:
                    vector = np.asarray(body["data"][0]["embedding"], dtype=np.float64).reshape(1, 768)
                    golden_path = _resolve_golden_file(
                        golden_root,
                        next(s["file"] for s in gemma_manifest["samples"] if s["name"] == "image_landscape_280"),
                    )
                    with np.load(golden_path) as golden_file:
                        golden = golden_file["final_normalized"]
                    cosine = _cosine(vector, golden)
                    check(cosine >= MIN_COSINE, f"API EmbeddingGemma2 image-only cosine {cosine:.9f} >= {MIN_COSINE:g}")
                    check(
                        abs(float(np.linalg.norm(vector[0])) - 1.0) <= 1e-5,
                        "API EmbeddingGemma2 image-only vector is L2-normalized",
                    )

                # EmbeddingGemma2 interleaved two images, budget 70, MRL dimensions 256, base64 encoding.
                status, body = _http(
                    "POST",
                    base_url + "/v1/embeddings",
                    {
                        "model": "embeddinggemma-2",
                        "input": [
                            [
                                {"type": "text", "text": "Compare "},
                                image_part(landscape_url),
                                {"type": "text", "text": " with "},
                                image_part(portrait_url),
                                {"type": "text", "text": " in the test."},
                            ]
                        ],
                        "max_soft_tokens": 70,
                        "dimensions": 256,
                        "encoding_format": "base64",
                    },
                )
                interleaved_golden = np.load(
                    _resolve_golden_file(
                        golden_root, next(s["file"] for s in gemma_manifest["samples"] if s["name"] == "interleaved_two_70")
                    )
                )
                expected_mrl = _normalized_truncated(interleaved_golden["final_raw"], 256)
                if status == 200 and len(body.get("data", [])) == 1:
                    encoded = body["data"][0]["embedding"]
                    decoded = np.frombuffer(base64.b64decode(encoded), dtype="<f4").astype(np.float64).reshape(1, 256)
                    cosine = _cosine(decoded, expected_mrl)
                    check(
                        cosine >= MIN_COSINE,
                        f"API EmbeddingGemma2 interleaved budget70 MRL256 base64 cosine {cosine:.9f} >= {MIN_COSINE:g}",
                    )
                    check(
                        abs(float(np.linalg.norm(decoded[0])) - 1.0) <= 1e-5, "API EmbeddingGemma2 MRL256 response is L2-normalized"
                    )
                else:
                    check(False, f"API EmbeddingGemma2 interleaved request failed: status {status}, body {body}")

                # SigLIP2 image-only request at the fixed 1024-patch budget.
                started = time.perf_counter()
                status, body = _http(
                    "POST",
                    base_url + "/v1/embeddings",
                    {
                        "model": "siglip2-so400m-patch16-naflex",
                        "input": [[image_part(landscape_url)]],
                    },
                )
                elapsed = time.perf_counter() - started
                siglip_image_golden = np.load(
                    _resolve_golden_file(
                        golden_root, next(s["file"] for s in siglip_manifest["samples"] if s["name"] == "image_landscape_1024")
                    )
                )
                if status == 200 and len(body.get("data", [])) == 1:
                    vector = np.asarray(body["data"][0]["embedding"], dtype=np.float64).reshape(1, 1152)
                    cosine = _cosine(vector, siglip_image_golden["final_normalized"])
                    check(cosine >= MIN_COSINE, f"API SigLIP2 image-only cosine {cosine:.9f} >= {MIN_COSINE:g} ({elapsed:.2f}s)")
                    check(abs(float(np.linalg.norm(vector[0])) - 1.0) <= 1e-5, "API SigLIP2 image-only vector is L2-normalized")
                else:
                    check(False, f"API SigLIP2 image-only request failed: status {status}, body {body}")

                # SigLIP2 text still works from the full blob.
                siglip_text_golden = np.load(
                    _resolve_golden_file(golden_root, next(s["file"] for s in siglip_manifest["samples"] if s["name"] == "texts"))
                )
                status, body = _http(
                    "POST",
                    base_url + "/v1/embeddings",
                    {"model": "siglip2-so400m-patch16-naflex", "input": ["a photo of a cat"]},
                )
                if status == 200 and len(body.get("data", [])) == 1:
                    vector = np.asarray(body["data"][0]["embedding"], dtype=np.float64).reshape(1, 1152)
                    cosine = _cosine(vector, siglip_text_golden["final_normalized"][:1])
                    check(cosine >= MIN_COSINE, f"API SigLIP2 text cosine {cosine:.9f} >= {MIN_COSINE:g}")
                else:
                    check(False, f"API SigLIP2 text request failed: status {status}, body {body}")

                # Validation checks (fast; no inference should run).
                validation_cases = [
                    (
                        "SigLIP2 mixed text+image entry rejected",
                        {
                            "model": "siglip2-so400m-patch16-naflex",
                            "input": [[{"type": "text", "text": "hello"}, image_part(landscape_url)]],
                        },
                        400,
                    ),
                    (
                        "SigLIP2 multiple images in one entry rejected",
                        {
                            "model": "siglip2-so400m-patch16-naflex",
                            "input": [[image_part(landscape_url), image_part(portrait_url)]],
                        },
                        400,
                    ),
                    (
                        "SigLIP2 max_soft_tokens rejected",
                        {
                            "model": "siglip2-so400m-patch16-naflex",
                            "input": [image_part(landscape_url)],
                            "max_soft_tokens": 280,
                        },
                        400,
                    ),
                    (
                        "EmbeddingGemma2 unsupported max_soft_tokens rejected",
                        {
                            "model": "embeddinggemma-2",
                            "input": [image_part(landscape_url)],
                            "max_soft_tokens": 123,
                        },
                        400,
                    ),
                    (
                        "invalid base64 data URL rejected",
                        {
                            "model": "embeddinggemma-2",
                            "input": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,not-base64"}}],
                        },
                        400,
                    ),
                    (
                        "unknown content part type rejected",
                        {
                            "model": "embeddinggemma-2",
                            "input": [[{"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64,AAAA"}}]],
                        },
                        400,
                    ),
                ]
                for description, payload, expected_status in validation_cases:
                    status, body = _http("POST", base_url + "/v1/embeddings", payload)
                    ok = (
                        status == expected_status
                        and isinstance(body, dict)
                        and isinstance(body.get("error"), dict)
                        and "message" in body["error"]
                    )
                    check(ok, f"API validation: {description} (status {status})")
            finally:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                log_stream.close()

    if failures:
        print(f"R3 CHECK FAILED: {len(failures)} failure(s)")
        sys.exit(1)
    print("R3 CHECK PASSED")


if __name__ == "__main__":
    main()
