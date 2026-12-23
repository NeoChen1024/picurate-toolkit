"""Read-only shadow comparison of picurate-cpu (FP32 & W8A8) against Python CLIPImageEncoder on a real image directory."""

from __future__ import annotations

import argparse
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import PIL.Image

TOOLS_DIR = Path(__file__).resolve().parent
NATIVE_ROOT = TOOLS_DIR.parent
REPO_ROOT = NATIVE_ROOT.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from picurate.common.images import standalone_items  # noqa: E402
from picurate.dedupe.encoder import CLIPImageEncoder  # noqa: E402


def _make_corrupt_iccp_png() -> bytes:
    """Synthesize a valid RGB PNG with an intentionally corrupted ancillary iCCP chunk CRC (as seen in Pixiv uploads)."""
    im = PIL.Image.effect_mandelbrot((96, 96), (-2.0, -1.5, 1.0, 1.5), 32).convert("RGB")
    import io

    buf = io.BytesIO()
    im.save(buf, format="PNG")
    raw = buf.getvalue()
    # Insert an ancillary `iCCP` chunk right after `IHDR` (8-byte sig + 25-byte IHDR = offset 33) with a bad CRC!
    iccp_data = b"badprofile\x00\x00" + zlib.compress(b"fake-icc-payload")
    bad_crc = (zlib.crc32(b"iCCP" + iccp_data) ^ 0xDEADBEEF) & 0xFFFFFFFF
    chunk = struct.pack(">I", len(iccp_data)) + b"iCCP" + iccp_data + struct.pack(">I", bad_crc)
    return raw[:33] + chunk + raw[33:]


def _connected_components(dist_mat: np.ndarray, threshold: float) -> tuple[set[tuple[int, int]], list[frozenset[int]]]:
    n = dist_mat.shape[0]
    adj: list[list[int]] = [[] for _ in range(n)]
    pairs: set[tuple[int, int]] = set()
    rows, cols = np.where(np.triu(dist_mat <= threshold, k=1))
    for i, j in zip(rows.tolist(), cols.tolist()):
        pairs.add((i, j))
        adj[i].append(j)
        adj[j].append(i)
    seen = [False] * n
    groups: list[frozenset[int]] = []
    for i in range(n):
        if seen[i] or not adj[i]:
            continue
        comp = []
        stack = [i]
        seen[i] = True
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in adj[cur]:
                if not seen[nxt]:
                    seen[nxt] = True
                    stack.append(nxt)
        groups.append(frozenset(comp))
    groups.sort(key=min)
    return pairs, groups


def _jaccard(a: set[Any], b: set[Any]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union else 1.0


def _compare_embeddings(
    ref: np.ndarray,
    cand: np.ndarray,
    thresholds: list[float],
) -> dict[str, Any]:
    a = np.asarray(ref, dtype=np.float64)
    b = np.asarray(cand, dtype=np.float64)
    n = a.shape[0]
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    dir_l2 = np.linalg.norm(a - b, axis=1)
    cos = (a * b).sum(axis=1) / np.maximum(na * nb, 1e-30)

    da = np.linalg.norm(a[:, None, :] - a[None, :, :], axis=-1)
    db = np.linalg.norm(b[:, None, :] - b[None, :, :], axis=-1)
    tri = np.triu_indices(n, k=1)
    pw_diff = np.abs(da[tri] - db[tri])

    da_nn = da.copy()
    db_nn = db.copy()
    np.fill_diagonal(da_nn, np.inf)
    np.fill_diagonal(db_nn, np.inf)
    top1 = float(np.mean(np.argmin(da_nn, axis=1) == np.argmin(db_nn, axis=1)))
    k = min(10, max(1, n - 1))
    t10_a = np.argpartition(da_nn, k, axis=1)[:, :k]
    t10_b = np.argpartition(db_nn, k, axis=1)[:, :k]
    rec10 = float(np.mean([len(set(t10_a[i]).intersection(t10_b[i])) / k for i in range(n)]))

    thresh_rows: dict[str, Any] = {}
    for t in thresholds:
        pa, ga = _connected_components(da, t)
        pb, gb = _connected_components(db, t)
        thresh_rows[f"{t:g}"] = {
            "ref_pairs": len(pa),
            "cand_pairs": len(pb),
            "pair_jaccard": round(_jaccard(pa, pb), 4),
            "ref_groups": len(ga),
            "cand_groups": len(gb),
            "group_jaccard": round(_jaccard(set(ga), set(gb)), 4),
        }

    return {
        "n": int(n),
        "ref_norm_mean": round(float(np.mean(na)), 4),
        "cand_norm_mean": round(float(np.mean(nb)), 4),
        "norm_ratio_mean": round(float(np.mean(nb / np.maximum(na, 1e-30))), 5),
        "direct_l2_mean": round(float(np.mean(dir_l2)), 5),
        "direct_l2_p95": round(float(np.quantile(dir_l2, 0.95)), 5),
        "direct_l2_max": round(float(np.max(dir_l2)), 5),
        "pw_l2_rmse": round(float(np.sqrt(np.mean(pw_diff**2))), 5),
        "pw_l2_p99": round(float(np.quantile(pw_diff, 0.99)), 5),
        "pw_l2_max": round(float(np.max(pw_diff)), 5),
        "euclid_knn_top1": round(top1, 4),
        "euclid_knn_rec10": round(rec10, 4),
        "mean_cosine": round(float(np.mean(cos)), 6),
        "min_cosine": round(float(np.min(cos)), 6),
        "thresholds": thresh_rows,
    }


def _sample_stratified(
    image_dir: Path,
    total_samples: int,
    ensure_per_ext: int,
    seed: int,
) -> tuple[list[Path], dict[str, int]]:
    items = standalone_items(str(image_dir), recursive=True)
    by_ext: dict[str, list[Path]] = defaultdict(list)
    for item in items:
        ext = os.path.splitext(item.path)[1].lower()
        by_ext[ext].append(image_dir / item.path)
    ext_counts = {k: len(v) for k, v in sorted(by_ext.items(), key=lambda kv: (-len(kv[1]), kv[0]))}
    if not items:
        raise SystemExit(f"no recognized images found under {image_dir}")

    rng = random.Random(seed)
    chosen_set: set[Path] = set()
    chosen: list[Path] = []

    # Guarantee coverage of rarer image formats present in the library (e.g. .webp, .gif, .bmp, .tiff).
    for ext in sorted(by_ext.keys()):
        pool = by_ext[ext]
        take = min(len(pool), ensure_per_ext)
        for p in rng.sample(pool, take):
            if len(chosen) < total_samples and p not in chosen_set:
                chosen_set.add(p)
                chosen.append(p)

    all_paths = [image_dir / it.path for it in items if (image_dir / it.path) not in chosen_set]
    rem = min(len(all_paths), max(0, total_samples - len(chosen)))
    if rem > 0:
        chosen.extend(rng.sample(all_paths, rem))
    chosen.sort()
    return chosen, ext_counts


def _run_native_encode(
    binary: Path,
    model_dir: Path,
    image_paths: list[Path],
    seq_len: int,
    threads: int,
    isa: str,
) -> tuple[np.ndarray, float]:
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        req_path = td_path / "req.json"
        out_path = td_path / "out.f32"
        records = [{"images": [str(p)], "seq_len": seq_len} for p in image_paths]
        req_path.write_text(json.dumps(records), encoding="utf-8")
        t0 = time.perf_counter()
        cmd = [
            str(binary),
            "encode",
            "--threads",
            str(threads),
            "--isa",
            isa,
            "--ram",
            "--model-dir",
            str(model_dir),
            "--input-file",
            str(req_path),
            "--output",
            str(out_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.perf_counter() - t0
        if res.returncode != 0:
            raise RuntimeError(f"picurate-cpu failed on {model_dir.name}: {res.stderr.strip()}")
        vecs = np.fromfile(out_path, dtype="<f4").reshape(len(image_paths), -1)
        return vecs, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, required=True, help="Read-only image directory to sample")
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--ensure-per-ext", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--isa", choices=("auto", "avx2", "avx-vnni", "avx512"), default="auto")
    parser.add_argument("--binary", type=Path, default=NATIVE_ROOT / "target" / "release" / "picurate-cpu")
    parser.add_argument("--fp32-siglip2-dir", type=Path, default=NATIVE_ROOT / "models" / "siglip2")
    parser.add_argument("--int8-siglip2-dir", type=Path, default=NATIVE_ROOT / "models" / "siglip2-int8")
    parser.add_argument("--thresholds", default="0.1,0.5,1.5")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    thresholds = [float(x) for x in args.thresholds.split(",") if x.strip()]

    # 1. Quick synthetic verification of multi-format + corrupt-CRC PNG tolerance in picurate-cpu!
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        synth_paths: list[Path] = []
        base_im = PIL.Image.effect_mandelbrot((160, 120), (-2.0, -1.5, 1.0, 1.5), 32).convert("RGBA")
        for ext, fmt in [(".webp", "WEBP"), (".gif", "GIF"), (".bmp", "BMP"), (".tiff", "TIFF")]:
            p = td_p / f"test{ext}"
            (base_im.convert("RGB") if fmt in ("BMP",) else base_im).save(p, format=fmt)
            synth_paths.append(p)
        bad_png = td_p / "corrupt_iccp.png"
        bad_png.write_bytes(_make_corrupt_iccp_png())
        synth_paths.append(bad_png)
        synth_vecs, _ = _run_native_encode(args.binary, args.fp32_siglip2_dir, synth_paths, args.seq_len, args.threads, args.isa)
        assert synth_vecs.shape == (len(synth_paths), 1152) and np.isfinite(synth_vecs).all()
    print("[shadow] PASS synthetic format & corrupt-iCCP-CRC PNG check (WEBP, GIF, BMP, TIFF, bad-CRC PNG)", flush=True)

    # 2. Sample real read-only collection
    t_list = time.perf_counter()
    sampled_paths, lib_ext_counts = _sample_stratified(args.image_dir, args.samples, args.ensure_per_ext, args.seed)
    sample_ext_counts = dict(Counter(p.suffix.lower() for p in sampled_paths))
    print(
        f"[shadow] listed {sum(lib_ext_counts.values())} images ({lib_ext_counts}) in {time.perf_counter() - t_list:.2f}s; "
        f"sampled {len(sampled_paths)} ({sample_ext_counts})",
        flush=True,
    )

    # Decode sequentially in Python (gentle on NFS / spinning pools) and filter any genuinely unreadable file
    valid_paths: list[Path] = []
    pil_images: list[PIL.Image.Image] = []
    py_skipped: list[str] = []
    t_read = time.perf_counter()
    for p in sampled_paths:
        try:
            with PIL.Image.open(p) as im:
                im.load()
                pil_images.append(im.convert("RGB"))
                valid_paths.append(p)
        except Exception as exc:  # noqa: BLE001
            py_skipped.append(f"{p.name}: {exc}")
    print(
        f"[shadow] decoded {len(valid_paths)}/{len(sampled_paths)} sampled images sequentially in {time.perf_counter() - t_read:.2f}s "
        f"(py_skipped={len(py_skipped)})",
        flush=True,
    )

    import torch

    py_dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[shadow] encoding {len(valid_paths)} images with Python FP32 on {py_dev}...", flush=True)
    enc_fp32 = CLIPImageEncoder(device=py_dev, dtype="fp32", seq_len=args.seq_len)
    py_fp32_chunks = [enc_fp32.encode_pil_images(pil_images[s : s + 16]) for s in range(0, len(pil_images), 16)]
    py_fp32 = np.vstack(py_fp32_chunks)
    enc_fp32.close()

    py_fp16: np.ndarray | None = None
    if py_dev == "cuda":
        print(f"[shadow] encoding {len(valid_paths)} images with Python CUDA FP16 (production dedupe baseline)...", flush=True)
        enc_fp16 = CLIPImageEncoder(device="cuda", dtype="fp16", seq_len=args.seq_len)
        py_fp16 = np.vstack([enc_fp16.encode_pil_images(pil_images[s : s + 16]) for s in range(0, len(pil_images), 16)])
        enc_fp16.close()
    pil_images.clear()

    print(f"[shadow] encoding {len(valid_paths)} images with Rust picurate-cpu FP32 (isa={args.isa})...", flush=True)
    rust_fp32, t_rfp32 = _run_native_encode(args.binary, args.fp32_siglip2_dir, valid_paths, args.seq_len, args.threads, args.isa)
    print(f"[shadow] Rust FP32 finished in {t_rfp32:.2f}s ({len(valid_paths) / max(t_rfp32, 1e-9):.2f} img/s)", flush=True)

    print(f"[shadow] encoding {len(valid_paths)} images with Rust picurate-cpu W8A8 INT8 (isa={args.isa})...", flush=True)
    rust_int8, t_rint8 = _run_native_encode(args.binary, args.int8_siglip2_dir, valid_paths, args.seq_len, args.threads, args.isa)
    print(f"[shadow] Rust W8A8 finished in {t_rint8:.2f}s ({len(valid_paths) / max(t_rint8, 1e-9):.2f} img/s)", flush=True)

    comparisons: dict[str, Any] = {}
    if py_fp16 is not None:
        comparisons["py_cuda_fp16_vs_py_fp32"] = _compare_embeddings(py_fp32, py_fp16, thresholds)
    comparisons["rust_fp32_vs_py_fp32"] = _compare_embeddings(py_fp32, rust_fp32, thresholds)
    comparisons["rust_w8a8_vs_py_fp32"] = _compare_embeddings(py_fp32, rust_int8, thresholds)
    comparisons["rust_w8a8_vs_rust_fp32"] = _compare_embeddings(rust_fp32, rust_int8, thresholds)

    print("\n=== Shadow Comparison Summary (Unnormalized Raw Vectors, Euclidean ||u - v||_2) ===", flush=True)
    for name, row in comparisons.items():
        print(
            f"  {name:26s}: normR={row['norm_ratio_mean']:.5f}  "
            f"dirL2={row['direct_l2_mean']:.4f}(p95={row['direct_l2_p95']:.4f},max={row['direct_l2_max']:.4f})  "
            f"pwRMSE={row['pw_l2_rmse']:.4f}(p99={row['pw_l2_p99']:.4f},max={row['pw_l2_max']:.4f})  "
            f"kNN(top1={row['euclid_knn_top1']:.4f},rec10={row['euclid_knn_rec10']:.4f})  "
            f"cos(mean={row['mean_cosine']:.6f},min={row['min_cosine']:.6f})",
            flush=True,
        )
        for t_key, tr in row["thresholds"].items():
            print(
                f"    threshold <= {t_key:>4s}: pairs {tr['ref_pairs']} -> {tr['cand_pairs']} (jaccard={tr['pair_jaccard']:.4f}), "
                f"groups {tr['ref_groups']} -> {tr['cand_groups']} (jaccard={tr['group_jaccard']:.4f})",
                flush=True,
            )

    report = {
        "library_extension_counts": lib_ext_counts,
        "sampled_count": len(valid_paths),
        "sampled_extension_counts": sample_ext_counts,
        "py_skipped": py_skipped,
        "rust_fp32_seconds": round(t_rfp32, 3),
        "rust_w8a8_seconds": round(t_rint8, 3),
        "comparisons": comparisons,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[shadow] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
