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
from collections.abc import Sequence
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
from picurate.dedupe.calibrate import VARIANTS, default_variants  # noqa: E402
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


def _jaccard(a: set[Any], b: set[Any]) -> float | None:
    if not a and not b:
        return None
    union = len(a | b)
    return len(a & b) / union


def _round_optional(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)


def _fmt_jaccard(value: float | None) -> str:
    return "n/a (no pairs)" if value is None else f"{value:.4f}"


def _format_threshold_line(t_key: str, tr: dict[str, Any]) -> str:
    return (
        f"    threshold <= {t_key:>4s}: pairs {tr['ref_pairs']} -> {tr['cand_pairs']} "
        f"(jaccard={_fmt_jaccard(tr['pair_jaccard'])}), "
        f"groups {tr['ref_groups']} -> {tr['cand_groups']} "
        f"(jaccard={_fmt_jaccard(tr['group_jaccard'])})"
    )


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
            "pair_jaccard": _round_optional(_jaccard(pa, pb), 4),
            "ref_groups": len(ga),
            "cand_groups": len(gb),
            "group_jaccard": _round_optional(_jaccard(set(ga), set(gb)), 4),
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


def _synthesize_variants(
    pil_images: Sequence[PIL.Image.Image],
    subset_indices: Sequence[int],
    variants: Sequence[str],
    out_dir: Path,
) -> tuple[dict[str, list[Path]], list[Path]]:
    """Synthesize lossy copies into ``out_dir`` using calibrate.VARIANTS and return per-variant and flat file lists."""
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        raise ValueError(f"Unknown variants {unknown}; available: {', '.join(VARIANTS)}")
    by_variant: dict[str, list[Path]] = {v: [] for v in variants}
    flat_paths: list[Path] = []
    for v in variants:
        fn = VARIANTS[v]
        for idx in subset_indices:
            out_path = out_dir / f"{idx:05d}_{v}.png"
            # Lossless PNG preserves the exact pixels produced by VARIANTS[v] so every backend sees identical inputs.
            fn(pil_images[idx].convert("RGB")).save(out_path, format="PNG")
            by_variant[v].append(out_path)
            flat_paths.append(out_path)
    return by_variant, flat_paths


def _split_variant_embeddings(
    vecs: np.ndarray,
    variants: Sequence[str],
    subset_count: int,
) -> dict[str, np.ndarray]:
    expected = len(variants) * subset_count
    if vecs.shape[0] != expected:
        raise ValueError(f"Expected {expected} variant embeddings, got {vecs.shape[0]}")
    out: dict[str, np.ndarray] = {}
    offset = 0
    for v in variants:
        out[v] = vecs[offset : offset + subset_count]
        offset += subset_count
    return out


def _nearest_other_distances(embeddings: np.ndarray, subset_indices: Sequence[int]) -> np.ndarray:
    """Raw Euclidean distance from each index in ``subset_indices`` to its closest different row in ``embeddings``."""
    emb = np.asarray(embeddings, dtype=np.float64)
    n = emb.shape[0]
    if n < 2 or not subset_indices:
        return np.empty(0, dtype=np.float64)
    out = np.empty(len(subset_indices), dtype=np.float64)
    for row_i, orig_idx in enumerate(subset_indices):
        d = np.linalg.norm(emb - emb[orig_idx], axis=1)
        d[orig_idx] = np.inf
        out[row_i] = float(np.min(d))
    return out


def _evaluate_synthetic_backend(
    orig_embeddings: np.ndarray,
    subset_indices: Sequence[int],
    variant_embeddings: dict[str, np.ndarray],
    thresholds: Sequence[float],
) -> dict[str, Any]:
    """Measure original-to-copy distances, threshold recall, and nearest-different-image margin for one backend."""
    orig_all = np.asarray(orig_embeddings, dtype=np.float64)
    orig_sub = orig_all[list(subset_indices)]

    nearest_other = _nearest_other_distances(orig_all, subset_indices)
    if nearest_other.size > 0:
        nearest_stats: dict[str, Any] | None = {
            "n": int(nearest_other.size),
            "min": round(float(np.min(nearest_other)), 5),
            "p05": round(float(np.quantile(nearest_other, 0.05)), 5),
            "median": round(float(np.median(nearest_other)), 5),
            "p95": round(float(np.quantile(nearest_other, 0.95)), 5),
            "max": round(float(np.max(nearest_other)), 5),
            "below_threshold": {f"{t:g}": int(np.sum(nearest_other <= t)) for t in thresholds},
        }
    else:
        nearest_stats = None

    variant_stats: dict[str, Any] = {}
    for v_name, copy_vecs in variant_embeddings.items():
        copy = np.asarray(copy_vecs, dtype=np.float64)
        if copy.shape != orig_sub.shape:
            raise ValueError(f"Variant {v_name!r} shape {copy.shape} does not match subset originals {orig_sub.shape}")
        dists = np.linalg.norm(orig_sub - copy, axis=1)
        if dists.size > 0:
            variant_stats[v_name] = {
                "n": int(dists.size),
                "median": round(float(np.median(dists)), 5),
                "p95": round(float(np.quantile(dists, 0.95)), 5),
                "max": round(float(np.max(dists)), 5),
                "recall": {f"{t:g}": round(float(np.mean(dists <= t)), 4) for t in thresholds},
            }
        else:
            variant_stats[v_name] = {
                "n": 0,
                "median": None,
                "p95": None,
                "max": None,
                "recall": {f"{t:g}": None for t in thresholds},
            }

    return {
        "nearest_other": nearest_stats,
        "variants": variant_stats,
    }


def _format_synthetic_summary(synthetic_report: dict[str, Any]) -> list[str]:
    lines = [
        f"\n=== Synthetic Lossy-Copy Evaluation "
        f"({synthetic_report['subset_count']} of {synthetic_report['sampled_count']} originals, "
        f"Raw Euclidean ||u - v||_2) ==="
    ]
    for backend, data in synthetic_report["backends"].items():
        lines.append(f"  {backend}:")
        no = data["nearest_other"]
        if no is None:
            lines.append("    nearest_other: n/a (<2 originals)")
        else:
            below_str = ", ".join(f"<={k}:{v}/{no['n']}" for k, v in no["below_threshold"].items())
            lines.append(
                f"    {'nearest_other':13s} (n={no['n']}): "
                f"min={no['min']:.4f}  p05={no['p05']:.4f}  median={no['median']:.4f}  "
                f"p95={no['p95']:.4f}  max={no['max']:.4f}  below={{{below_str}}}"
            )
        for v_name, vs in data["variants"].items():
            if vs["n"] == 0:
                lines.append(f"    {v_name:13s} (n=0): n/a")
            else:
                rec_str = ", ".join(f"<={k}:{r:.4f}" for k, r in vs["recall"].items())
                lines.append(
                    f"    {v_name:13s} (n={vs['n']}): "
                    f"median={vs['median']:.4f}  p95={vs['p95']:.4f}  max={vs['max']:.4f}  "
                    f"recall={{{rec_str}}}"
                )
    return lines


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
    parser.add_argument("--isa", choices=("auto", "avx2", "avx-vnni", "avx512f", "avx512"), default="auto")
    parser.add_argument("--binary", type=Path, default=NATIVE_ROOT / "target" / "release" / "picurate-cpu")
    parser.add_argument("--fp32-siglip2-dir", type=Path, default=NATIVE_ROOT / "models" / "siglip2")
    parser.add_argument("--int8-siglip2-dir", type=Path, default=NATIVE_ROOT / "models" / "siglip2-int8")
    parser.add_argument("--thresholds", default="0.1,0.5,1.5")
    parser.add_argument(
        "--synthetic-samples",
        type=int,
        default=32,
        help="Subset of sampled images to synthesize lossy copies for (0 disables)",
    )
    parser.add_argument(
        "--variants",
        default=",".join(default_variants),
        help=f"Comma-separated variants from calibrate.VARIANTS ({', '.join(VARIANTS)})",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    thresholds = [float(x) for x in args.thresholds.split(",") if x.strip()]
    variants = [x.strip() for x in args.variants.split(",") if x.strip()]
    unknown_variants = [v for v in variants if v not in VARIANTS]
    if unknown_variants:
        raise SystemExit(f"unknown variants {unknown_variants}; available: {', '.join(VARIANTS)}")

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

    subset_count = min(max(0, args.synthetic_samples), len(valid_paths)) if variants else 0
    subset_indices = sorted(random.Random(args.seed).sample(range(len(valid_paths)), subset_count)) if subset_count else []

    with tempfile.TemporaryDirectory(prefix="picurate-shadow-variants-") as synth_td:
        flat_variant_paths: list[Path] = []
        variant_pil_images: list[PIL.Image.Image] = []
        if subset_indices:
            t_syn = time.perf_counter()
            _, flat_variant_paths = _synthesize_variants(pil_images, subset_indices, variants, Path(synth_td))
            for p in flat_variant_paths:
                with PIL.Image.open(p) as im:
                    im.load()
                    variant_pil_images.append(im.convert("RGB"))
            print(
                f"[shadow] synthesized {len(flat_variant_paths)} lossy copies "
                f"({len(subset_indices)} originals x {variants}) in temp dir in {time.perf_counter() - t_syn:.2f}s",
                flush=True,
            )

        print(f"[shadow] encoding {len(valid_paths)} images with Python FP32 on {py_dev}...", flush=True)
        enc_fp32 = CLIPImageEncoder(device=py_dev, dtype="fp32", seq_len=args.seq_len)
        py_fp32 = np.vstack([enc_fp32.encode_pil_images(pil_images[s : s + 16]) for s in range(0, len(pil_images), 16)])
        py_fp32_var: np.ndarray | None = None
        if variant_pil_images:
            py_fp32_var = np.vstack(
                [enc_fp32.encode_pil_images(variant_pil_images[s : s + 16]) for s in range(0, len(variant_pil_images), 16)]
            )
        enc_fp32.close()

        py_fp16: np.ndarray | None = None
        py_fp16_var: np.ndarray | None = None
        if py_dev == "cuda":
            print(
                f"[shadow] encoding {len(valid_paths)} images with Python CUDA FP16 (production dedupe baseline)...",
                flush=True,
            )
            enc_fp16 = CLIPImageEncoder(device="cuda", dtype="fp16", seq_len=args.seq_len)
            py_fp16 = np.vstack([enc_fp16.encode_pil_images(pil_images[s : s + 16]) for s in range(0, len(pil_images), 16)])
            if variant_pil_images:
                py_fp16_var = np.vstack(
                    [enc_fp16.encode_pil_images(variant_pil_images[s : s + 16]) for s in range(0, len(variant_pil_images), 16)]
                )
            enc_fp16.close()
        pil_images.clear()
        variant_pil_images.clear()

        print(f"[shadow] encoding {len(valid_paths)} images with Rust picurate-cpu FP32 (isa={args.isa})...", flush=True)
        rust_fp32, t_rfp32 = _run_native_encode(
            args.binary, args.fp32_siglip2_dir, valid_paths, args.seq_len, args.threads, args.isa
        )
        print(f"[shadow] Rust FP32 finished in {t_rfp32:.2f}s ({len(valid_paths) / max(t_rfp32, 1e-9):.2f} img/s)", flush=True)
        rust_fp32_var: np.ndarray | None = None
        if flat_variant_paths:
            rust_fp32_var, t_rfp32_var = _run_native_encode(
                args.binary, args.fp32_siglip2_dir, flat_variant_paths, args.seq_len, args.threads, args.isa
            )
            print(
                f"[shadow] Rust FP32 synthetic copies finished in {t_rfp32_var:.2f}s "
                f"({len(flat_variant_paths) / max(t_rfp32_var, 1e-9):.2f} img/s)",
                flush=True,
            )

        print(f"[shadow] encoding {len(valid_paths)} images with Rust picurate-cpu W8A8 INT8 (isa={args.isa})...", flush=True)
        rust_int8, t_rint8 = _run_native_encode(
            args.binary, args.int8_siglip2_dir, valid_paths, args.seq_len, args.threads, args.isa
        )
        print(f"[shadow] Rust W8A8 finished in {t_rint8:.2f}s ({len(valid_paths) / max(t_rint8, 1e-9):.2f} img/s)", flush=True)
        rust_int8_var: np.ndarray | None = None
        if flat_variant_paths:
            rust_int8_var, t_rint8_var = _run_native_encode(
                args.binary, args.int8_siglip2_dir, flat_variant_paths, args.seq_len, args.threads, args.isa
            )
            print(
                f"[shadow] Rust W8A8 synthetic copies finished in {t_rint8_var:.2f}s "
                f"({len(flat_variant_paths) / max(t_rint8_var, 1e-9):.2f} img/s)",
                flush=True,
            )

    comparisons: dict[str, Any] = {}
    if py_fp16 is not None:
        comparisons["py_cuda_fp16_vs_py_fp32"] = _compare_embeddings(py_fp32, py_fp16, thresholds)
    comparisons["rust_fp32_vs_py_fp32"] = _compare_embeddings(py_fp32, rust_fp32, thresholds)
    comparisons["rust_w8a8_vs_py_fp32"] = _compare_embeddings(py_fp32, rust_int8, thresholds)
    comparisons["rust_w8a8_vs_rust_fp32"] = _compare_embeddings(rust_fp32, rust_int8, thresholds)

    synthetic_report: dict[str, Any] | None = None
    if subset_indices:
        backend_inputs: list[tuple[str, np.ndarray, np.ndarray]] = [("py_fp32", py_fp32, py_fp32_var)]
        if py_fp16 is not None and py_fp16_var is not None:
            backend_inputs.append(("py_cuda_fp16", py_fp16, py_fp16_var))
        assert rust_fp32_var is not None and rust_int8_var is not None
        backend_inputs.append(("rust_fp32", rust_fp32, rust_fp32_var))
        backend_inputs.append(("rust_w8a8", rust_int8, rust_int8_var))

        synthetic_backends: dict[str, Any] = {}
        for backend_name, orig_vecs, var_vecs in backend_inputs:
            by_var = _split_variant_embeddings(var_vecs, variants, len(subset_indices))
            synthetic_backends[backend_name] = _evaluate_synthetic_backend(orig_vecs, subset_indices, by_var, thresholds)
        synthetic_report = {
            "sampled_count": len(valid_paths),
            "subset_count": len(subset_indices),
            "variants": variants,
            "thresholds": thresholds,
            "backends": synthetic_backends,
        }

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
            print(_format_threshold_line(t_key, tr), flush=True)

    if synthetic_report is not None:
        for line in _format_synthetic_summary(synthetic_report):
            print(line, flush=True)

    report: dict[str, Any] = {
        "library_extension_counts": lib_ext_counts,
        "sampled_count": len(valid_paths),
        "sampled_extension_counts": sample_ext_counts,
        "py_skipped": py_skipped,
        "rust_fp32_seconds": round(t_rfp32, 3),
        "rust_w8a8_seconds": round(t_rint8, 3),
        "comparisons": comparisons,
    }
    if synthetic_report is not None:
        report["synthetic_pairs"] = synthetic_report
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[shadow] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
