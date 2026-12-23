"""GPU-accelerated W8A8 calibrator (SmoothQuant + weight clipping + GPTQ + offline Pre-Norm folding)."""

from __future__ import annotations

import argparse
import io
import math
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import numpy as np
import PIL.Image
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from _common import (
    EG2_LONG_TEXT,
    EG2_QUERY_TEXT,
    EG2_ZH_TEXT,
    EMBEDDINGGEMMA2_REPO,
    EMBEDDINGGEMMA2_REVISION,
    PIXAI_TAGGER_REPO,
    PIXAI_TAGGER_REVISION,
    SIGLIP2_REPO,
    SIGLIP2_REVISION,
    SIGLIP2_TEXTS,
    make_audio,
    make_image,
)
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.numpy import save_file
from sentence_transformers import SentenceTransformer

from picurate.common.siglip_image import PATCH, load_image_tower, to_patches
from picurate.common.siglip_text import load_text_encoder

ALPHA_GRID: tuple[float, ...] = (0.0, 0.25, 0.40, 0.50, 0.60)
MAX_SMOOTH_SCALE = 32.0
DEAD_CHANNEL_FLOOR_RATIO = 0.05
SUBSAMPLE_TOKENS = 2048
GPTQ_BLOCK_SIZE = 32
GPTQ_PERCDAMP = 0.01
CLIP_STEPS = 16
CLIP_MIN_RATIO = 0.85
CLIP_ROW_TILE = 512
ALPHA_ROW_TILE = 1024

FLICKR30K_REPO = "nlphuji/flickr30k"
FLICKR30K_REVISION = "cd91f9a00273ce2e1584511cba8c10b917c488a3"
FLICKR30K_PATTERNS: tuple[str, ...] = ("TEST/test/*.parquet",)

COCO_REPO = "HuggingFaceM4/COCO"
COCO_REVISION = "29bc9e9117edd016db886abecb3c6f5c2e7f7c2b"
COCO_PATTERNS: tuple[str, ...] = ("2014/coco-validation-*.parquet",)

WIKIPEDIA_REPO = "wikimedia/wikipedia"
WIKIPEDIA_REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
WIKIPEDIA_LANGS: tuple[str, ...] = ("20231101.en", "20231101.zh", "20231101.ja")

FLEURS_REPO = "google/fleurs"
FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
FLEURS_PATTERNS: tuple[str, ...] = (
    "parquet-data/en_us/validation-*.parquet",
    "parquet-data/cmn_hans_cn/validation-*.parquet",
    "parquet-data/ja_jp/validation-*.parquet",
)

ESC50_REPO = "ashraq/esc50"
ESC50_REVISION = "e3e2a63ffff66b9a9735524551e3818e96af03ee"
ESC50_PATTERNS: tuple[str, ...] = ("data/*.parquet",)

LIBRISPEECH_REPO = "openslr/librispeech_asr"
LIBRISPEECH_REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
LIBRISPEECH_PATTERNS: tuple[str, ...] = ("all/test.other/*.parquet",)

_QKV_RE = re.compile(r"^(?P<prefix>.+)\.self_attn\.(?P<proj>q_proj|k_proj|v_proj)(?P<linear>\.linear)?$")
_GATE_UP_RE = re.compile(r"^(?P<prefix>.+)\.mlp\.(?P<proj>gate_proj|up_proj)(?P<linear>\.linear)?$")
_EG2_OTHER_RE = re.compile(
    r"^(?:language_model\.layers\.\d+\.(?:self_attn\.o_proj|mlp\.down_proj|"
    r"ple_block\.per_layer_input_gate|ple_block\.per_layer_projection)|"
    r"vision_tower\.encoder\.layers\.\d+\.(?:self_attn\.o_proj\.linear|mlp\.down_proj\.linear)|"
    r"language_model\.ple\.per_layer_model_projection|"
    r"audio_tower\.layers\.\d+\.(?:feed_forward[12]\.ffw_layer_[12]\.linear|"
    r"self_attn\.(?:q_proj|k_proj|v_proj|post)\.linear|"
    r"lconv1d\.(?:linear_start|linear_end)\.linear))$"
)
_SIGLIP_TEXT_LAYER_RE = re.compile(r"^layers\.(\d+)\.(self_attn|mlp)\.(q_proj|k_proj|v_proj|out_proj|fc1|fc2)$")
_SIGLIP_IMAGE_LAYER_RE = re.compile(r"^blocks\.(\d+)\.(attn|mlp)\.(qkv|proj|fc1|fc2)$")
_TAGGER_BLOCK_RE = re.compile(r"^blocks\.(\d+)\.(attn|mlp)\.(qkv|proj|fc1|fc2)$")


@dataclass
class QuantizedLinear:
    """Offline-quantized W8A8 tensor ready for VNNI/AVX2 packing."""

    q_weight: np.ndarray  # int8 [out_dim, in_dim]
    weight_scale: np.ndarray  # float32 [out_dim]
    smooth_inv: np.ndarray | None  # float32 [in_dim], None when folded into Pre-Norm or alpha == 0


@dataclass
class CalibrationResult:
    model_name: str
    quant_tensors: dict[str, QuantizedLinear]
    norm_overrides: dict[str, np.ndarray]  # checkpoint norm key -> folded float32 vector
    report: dict[str, Any]


@dataclass
class LinearMember:
    module: nn.Linear
    # Usually 1 tensor; for SigLIP2 vision fused `attn.qkv`, 3 equal-sized slices `[q, k, v]`.
    tensor_names: list[str]


@dataclass
class ProjectionGroup:
    name: str
    members: list[LinearMember]
    in_dim: int
    # Preceding unshared norm module & its checkpoint tensor key(s), if offline folding is exact.
    fold_norm_module: nn.Module | None = None
    fold_weight_key: str | None = None
    fold_bias_key: str | None = None
    # Streaming GPU statistics collected over valid (non-padding) calibration tokens.
    token_count: int = 0
    act_max: torch.Tensor | None = None
    hessian: torch.Tensor | None = None
    samples: list[torch.Tensor] = field(default_factory=list)
    sample_rows: int = 0


# ---------------------------------------------------------------------------
# Local cached HuggingFace Parquet dataset loader (strictly disjoint calib/val)
# ---------------------------------------------------------------------------


def _ensure_parquet_shards(
    repo_id: str,
    revision: str,
    allow_patterns: tuple[str, ...],
    expected_min: int,
) -> list[Path]:
    """Resolve pinned Parquet shards from local HuggingFace cache first; download once only if absent."""
    patterns = list(allow_patterns)
    matched: list[Path] = []
    try:
        snap = Path(
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                revision=revision,
                allow_patterns=patterns,
                local_files_only=True,
            )
        )
        for pat in patterns:
            matched.extend(snap.glob(pat))
        matched = sorted({p for p in matched if p.is_file()})
    except Exception:
        matched = []
    if len(matched) < expected_min:
        print(f"[calibrate] downloading {repo_id}@{revision[:12]} to local cache...", flush=True)
        snap = Path(
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                revision=revision,
                allow_patterns=patterns,
                max_workers=8,
            )
        )
        matched = []
        for pat in patterns:
            matched.extend(snap.glob(pat))
        matched = sorted({p for p in matched if p.is_file()})
    if len(matched) < expected_min:
        raise SystemExit(f"{repo_id}: found {len(matched)} parquet shards, expected at least {expected_min}")
    return matched


def _sample_images_from_parquet(
    shards: list[Path],
    columns: list[str],
    quota: int,
    rng: np.random.Generator,
) -> tuple[list[PIL.Image.Image], list[str]]:
    """Uniformly sample photos and captions across local Parquet shards and row groups."""
    if quota <= 0:
        return [], []
    pfs = [pq.ParquetFile(p) for p in shards]
    rg_pairs = [(pf_i, rg_i) for pf_i, pf in enumerate(pfs) for rg_i in range(pf.num_row_groups)]
    rg_order = rng.permutation(len(rg_pairs))
    target_groups = min(len(rg_pairs), max(8, quota // 8))
    per_group_cap = max(4, math.ceil(quota / max(target_groups, 1)) + 2)

    out_imgs: list[PIL.Image.Image] = []
    out_caps: list[str] = []
    for ord_idx in rg_order:
        pf_i, rg_i = rg_pairs[int(ord_idx)]
        tbl = pfs[pf_i].read_row_group(rg_i, columns=columns).to_pydict()
        n_rows = len(tbl["image"])
        row_order = rng.permutation(n_rows)
        taken_here = 0
        for r_idx in row_order:
            ri = int(r_idx)
            im_entry = tbl["image"][ri]
            raw_bytes = im_entry.get("bytes") if isinstance(im_entry, dict) else None
            if not isinstance(raw_bytes, (bytes, bytearray)):
                continue
            with PIL.Image.open(io.BytesIO(raw_bytes)) as im:
                if im.width < 64 or im.height < 64:
                    continue
                out_imgs.append(im.convert("RGB"))
            if "caption" in tbl:
                cap = tbl["caption"][ri]
                if isinstance(cap, list):
                    out_caps.extend(str(c).strip() for c in cap[:2] if str(c).strip())
                elif isinstance(cap, str) and cap.strip():
                    out_caps.append(cap.strip())
            elif "sentences" in tbl:
                sent = tbl["sentences"][ri]
                if isinstance(sent, dict):
                    raw_s = sent.get("raw")
                    if isinstance(raw_s, str) and raw_s.strip():
                        out_caps.append(raw_s.strip())
                    elif isinstance(raw_s, list) and raw_s:
                        out_caps.extend(str(c).strip() for c in raw_s[:2] if str(c).strip())
            taken_here += 1
            if len(out_imgs) >= quota or taken_here >= per_group_cap:
                break
        if len(out_imgs) >= quota:
            break
    if len(out_imgs) < quota:
        raise SystemExit(f"sampled only {len(out_imgs)}/{quota} valid images from {shards[0].parent}")
    return out_imgs, out_caps


def _sample_wiki_from_parquet(
    shards: list[Path],
    quota: int,
    rng: np.random.Generator,
) -> list[str]:
    """Uniformly sample short snippets and multi-paragraph articles across Wikipedia Parquet shards."""
    if quota <= 0:
        return []
    pfs = [pq.ParquetFile(p) for p in shards]
    rg_pairs = [(pf_i, rg_i) for pf_i, pf in enumerate(pfs) for rg_i in range(pf.num_row_groups)]
    rg_order = rng.permutation(len(rg_pairs))
    target_groups = min(len(rg_pairs), 8)
    per_group_cap = max(4, math.ceil(quota / max(target_groups, 1)) + 2)

    texts: list[str] = []
    for ord_idx in rg_order:
        pf_i, rg_i = rg_pairs[int(ord_idx)]
        tbl = pfs[pf_i].read_row_group(rg_i, columns=["title", "text"]).to_pydict()
        n_rows = len(tbl["text"])
        row_order = rng.permutation(n_rows)
        taken_here = 0
        for r_idx in row_order:
            ri = int(r_idx)
            title = str(tbl["title"][ri] or "").strip()
            body = str(tbl["text"][ri] or "").strip()
            if len(body) < 80:
                continue
            if len(texts) % 2 == 0:
                snippet = body.splitlines()[0][:240]
                texts.append(f"{title}: {snippet}" if title else snippet)
            else:
                texts.append(f"title: {title or 'none'} | text: {body[:1800]}")
            taken_here += 1
            if len(texts) >= quota or taken_here >= per_group_cap:
                break
        if len(texts) >= quota:
            break
    if len(texts) < quota:
        raise SystemExit(f"sampled only {len(texts)}/{quota} texts from {shards[0].parent}")
    return texts


def _decode_audio_16k_mono(raw_bytes: bytes) -> np.ndarray | None:
    """Decode WAV/FLAC/OGG bytes to 16 kHz mono float32 waveform (0.25s..30.0s)."""
    import scipy.signal
    import soundfile as sf

    try:
        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    except Exception:
        return None
    if data.shape[0] == 0:
        return None
    mono = data.mean(axis=1, dtype=np.float32) if data.shape[1] > 1 else data[:, 0].astype(np.float32, copy=False)
    if sr != 16000:
        g = math.gcd(int(sr), 16000)
        mono = scipy.signal.resample_poly(mono, 16000 // g, int(sr) // g).astype(np.float32, copy=False)
    if mono.shape[0] < 4000 or not np.isfinite(mono).all():
        return None
    if mono.shape[0] > 480_000:
        mono = mono[:480_000].copy()
    return np.ascontiguousarray(mono, dtype=np.float32)


def _sample_audios_from_parquet(
    shards: list[Path],
    quota: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Uniformly sample 16 kHz mono waveforms across local Parquet audio shards."""
    if quota <= 0:
        return []
    pfs = [pq.ParquetFile(p) for p in shards]
    rg_pairs = [(pf_i, rg_i) for pf_i, pf in enumerate(pfs) for rg_i in range(pf.num_row_groups)]
    rg_order = rng.permutation(len(rg_pairs))
    target_groups = min(len(rg_pairs), max(4, quota // 8))
    per_group_cap = max(4, math.ceil(quota / max(target_groups, 1)) + 2)

    audios: list[np.ndarray] = []
    for ord_idx in rg_order:
        pf_i, rg_i = rg_pairs[int(ord_idx)]
        tbl = pfs[pf_i].read_row_group(rg_i, columns=["audio"]).to_pydict()
        n_rows = len(tbl["audio"])
        row_order = rng.permutation(n_rows)
        taken_here = 0
        for r_idx in row_order:
            entry = tbl["audio"][int(r_idx)]
            raw_bytes = entry.get("bytes") if isinstance(entry, dict) else None
            if not isinstance(raw_bytes, (bytes, bytearray)):
                continue
            wav = _decode_audio_16k_mono(bytes(raw_bytes))
            if wav is None:
                continue
            audios.append(wav)
            taken_here += 1
            if len(audios) >= quota or taken_here >= per_group_cap:
                break
        if len(audios) >= quota:
            break
    if len(audios) < quota:
        raise SystemExit(f"sampled only {len(audios)}/{quota} valid audio clips from {shards[0].parent}")
    return audios


def load_audio_calibration_and_holdout_data(
    *,
    num_calib_audios: int = 96,
    num_val_audios: int = 32,
    seed: int = 42,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Sample disjoint multilingual speech (FLEURS EN/ZH/JA + LibriSpeech) and environmental audio (ESC-50)."""
    need = num_calib_audios + num_val_audios
    if need <= 0:
        return [], []
    rng = np.random.default_rng(seed + 101)
    fleurs_shards = _ensure_parquet_shards(FLEURS_REPO, FLEURS_REVISION, FLEURS_PATTERNS, expected_min=3)
    esc_shards = _ensure_parquet_shards(ESC50_REPO, ESC50_REVISION, ESC50_PATTERNS, expected_min=2)
    libri_shards = _ensure_parquet_shards(LIBRISPEECH_REPO, LIBRISPEECH_REVISION, LIBRISPEECH_PATTERNS, expected_min=1)

    q_fleurs = need // 2
    q_esc = (need - q_fleurs) // 2
    q_libri = need - q_fleurs - q_esc

    per_fleurs = math.ceil(q_fleurs / len(fleurs_shards))
    pool: list[np.ndarray] = []
    for sh in fleurs_shards:
        take = min(per_fleurs, q_fleurs - len(pool))
        if take > 0:
            pool.extend(_sample_audios_from_parquet([sh], take, rng))
    pool.extend(_sample_audios_from_parquet(esc_shards, q_esc, rng))
    pool.extend(_sample_audios_from_parquet(libri_shards, q_libri, rng))

    perm = rng.permutation(len(pool))
    shuffled = [pool[int(i)] for i in perm[:need]]
    return shuffled[:num_calib_audios], shuffled[num_calib_audios : num_calib_audios + num_val_audios]


def load_calibration_and_holdout_data(
    *,
    num_calib_images: int = 96,
    num_val_images: int = 32,
    num_calib_texts: int = 128,
    num_val_texts: int = 32,
    calib_image_dir: Path | None = None,
    seed: int = 42,
) -> tuple[list[PIL.Image.Image], list[PIL.Image.Image], list[str], list[str]]:
    """Load natural photographs and multilingual texts from local Parquet cache with disjoint calib/val splits."""
    rng = np.random.default_rng(seed)
    need_images = num_calib_images + num_val_images
    images: list[PIL.Image.Image] = []
    captions: list[str] = []

    if calib_image_dir is not None:
        paths = _sample_local_image_paths(calib_image_dir, need_images, rng)
        for p in paths:
            with PIL.Image.open(p) as im:
                images.append(im.convert("RGB"))
    else:
        half = need_images // 2
        flickr_shards = _ensure_parquet_shards(FLICKR30K_REPO, FLICKR30K_REVISION, FLICKR30K_PATTERNS, expected_min=9)
        coco_shards = _ensure_parquet_shards(COCO_REPO, COCO_REVISION, COCO_PATTERNS, expected_min=7)
        im_f, cap_f = _sample_images_from_parquet(flickr_shards, ["image", "caption"], half, rng)
        im_c, cap_c = _sample_images_from_parquet(coco_shards, ["image", "sentences"], need_images - half, rng)
        images.extend(im_f)
        images.extend(im_c)
        captions.extend(cap_f)
        captions.extend(cap_c)

    perm = rng.permutation(len(images))
    images = [images[int(i)] for i in perm]
    calib_images = images[:num_calib_images]
    val_images = images[num_calib_images : num_calib_images + num_val_images]

    need_texts = num_calib_texts + num_val_texts
    wiki_quota = max((need_texts - len(captions) // 2), need_texts // 2)
    per_lang = math.ceil(wiki_quota / len(WIKIPEDIA_LANGS))
    wiki_patterns = tuple(f"{lang}/*.parquet" for lang in WIKIPEDIA_LANGS)
    wiki_all_shards = _ensure_parquet_shards(WIKIPEDIA_REPO, WIKIPEDIA_REVISION, wiki_patterns, expected_min=62)
    wiki_texts: list[str] = []
    for lang_cfg in WIKIPEDIA_LANGS:
        lang_shards = [p for p in wiki_all_shards if p.parent.name == lang_cfg]
        wiki_texts.extend(_sample_wiki_from_parquet(lang_shards, per_lang, rng))

    pool = list(dict.fromkeys([c for c in captions if len(c) >= 12] + wiki_texts))
    if len(pool) < need_texts:
        raise SystemExit(f"collected {len(pool)} unique texts, need {need_texts}")
    t_perm = rng.permutation(len(pool))
    shuffled_texts = [pool[int(i)] for i in t_perm[:need_texts]]
    calib_texts = shuffled_texts[:num_calib_texts]
    val_texts = shuffled_texts[num_calib_texts : num_calib_texts + num_val_texts]
    return calib_images, val_images, calib_texts, val_texts


# ---------------------------------------------------------------------------
# Compiled GPU quantization solvers (SmoothQuant + Weight Clipping + GPTQ)
# ---------------------------------------------------------------------------


def _sample_local_image_paths(root: Path, need: int, rng: np.random.Generator) -> list[Path]:
    """Bounded, deterministic sampling from a local directory (flat or with subdirectories)."""
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    direct = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if len(direct) >= need:
        chosen = rng.choice(len(direct), size=need, replace=False)
        return [direct[int(i)] for i in chosen]

    subdirs = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    per_dir_cap = max(need * 4, 2000)
    pool: list[Path] = list(direct)
    for sub in subdirs:
        sub_count = 0
        stack = [sub]
        while stack and sub_count < per_dir_cap:
            cur = stack.pop()
            try:
                entries = sorted(cur.iterdir())
            except OSError:
                continue
            nested: list[Path] = []
            for p in entries:
                if p.name.startswith("."):
                    continue
                if p.is_dir():
                    nested.append(p)
                elif p.is_file() and p.suffix.lower() in exts:
                    pool.append(p)
                    sub_count += 1
                    if sub_count >= per_dir_cap:
                        break
            for n in reversed(nested):
                stack.append(n)
    if len(pool) < need:
        raise SystemExit(f"{root}: found {len(pool)} images, need at least {need}")
    chosen = rng.choice(len(pool), size=need, replace=False)
    return [pool[int(i)] for i in chosen]


def _load_tagger_images(
    *,
    num_calib_images: int,
    num_val_images: int,
    calib_image_dir: Path | None,
    seed: int = 42,
) -> tuple[list[PIL.Image.Image], list[PIL.Image.Image]]:
    rng = np.random.default_rng(seed)
    need = num_calib_images + num_val_images
    images: list[PIL.Image.Image] = []
    if calib_image_dir is not None:
        paths = _sample_local_image_paths(calib_image_dir, need, rng)
        for p in paths:
            try:
                with PIL.Image.open(p) as im:
                    images.append(im.copy())
            except Exception:
                continue
        if len(images) < need:
            raise SystemExit(f"{calib_image_dir}: decoded only {len(images)} valid images, need {need}")
    else:
        flickr_shards = _ensure_parquet_shards(FLICKR30K_REPO, FLICKR30K_REVISION, FLICKR30K_PATTERNS, expected_min=9)
        im_f, _ = _sample_images_from_parquet(flickr_shards, ["image", "caption"], need, rng)
        images.extend(im_f)
    perm = rng.permutation(len(images))
    images = [images[int(i)] for i in perm]
    return images[:num_calib_images], images[num_calib_images : num_calib_images + num_val_images]


def _build_tagger_groups(tagger_model: nn.Module) -> list[ProjectionGroup]:
    mods = dict(tagger_model.named_modules())
    grouped: dict[str, list[LinearMember]] = {}
    in_dims: dict[str, int] = {}
    fold_info: dict[str, tuple[nn.Module | None, str | None, str | None]] = {}

    for module_name, module in tagger_model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        m = _TAGGER_BLOCK_RE.match(module_name)
        if m is None:
            continue
        idx, block, proj = m.groups()
        prefix = f"blocks.{idx}"
        if block == "attn" and proj == "qkv":
            gkey = f"{prefix}.attn.qkv"
            tensors = [f"{prefix}.attn.{p}_proj.weight" for p in ("q", "k", "v")]
            ln = mods.get(f"{prefix}.norm1")
            fold = (ln, f"{prefix}.norm1.weight", f"{prefix}.norm1.bias")
        elif block == "mlp" and proj == "fc1":
            gkey = f"{prefix}.mlp.fc1"
            tensors = [f"{prefix}.mlp.fc1.weight"]
            ln = mods.get(f"{prefix}.norm2")
            fold = (ln, f"{prefix}.norm2.weight", f"{prefix}.norm2.bias")
        elif block == "attn" and proj == "proj":
            gkey = f"{prefix}.attn.proj"
            tensors = [f"{prefix}.attn.proj.weight"]
            fold = (None, None, None)
        elif block == "mlp" and proj == "fc2":
            gkey = f"{prefix}.mlp.fc2"
            tensors = [f"{prefix}.mlp.fc2.weight"]
            fold = (None, None, None)
        else:
            continue
        grouped.setdefault(gkey, []).append(LinearMember(module=module, tensor_names=tensors))
        in_dims[gkey] = module.in_features
        fold_info.setdefault(gkey, fold)

    out: list[ProjectionGroup] = []
    for key in sorted(grouped):
        nm, wk, bk = fold_info[key]
        out.append(
            ProjectionGroup(
                name=key,
                members=grouped[key],
                in_dim=in_dims[key],
                fold_norm_module=nm,
                fold_weight_key=wk,
                fold_bias_key=bk,
            )
        )
    return out


def _tagger_holdout_metrics(ref_logits: np.ndarray, cand_logits: np.ndarray, raw_cfg: dict[str, Any]) -> dict[str, Any]:
    ref_p = 1.0 / (1.0 + np.exp(-np.clip(ref_logits, -40.0, 40.0)))
    cand_p = 1.0 / (1.0 + np.exp(-np.clip(cand_logits, -40.0, 40.0)))
    cat_thresh = raw_cfg.get("category_best_threshold") or {}
    thresholds = np.full(ref_logits.shape[1], 0.25, dtype=np.float32)
    offset = 0
    for cat, count in raw_cfg.get("tags_split", []):
        thresholds[offset : offset + int(count)] = float(cat_thresh.get(cat, 0.25))
        offset += int(count)
    ref_pos = ref_p >= thresholds[None, :]
    cand_pos = cand_p >= thresholds[None, :]
    tp = int(np.logical_and(ref_pos, cand_pos).sum())
    fp = int(np.logical_and(~ref_pos, cand_pos).sum())
    fn = int(np.logical_and(ref_pos, ~cand_pos).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
    return {
        "prob_mean_abs_diff": float(np.abs(ref_p - cand_p).mean()),
        "prob_max_abs_diff": float(np.abs(ref_p - cand_p).max()),
        "logit_mean_abs_diff": float(np.abs(ref_logits - cand_logits).mean()),
        "tag_precision": float(prec),
        "tag_recall": float(rec),
        "tag_f1": float(f1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _eval_alpha_cols_eager(
    x_sub: torch.Tensor,
    w_cat: torch.Tensor,
    si_grid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate per-output-column W8A8 squared error across candidate alphas using contiguous N-reduction."""
    x_t = x_sub.t().contiguous()
    y_ref_t = w_cat @ x_t  # [M, N], contiguous along N!
    col_ref_sq = y_ref_t.square().sum(dim=-1)
    x_s = x_sub[None, :, :] * si_grid[:, None, :]
    sa = (x_s.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-12)
    x_hat = torch.clamp(torch.round(x_s / sa), -127.0, 127.0) * sa  # [A, N, K]
    w_s = w_cat[None, :, :] / si_grid[:, None, :]
    sw = (w_s.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
    w_hat = torch.clamp(torch.round(w_s / sw), -127.0, 127.0) * sw  # [A, M, K]
    y_hat_t = torch.bmm(w_hat, x_hat.transpose(1, 2))  # [A, M, N]
    col_err_sq = (y_hat_t - y_ref_t[None, :, :]).square().sum(dim=-1)  # [A, M]
    return col_err_sq, col_ref_sq


def _search_row_clip_scales_eager(
    x_hat_t: torch.Tensor,
    y_ref_t: torch.Tensor,
    w_s: torch.Tensor,
    ratios: torch.Tensor,
) -> torch.Tensor:
    """Find per-output-channel weight clipping factor in [0.85, 1.00] using a contiguous inner-dim reduction."""
    base_sw = (w_s.abs().amax(dim=1) / 127.0).clamp_min(1e-8)
    cand_sw = (ratios[:, None] * base_sw[None, :]).clamp_min(1e-8)
    w_q = torch.clamp(torch.round(w_s[None, :, :] / cand_sw[:, :, None]), -127.0, 127.0) * cand_sw[:, :, None]
    r, m, k = w_q.shape
    y_all_t = (w_q.reshape(r * m, k) @ x_hat_t).reshape(r, m, -1)  # [R, M, N]
    errs = (y_all_t - y_ref_t[None, :, :]).square().sum(dim=-1)  # [R, M], coalesced reduction over N!
    best_idx = errs.argmin(dim=0)
    return cand_sw.gather(0, best_idx[None, :]).squeeze(0)


def _search_clip_scales_tiled(
    clip_tile_fn: Callable,
    x_hat: torch.Tensor,
    y_ref: torch.Tensor,
    w_s: torch.Tensor,
    ratios: torch.Tensor,
) -> torch.Tensor:
    x_hat_t = x_hat.t().contiguous()
    y_ref_t = y_ref.t().contiguous()
    m = w_s.shape[0]
    if m <= CLIP_ROW_TILE:
        return clip_tile_fn(x_hat_t, y_ref_t, w_s, ratios)
    parts = [
        clip_tile_fn(x_hat_t, y_ref_t[s : s + CLIP_ROW_TILE], w_s[s : s + CLIP_ROW_TILE], ratios)
        for s in range(0, m, CLIP_ROW_TILE)
    ]
    return torch.cat(parts, dim=0)


def _eval_alpha_cols_tiled(
    alpha_tile_fn: Callable,
    x_sub: torch.Tensor,
    w_cat: torch.Tensor,
    si_grid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m = w_cat.shape[0]
    if m <= ALPHA_ROW_TILE:
        return alpha_tile_fn(x_sub, w_cat, si_grid)
    errs: list[torch.Tensor] = []
    refs: list[torch.Tensor] = []
    for s in range(0, m, ALPHA_ROW_TILE):
        e_part, r_part = alpha_tile_fn(x_sub, w_cat[s : s + ALPHA_ROW_TILE], si_grid)
        errs.append(e_part)
        refs.append(r_part)
    return torch.cat(errs, dim=1), torch.cat(refs, dim=0)


def _gptq_block_32_eager(
    w_blk: torch.Tensor,
    sw_col: torch.Tensor,
    inv_diag_blk: torch.Tensor,
    u_strict: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a static 32-column block with Cholesky inverse-Hessian error feedback (compiles into one fused kernel)."""
    w_work = w_blk
    q_cols: list[torch.Tensor] = []
    e_cols: list[torch.Tensor] = []
    for j in range(GPTQ_BLOCK_SIZE):
        wj = w_work[:, j : j + 1]
        qj = torch.clamp(torch.round(wj / sw_col), -127.0, 127.0)
        ej = (wj - qj * sw_col) * inv_diag_blk[j]
        q_cols.append(qj)
        e_cols.append(ej)
        if j + 1 < GPTQ_BLOCK_SIZE:
            w_work = w_work - ej * u_strict[j : j + 1, :]
    return torch.cat(q_cols, dim=1), torch.cat(e_cols, dim=1)


def _make_compiled_kernels(use_compile: bool) -> tuple[Callable, Callable, Callable]:
    if not use_compile:
        return _eval_alpha_cols_eager, _search_row_clip_scales_eager, _gptq_block_32_eager
    return (
        torch.compile(_eval_alpha_cols_eager, dynamic=True),
        torch.compile(_search_row_clip_scales_eager, dynamic=True),
        torch.compile(_gptq_block_32_eager, dynamic=True),
    )


def _quantize_group_gptq_or_rtn(
    w_s: torch.Tensor,
    sw: torch.Tensor,
    h_inv_chol: torch.Tensor | None,
    x_hat: torch.Tensor,
    y_ref: torch.Tensor,
    gptq_block_fn: Callable,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Run clipped-RTN and Block-Cholesky GPTQ across concatenated group rows, choosing lower W8A8 MSE per row."""
    sw_col = sw[:, None]
    q_rtn = torch.clamp(torch.round(w_s / sw_col), -127.0, 127.0)
    if h_inv_chol is None:
        return q_rtn.to(torch.int8), torch.zeros((), dtype=torch.int64, device=w_s.device), int(w_s.shape[0])

    out_dim, in_dim = w_s.shape
    inv_diag = 1.0 / torch.diagonal(h_inv_chol)
    w_work = w_s.clone()
    q_gptq = torch.empty_like(w_s)
    for c0 in range(0, in_dim, GPTQ_BLOCK_SIZE):
        c1 = min(c0 + GPTQ_BLOCK_SIZE, in_dim)
        cols = c1 - c0
        u_strict = torch.triu(h_inv_chol[c0:c1, c0:c1], diagonal=1)
        if cols == GPTQ_BLOCK_SIZE:
            q_blk, err_blk = gptq_block_fn(w_work[:, c0:c1], sw_col, inv_diag[c0:c1], u_strict)
        else:
            w_pad = torch.zeros((out_dim, GPTQ_BLOCK_SIZE), dtype=w_s.dtype, device=w_s.device)
            w_pad[:, :cols] = w_work[:, c0:c1]
            inv_pad = torch.ones(GPTQ_BLOCK_SIZE, dtype=w_s.dtype, device=w_s.device)
            inv_pad[:cols] = inv_diag[c0:c1]
            u_pad = torch.zeros((GPTQ_BLOCK_SIZE, GPTQ_BLOCK_SIZE), dtype=w_s.dtype, device=w_s.device)
            u_pad[:cols, :cols] = u_strict
            q_pad, err_pad = gptq_block_fn(w_pad, sw_col, inv_pad, u_pad)
            q_blk = q_pad[:, :cols]
            err_blk = err_pad[:, :cols]
        q_gptq[:, c0:c1] = q_blk
        if c1 < in_dim:
            w_work[:, c1:] -= err_blk @ h_inv_chol[c0:c1, c1:]

    # Per-output-row monotonic W8A8 MSE gate against clipped-RTN.
    err_rtn = ((x_hat @ (q_rtn * sw_col).t()) - y_ref).square().sum(dim=0)
    err_gptq = ((x_hat @ (q_gptq * sw_col).t()) - y_ref).square().sum(dim=0)
    use_gptq = err_gptq < err_rtn
    q_best = torch.where(use_gptq[:, None], q_gptq, q_rtn).to(torch.int8)
    return q_best, use_gptq.sum(), int(out_dim)


def _compute_cholesky_hinv(hessian: torch.Tensor, si: torch.Tensor) -> torch.Tensor | None:
    """Compute upper-triangular Cholesky factor U of (diag(si) * H * diag(si) + damp * I)^-1 in normalized FP32."""
    # Since X' = X * si, w' = w / si, the quadratic form for weight perturbation dw' is:
    # E[ ((X * si) @ dw'^T)^2 ] = dw' @ (diag(si) * H * diag(si)) @ dw'^T.
    # Normalizing H by its mean diagonal avoids FP32 exponent underflow/overflow (and avoiding FP64 prevents
    # 1:64 FP64 throttling on consumer Ada/Ampere GPUs); scalar factors cancel in U[j, k] / U[j, j].
    h = hessian.to(torch.float32) * (si[:, None] * si[None, :])
    n = h.shape[0]
    diag = torch.diagonal(h)
    pos_mask = diag > 0.0
    pos_sum = torch.where(pos_mask, diag, torch.zeros_like(diag)).sum()
    pos_cnt = pos_mask.sum().clamp_min(1)
    mean_diag = (pos_sum / pos_cnt).clamp_min(1e-8)
    h_norm = h / mean_diag
    dead_idx = ~pos_mask
    h_norm.diagonal().masked_fill_(dead_idx, 1.0)
    for damp_mul in (1.0, 5.0, 25.0):
        h_damped = h_norm.clone()
        h_damped.diagonal().add_(GPTQ_PERCDAMP * damp_mul)
        chol, info1 = torch.linalg.cholesky_ex(h_damped)
        h_inv = torch.cholesky_inverse(chol)
        u, info2 = torch.linalg.cholesky_ex(h_inv, upper=True)
        ok = (info1 == 0) & (info2 == 0) & (pos_mask.any()) & torch.isfinite(u).all()
        if bool(ok.item()):
            return u
    _ = n
    return None


# ---------------------------------------------------------------------------
# Model group discovery + Pre-Norm folding targets
# ---------------------------------------------------------------------------


def _build_eg2_groups(eg2_module: nn.Module) -> list[ProjectionGroup]:
    modules_by_name = dict(eg2_module.named_modules())
    grouped: dict[str, list[LinearMember]] = {}
    in_dims: dict[str, int] = {}
    fold_info: dict[str, tuple[nn.Module | None, str | None, str | None]] = {}

    for module_name, module in eg2_module.named_modules():
        if not isinstance(module, nn.Linear) or not module_name.startswith("0.model."):
            continue
        name = module_name[len("0.model.") :]
        qkv = _QKV_RE.match(name)
        gate_up = _GATE_UP_RE.match(name)
        group_key: str | None = None
        fold: tuple[nn.Module | None, str | None, str | None] = (None, None, None)

        if qkv is not None and (name.startswith("language_model.layers.") or name.startswith("vision_tower.encoder.layers.")):
            prefix = qkv.group("prefix")
            group_key = f"{prefix}.self_attn.qkv"
            norm_mod = modules_by_name.get(f"0.model.{prefix}.input_layernorm")
            fold = (norm_mod, f"{prefix}.input_layernorm.weight", None)
        elif gate_up is not None and (name.startswith("language_model.layers.") or name.startswith("vision_tower.encoder.layers.")):
            prefix = gate_up.group("prefix")
            group_key = f"{prefix}.mlp.gate_up"
            norm_mod = modules_by_name.get(f"0.model.{prefix}.pre_feedforward_layernorm")
            fold = (norm_mod, f"{prefix}.pre_feedforward_layernorm.weight", None)
        elif _EG2_OTHER_RE.match(name):
            group_key = name

        if group_key is None:
            continue
        grouped.setdefault(group_key, []).append(LinearMember(module=module, tensor_names=[f"{name}.weight"]))
        in_dims[group_key] = module.in_features
        if group_key not in fold_info:
            fold_info[group_key] = fold

    out: list[ProjectionGroup] = []
    for key in sorted(grouped):
        nm, wk, bk = fold_info[key]
        out.append(
            ProjectionGroup(
                name=key,
                members=grouped[key],
                in_dim=in_dims[key],
                fold_norm_module=nm,
                fold_weight_key=wk,
                fold_bias_key=bk,
            )
        )
    return out


def _build_siglip2_groups(text_tower: nn.Module, image_tower: nn.Module) -> list[ProjectionGroup]:
    text_mods = dict(text_tower.named_modules())
    img_mods = dict(image_tower.named_modules())
    grouped: dict[str, list[LinearMember]] = {}
    in_dims: dict[str, int] = {}
    fold_info: dict[str, tuple[nn.Module | None, str | None, str | None]] = {}

    for module_name, module in text_tower.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        m = _SIGLIP_TEXT_LAYER_RE.match(module_name)
        if m is None:
            continue
        idx, block, proj = m.groups()
        prefix = f"text_model.encoder.layers.{idx}"
        tensor = f"{prefix}.{block}.{proj}.weight"
        if proj in ("q_proj", "k_proj", "v_proj"):
            gkey = f"{prefix}.self_attn.qkv"
            ln = text_mods.get(f"layers.{idx}.layer_norm1")
            fold = (ln, f"{prefix}.layer_norm1.weight", f"{prefix}.layer_norm1.bias")
        elif proj == "fc1":
            gkey = f"{prefix}.mlp.fc1"
            ln = text_mods.get(f"layers.{idx}.layer_norm2")
            fold = (ln, f"{prefix}.layer_norm2.weight", f"{prefix}.layer_norm2.bias")
        else:
            gkey = tensor.removesuffix(".weight")
            fold = (None, None, None)
        grouped.setdefault(gkey, []).append(LinearMember(module=module, tensor_names=[tensor]))
        in_dims[gkey] = module.in_features
        fold_info.setdefault(gkey, fold)

    for module_name, module in image_tower.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        m = _SIGLIP_IMAGE_LAYER_RE.match(module_name)
        if m is None:
            continue
        idx, block, proj = m.groups()
        prefix = f"vision_model.encoder.layers.{idx}"
        if block == "attn" and proj == "qkv":
            gkey = f"{prefix}.self_attn.qkv"
            tensors = [f"{prefix}.self_attn.{p}_proj.weight" for p in ("q", "k", "v")]
            ln = img_mods.get(f"blocks.{idx}.norm1")
            fold = (ln, f"{prefix}.layer_norm1.weight", f"{prefix}.layer_norm1.bias")
        elif block == "mlp" and proj == "fc1":
            gkey = f"{prefix}.mlp.fc1"
            tensors = [f"{prefix}.mlp.fc1.weight"]
            ln = img_mods.get(f"blocks.{idx}.norm2")
            fold = (ln, f"{prefix}.layer_norm2.weight", f"{prefix}.layer_norm2.bias")
        elif block == "attn" and proj == "proj":
            gkey = f"{prefix}.self_attn.out_proj"
            tensors = [f"{gkey}.weight"]
            fold = (None, None, None)
        elif block == "mlp" and proj == "fc2":
            gkey = f"{prefix}.mlp.fc2"
            tensors = [f"{gkey}.weight"]
            fold = (None, None, None)
        else:
            continue
        grouped.setdefault(gkey, []).append(LinearMember(module=module, tensor_names=tensors))
        in_dims[gkey] = module.in_features
        fold_info.setdefault(gkey, fold)

    out: list[ProjectionGroup] = []
    for key in sorted(grouped):
        nm, wk, bk = fold_info[key]
        out.append(
            ProjectionGroup(
                name=key,
                members=grouped[key],
                in_dim=in_dims[key],
                fold_norm_module=nm,
                fold_weight_key=wk,
                fold_bias_key=bk,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Streaming Gram/Hessian + valid-token subsample collector
# ---------------------------------------------------------------------------


def _attach_collectors(
    groups: list[ProjectionGroup],
    device: torch.device,
    mask_getter: Callable[[str, torch.Tensor], torch.Tensor | None],
    seed: int = 42,
) -> list[Any]:
    gpu_rng = torch.Generator(device=device)
    gpu_rng.manual_seed(seed)
    py_rng = random.Random(seed)
    sample_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    handles: list[Any] = []
    for g in groups:
        g.act_max = torch.zeros(g.in_dim, dtype=torch.float32, device=device)
        g.hessian = torch.zeros((g.in_dim, g.in_dim), dtype=torch.float32, device=device)
        # Hook ONLY the first member of each fused group (q_proj / gate_proj share identical input x!).
        lead_mod = g.members[0].module

        def pre_hook(_mod: nn.Module, args: tuple[Any, ...], grp: ProjectionGroup = g) -> None:
            if not args or not isinstance(args[0], torch.Tensor):
                return
            x = args[0].detach()
            flat = x.reshape(-1, grp.in_dim)
            valid_mask = mask_getter(grp.name, x)
            if valid_mask is not None and valid_mask.numel() == flat.shape[0]:
                flat = flat[valid_mask]
            if flat.shape[0] == 0:
                return
            xf = flat.float()
            assert grp.hessian is not None and grp.act_max is not None
            torch.maximum(grp.act_max, xf.abs().amax(dim=0), out=grp.act_max)
            grp.hessian.addmm_(xf.t(), xf)
            grp.token_count += int(xf.shape[0])

            # Uniform random subsample kept directly on device in BF16 (zero per-layer DtoH stalls!).
            take = min(int(xf.shape[0]), 128)
            if take > 0:
                if xf.shape[0] > take:
                    perm_idx = torch.randperm(xf.shape[0], generator=gpu_rng, device=xf.device)[:take]
                    sub = xf.index_select(0, perm_idx).to(dtype=sample_dtype)
                else:
                    sub = xf.to(dtype=sample_dtype)
                if grp.sample_rows < SUBSAMPLE_TOKENS:
                    keep = min(take, SUBSAMPLE_TOKENS - grp.sample_rows)
                    grp.samples.append(sub[:keep])
                    grp.sample_rows += keep
                else:
                    # Reservoir-style replacement of an existing chunk so late batches (images after text) are represented!
                    slot = py_rng.randint(0, len(grp.samples))
                    if slot < len(grp.samples):
                        k = grp.samples[slot].shape[0]
                        grp.samples[slot] = sub[:k] if sub.shape[0] >= k else torch.cat([sub, grp.samples[slot][sub.shape[0] :]])

        handles.append(lead_mod.register_forward_pre_hook(pre_hook))
    return handles


def _build_siglip_cpu_batches(
    images: list[PIL.Image.Image],
    seq_len: int,
    batch_size: int,
) -> list[dict[str, torch.Tensor]]:
    """Pre-patchify SigLIP2 image batches in parallel across CPU workers so GPU passes never stall on PIL."""
    if not images:
        return []
    workers = min(8, os.cpu_count() or 1, len(images))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        converted = list(pool.map(lambda im: to_patches(im, seq_len), images))
    batches: list[dict[str, torch.Tensor]] = []
    for start in range(0, len(converted), batch_size):
        chunk = converted[start : start + batch_size]
        b = len(chunk)
        patches = torch.zeros((b, seq_len, PATCH * PATCH * 3), dtype=torch.float32)
        coords = torch.zeros((b, seq_len, 2), dtype=torch.int64)
        valid = torch.zeros((b, seq_len), dtype=torch.bool)
        for i, (raw, coord) in enumerate(chunk):
            n = raw.shape[0]
            patches[i, :n].copy_(torch.from_numpy((raw.astype(np.float32) / 127.5) - 1.0))
            coords[i, :n].copy_(torch.from_numpy(coord.astype(np.int64)))
            valid[i, :n] = True
        batches.append({"patches": patches, "patch_coord": coords, "patch_valid": valid})
    return batches


def _cosine_summary(reference: dict[str, np.ndarray], candidate: dict[str, np.ndarray]) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    all_cos: list[float] = []
    for key, ref_val in reference.items():
        if key not in candidate:
            continue
        a = np.asarray(ref_val, dtype=np.float64).reshape(ref_val.shape[0], -1)
        b = np.asarray(candidate[key], dtype=np.float64).reshape(candidate[key].shape[0], -1)
        denom = np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-30)
        cos = ((a * b).sum(axis=1) / denom).tolist()
        rows[key] = {
            "count": len(cos),
            "min_cosine": float(min(cos)),
            "mean_cosine": float(sum(cos) / len(cos)),
        }
        all_cos.extend(cos)
    return {
        "cases": rows,
        "min_cosine": float(min(all_cos)) if all_cos else None,
        "mean_cosine": float(sum(all_cos) / len(all_cos)) if all_cos else None,
    }


# ---------------------------------------------------------------------------
# End-to-end GPU calibration entry point
# ---------------------------------------------------------------------------


def calibrate_w8a8(
    model_name: str,
    *,
    repo: str | None = None,
    revision: str | None = None,
    device_str: str = "cuda",
    num_calib_images: int = 96,
    num_val_images: int = 32,
    num_calib_texts: int = 128,
    num_val_texts: int = 32,
    num_calib_audios: int = 96,
    num_val_audios: int = 32,
    calib_image_dir: Path | None = None,
    use_gptq: bool = True,
    use_compile: bool = True,
    fold_prenorm: bool = True,
    seed: int = 42,
) -> CalibrationResult:
    """Calibrate SmoothQuant + Weight Clipping + GPTQ + Pre-Norm folding on GPU and verify on disjoint holdout."""
    is_text_only = model_name in ("embeddinggemma2-text", "embeddinggemma2_text", "siglip2-text", "siglip2_text")
    base_model = model_name.removesuffix("-text").removesuffix("_text")
    if base_model not in ("embeddinggemma2", "siglip2", "pixai-tagger"):
        raise ValueError(f"unsupported model {model_name!r}")
    is_tagger = base_model == "pixai-tagger"
    want_audio = base_model == "embeddinggemma2" and not is_text_only

    torch.set_grad_enabled(False)
    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    can_compile = bool(use_compile and device.type == "cuda")
    alpha_cols_fn, clip_fn, gptq_blk_fn = _make_compiled_kernels(can_compile)

    t_start = time.perf_counter()
    if is_tagger:
        print(
            f"[calibrate] loading disjoint tagger calibration ({num_calib_images} img) & holdout ({num_val_images} img)...",
            flush=True,
        )
        calib_imgs, val_imgs = _load_tagger_images(
            num_calib_images=num_calib_images,
            num_val_images=num_val_images,
            calib_image_dir=calib_image_dir,
            seed=seed,
        )
        calib_txts, val_txts, calib_audios, val_audios = [], [], [], []
    else:
        print(
            f"[calibrate] loading disjoint calibration ({num_calib_images} img, {num_calib_texts} txt"
            + (f", {num_calib_audios} aud" if want_audio else "")
            + f") & holdout ({num_val_images} img, {num_val_texts} txt"
            + (f", {num_val_audios} aud" if want_audio else "")
            + ") datasets...",
            flush=True,
        )
        calib_imgs, val_imgs, calib_txts, val_txts = load_calibration_and_holdout_data(
            num_calib_images=num_calib_images,
            num_val_images=num_val_images,
            num_calib_texts=num_calib_texts,
            num_val_texts=num_val_texts,
            calib_image_dir=calib_image_dir,
            seed=seed,
        )
        calib_audios, val_audios = (
            load_audio_calibration_and_holdout_data(
                num_calib_audios=num_calib_audios,
                num_val_audios=num_val_audios,
                seed=seed,
            )
            if want_audio
            else ([], [])
        )

    active_masks: dict[str, torch.Tensor | None] = {"text": None, "vision": None, "audio": None}
    tagger_raw_cfg: dict[str, Any] | None = None

    if is_tagger:
        from picurate.tagger.model import TaggerPreprocess
        from picurate.tagger.model import load_model as load_tagger_model

        repo = repo or PIXAI_TAGGER_REPO
        revision = revision or PIXAI_TAGGER_REVISION
        loaded_tagger = load_tagger_model(repo, revision=revision, device=str(device), dtype=torch.float32)
        tagger_net = loaded_tagger.model
        tagger_raw_cfg = loaded_tagger.config
        groups = _build_tagger_groups(tagger_net)
        prep = TaggerPreprocess(tagger_net.cfg.img_size, np.dtype(np.float32))
        calib_arrs = [prep(im) for im in calib_imgs]
        val_arrs = [prep(im) for im in val_imgs]
        tagger_bs = 2

        def run_calib() -> None:
            for s in range(0, len(calib_arrs), tagger_bs):
                x = torch.from_numpy(np.stack(calib_arrs[s : s + tagger_bs], axis=0)).to(device)
                _ = tagger_net(x)

        def run_holdout() -> dict[str, np.ndarray]:
            outs = []
            for s in range(0, len(val_arrs), tagger_bs):
                x = torch.from_numpy(np.stack(val_arrs[s : s + tagger_bs], axis=0)).to(device)
                outs.append(tagger_net(x).detach().cpu().numpy())
            return {"holdout_logits": np.vstack(outs)}

        mask_getter = lambda _gname, _x: None
        cleanup_hooks = []

    elif base_model == "embeddinggemma2":
        repo = repo or EMBEDDINGGEMMA2_REPO
        revision = revision or EMBEDDINGGEMMA2_REVISION
        cfg_kwargs = {"vision_config": None, "audio_config": None} if is_text_only else {}
        eg2 = SentenceTransformer(
            repo,
            revision=revision,
            device=str(device),
            model_kwargs={"dtype": torch.float32},
            config_kwargs=cfg_kwargs,
            processor_kwargs={"revision": revision},
        )
        eg2_mod = eg2[0].model
        groups = _build_eg2_groups(eg2)

        # Capture token validity masks from language_model, vision_tower, and audio_tower inputs.
        mask_hooks: list[Any] = []

        def lm_pre(_m: nn.Module, _args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            am = kwargs.get("attention_mask")
            if isinstance(am, torch.Tensor) and am.ndim == 2:
                active_masks["text"] = am.detach().bool().reshape(-1)
            else:
                active_masks["text"] = None

        def vt_pre(_m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            pos = kwargs.get("position_ids") or kwargs.get("pixel_position_ids")
            if pos is None and len(args) >= 2 and isinstance(args[1], torch.Tensor):
                pos = args[1]
            if isinstance(pos, torch.Tensor) and pos.ndim == 3:
                active_masks["vision"] = (pos.detach()[..., 0] >= 0).reshape(-1)
            else:
                active_masks["vision"] = None

        def at_sscp_post(_m: nn.Module, _args: tuple[Any, ...], output: Any) -> None:
            if isinstance(output, tuple) and len(output) >= 2 and isinstance(output[1], torch.Tensor):
                active_masks["audio"] = output[1].detach().bool().reshape(-1)
            else:
                active_masks["audio"] = None

        mask_hooks.append(eg2_mod.language_model.register_forward_pre_hook(lm_pre, with_kwargs=True))
        if getattr(eg2_mod, "vision_tower", None) is not None:
            mask_hooks.append(eg2_mod.vision_tower.register_forward_pre_hook(vt_pre, with_kwargs=True))
        if getattr(eg2_mod, "audio_tower", None) is not None:
            mask_hooks.append(eg2_mod.audio_tower.subsample_conv_projection.register_forward_hook(at_sscp_post))

        def eg2_mask_getter(gname: str, _x: torch.Tensor) -> torch.Tensor | None:
            if gname.startswith("vision_tower."):
                return active_masks["vision"]
            if gname.startswith("audio_tower."):
                return active_masks["audio"]
            return active_masks["text"]

        def run_calib() -> None:
            formatted: list[str] = []
            for idx, txt in enumerate(calib_txts):
                if idx % 3 == 0 and not txt.startswith("title:"):
                    formatted.append(f"task: search result | query: {txt}")
                else:
                    formatted.append(txt)
            eg2.encode(formatted, normalize_embeddings=True, convert_to_numpy=True, batch_size=16)
            if not is_text_only:
                half_im = len(calib_imgs) // 2
                if half_im > 0:
                    eg2.encode(
                        [{"image": im} for im in calib_imgs[:half_im]],
                        processing_kwargs={"image": {"max_soft_tokens": 70}},
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        batch_size=8,
                    )
                if len(calib_imgs) > half_im:
                    eg2.encode(
                        [{"image": im} for im in calib_imgs[half_im:]],
                        processing_kwargs={"image": {"max_soft_tokens": 280}},
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        batch_size=4,
                    )
            if calib_audios:
                eg2.encode(
                    [{"audio": wav} for wav in calib_audios],
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    batch_size=8,
                )

        def run_holdout() -> dict[str, np.ndarray]:
            out: dict[str, np.ndarray] = {
                "holdout_text": np.asarray(eg2.encode(val_txts, normalize_embeddings=True, convert_to_numpy=True, batch_size=16)),
            }
            smoke_parts = [
                eg2.encode([EG2_QUERY_TEXT, EG2_LONG_TEXT, EG2_ZH_TEXT], normalize_embeddings=True, convert_to_numpy=True),
            ]
            if not is_text_only:
                half_v = len(val_imgs) // 2
                out["holdout_img_b70"] = np.asarray(
                    eg2.encode(
                        [{"image": im} for im in val_imgs[:half_v]],
                        processing_kwargs={"image": {"max_soft_tokens": 70}},
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        batch_size=8,
                    )
                )
                out["holdout_img_b280"] = np.asarray(
                    eg2.encode(
                        [{"image": im} for im in val_imgs[half_v:]],
                        processing_kwargs={"image": {"max_soft_tokens": 280}},
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        batch_size=4,
                    )
                )
                smoke_parts.append(
                    eg2.encode(
                        [{"image": make_image("landscape_320x240")}],
                        processing_kwargs={"image": {"max_soft_tokens": 280}},
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                    )
                )
            if val_audios:
                out["holdout_audio"] = np.asarray(
                    eg2.encode(
                        [{"audio": wav} for wav in val_audios],
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        batch_size=8,
                    )
                )
                smoke_parts.append(
                    eg2.encode(
                        [{"audio": make_audio("chirp_2s")}],
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                    )
                )
            out["smoke_fixed"] = np.vstack(smoke_parts)
            return out

        mask_getter = eg2_mask_getter
        cleanup_hooks = mask_hooks

    else:
        repo = repo or SIGLIP2_REPO
        revision = revision or SIGLIP2_REVISION
        text_enc = load_text_encoder(repo=repo, revision=revision, device=str(device), dtype=torch.float32)
        img_tower = load_image_tower(repo=repo, revision=revision, device=str(device), dtype=torch.float32, attention="sdpa")
        groups = _build_siglip2_groups(text_enc.tower, img_tower)

        half_im = len(calib_imgs) // 2
        half_v = len(val_imgs) // 2
        calib_text_batches = [text_enc.tokenizer(calib_txts[s : s + 32]) for s in range(0, len(calib_txts), 32)]
        val_text_batches = [text_enc.tokenizer(val_txts[s : s + 32]) for s in range(0, len(val_txts), 32)]
        calib_im256_batches = _build_siglip_cpu_batches(calib_imgs[:half_im], 256, 16)
        calib_im1024_batches = _build_siglip_cpu_batches(calib_imgs[half_im:], 1024, 8)
        val_im256_batches = _build_siglip_cpu_batches(val_imgs[:half_v], 256, 16)
        val_im1024_batches = _build_siglip_cpu_batches(val_imgs[half_v:], 1024, 8)
        smoke_ids_cpu = text_enc.tokenizer(list(SIGLIP2_TEXTS))
        smoke_im_cpu = _build_siglip_cpu_batches([make_image("landscape_320x240")], 1024, 1)[0]

        def sig_mask_getter(gname: str, _x: torch.Tensor) -> torch.Tensor | None:
            return active_masks["vision"] if gname.startswith("vision_model.") else None

        def run_calib() -> None:
            for ids_cpu in calib_text_batches:
                _ = F.normalize(text_enc.tower(ids_cpu.to(device)), dim=-1)
            for b_cpu in calib_im256_batches:
                batch = {k: v.to(device) for k, v in b_cpu.items()}
                active_masks["vision"] = batch["patch_valid"].reshape(-1)
                _ = img_tower(batch)
            for b_cpu in calib_im1024_batches:
                batch = {k: v.to(device) for k, v in b_cpu.items()}
                active_masks["vision"] = batch["patch_valid"].reshape(-1)
                _ = img_tower(batch)
            active_masks["vision"] = None

        def run_holdout() -> dict[str, np.ndarray]:
            t_vecs = [F.normalize(text_enc.tower(ids_cpu.to(device)), dim=-1).cpu().numpy() for ids_cpu in val_text_batches]
            im256 = [
                F.normalize(img_tower({k: v.to(device) for k, v in b_cpu.items()}), dim=-1).cpu().numpy()
                for b_cpu in val_im256_batches
            ]
            im1024 = [
                F.normalize(img_tower({k: v.to(device) for k, v in b_cpu.items()}), dim=-1).cpu().numpy()
                for b_cpu in val_im1024_batches
            ]
            smoke_ids = smoke_ids_cpu.to(device)
            smoke_im = {k: v.to(device) for k, v in smoke_im_cpu.items()}
            return {
                "holdout_text": np.vstack(t_vecs),
                "holdout_img_s256": np.vstack(im256),
                "holdout_img_s1024": np.vstack(im1024),
                "smoke_fixed": np.vstack(
                    [
                        F.normalize(text_enc.tower(smoke_ids), dim=-1).cpu().numpy(),
                        F.normalize(img_tower(smoke_im), dim=-1).cpu().numpy(),
                    ]
                ),
            }

        mask_getter = sig_mask_getter
        cleanup_hooks = []

    # 1. Clean FP32 reference embeddings on disjoint holdout set.
    print(f"[calibrate] computing FP32 holdout reference on {device}...", flush=True)
    ref_holdout = run_holdout()

    # 2. Single streaming pass collecting exact Gram/Hessians + diverse token subsamples.
    print(f"[calibrate] collecting streaming Hessians & quantiles across {len(groups)} groups...", flush=True)
    t_collect = time.perf_counter()
    collector_hooks = _attach_collectors(groups, device, mask_getter, seed=seed)
    try:
        run_calib()
    finally:
        for h in collector_hooks:
            h.remove()
        for h in cleanup_hooks:
            h.remove()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    print(f"[calibrate] forward statistics collected in {time.perf_counter() - t_collect:.2f}s", flush=True)

    # 3. Per-group SmoothQuant alpha search + Weight-Clipping MSE search + Block-Cholesky GPTQ + Pre-Norm folding.
    t_solve = time.perf_counter()
    quant_tensors: dict[str, QuantizedLinear] = {}
    norm_overrides: dict[str, np.ndarray] = {}
    alpha_hist: dict[str, int] = {f"{a:.2f}": 0 for a in ALPHA_GRID}
    folded_groups = 0
    identity_unfolded_groups = 0
    explicit_smooth_groups = 0
    total_rows_quantized = 0
    clip_ratios = torch.linspace(1.0, CLIP_MIN_RATIO, CLIP_STEPS, dtype=torch.float32, device=device)
    alpha_tensor = torch.tensor(ALPHA_GRID, dtype=torch.float32, device=device)
    won_tensors: list[torch.Tensor] = []

    # Solve largest-Hessian groups first (e.g. 4304x4304 MLP down/fc2) so multi-GiB Hessians release immediately!
    solve_order = sorted(groups, key=lambda grp: grp.in_dim, reverse=True)
    for g in solve_order:
        assert g.hessian is not None and g.act_max is not None and g.samples
        x_sub = torch.cat(g.samples, dim=0).to(device=device, dtype=torch.float32)
        g.samples.clear()
        h_mat = g.hessian / max(g.token_count, 1)
        g.hessian = None
        raw_amax = g.act_max
        g.act_max = None

        # Full-stream activation envelope damped by a dead-channel floor (prevents dead-GELU 1000x blowups!).
        med_act = torch.median(raw_amax).clamp_min(1e-6)
        act_scale = torch.maximum(raw_amax, med_act * DEAD_CHANNEL_FLOOR_RATIO).clamp_min(1e-6)

        member_weights = [mem.module.weight.detach().to(device=device, dtype=torch.float32) for mem in g.members]
        member_rows = [int(w.shape[0]) for w in member_weights]
        w_cat = member_weights[0] if len(member_weights) == 1 else torch.cat(member_weights, dim=0)
        w_max = w_cat.abs().amax(dim=0).clamp_min(1e-6)

        # Build all candidate SmoothQuant scales [A, K] and evaluate all alphas & members in one compiled BMM!
        s_grid = (act_scale[None, :].pow(alpha_tensor[:, None]) / w_max[None, :].pow(1.0 - alpha_tensor[:, None])).clamp_min(1e-6)
        s_grid = s_grid / torch.exp(torch.log(s_grid).mean(dim=1, keepdim=True))
        s_grid = s_grid.clamp(1.0 / MAX_SMOOTH_SCALE, MAX_SMOOTH_SCALE)
        si_grid = 1.0 / s_grid
        si_grid[0].fill_(1.0)  # ALPHA_GRID[0] == 0.0 -> exact identity

        col_err_sq, col_ref_sq = _eval_alpha_cols_tiled(alpha_cols_fn, x_sub, w_cat, si_grid)
        losses_gpu = torch.zeros(len(ALPHA_GRID), dtype=torch.float32, device=device)
        row_off = 0
        for m_rows in member_rows:
            denom = col_ref_sq[row_off : row_off + m_rows].sum().clamp_min(1e-12)
            losses_gpu = losses_gpu + col_err_sq[:, row_off : row_off + m_rows].sum(dim=1) / denom
            row_off += m_rows
        losses_list = losses_gpu.tolist()

        can_fold = bool(fold_prenorm and g.fold_norm_module is not None and g.fold_weight_key is not None)
        best_idx = int(min(range(len(losses_list)), key=losses_list.__getitem__))
        loss_alpha0 = losses_list[0]
        best_loss = losses_list[best_idx]
        # On non-foldable layers, keep identity (smooth_inv = None) if alpha > 0 saves < 2% relative MSE.
        if not can_fold and best_idx > 0 and best_loss >= 0.98 * loss_alpha0:
            best_idx = 0
        best_alpha = ALPHA_GRID[best_idx]
        best_si = si_grid[best_idx]
        alpha_hist[f"{best_alpha:.2f}"] += 1

        # Precompute quantized activation subsample x_hat and target y_ref_cat once across concatenated group rows.
        x_s = x_sub * best_si
        sa_sub = (x_s.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-12)
        x_hat = torch.clamp(torch.round(x_s / sa_sub), -127.0, 127.0) * sa_sub
        y_ref_cat = x_sub @ w_cat.t()
        w_s_cat = w_cat / best_si

        h_inv_chol = _compute_cholesky_hinv(h_mat, best_si) if use_gptq else None
        del h_mat

        # Solve 16-step weight clipping and Block-Cholesky GPTQ across all group rows at once!
        sw_cat = _search_clip_scales_tiled(clip_fn, x_hat, y_ref_cat, w_s_cat, clip_ratios)
        q_cat, won_t, tot_rows = _quantize_group_gptq_or_rtn(w_s_cat, sw_cat, h_inv_chol, x_hat, y_ref_cat, gptq_blk_fn)
        won_tensors.append(won_t)
        total_rows_quantized += tot_rows

        # Determine whether smooth_inv is folded into Pre-Norm, omitted (alpha == 0), or stored explicitly.
        runtime_si_torch: torch.Tensor | None
        runtime_si_np: np.ndarray | None
        if best_alpha == 0.0:
            runtime_si_torch = None
            runtime_si_np = None
            if can_fold:
                folded_groups += 1
            else:
                identity_unfolded_groups += 1
        elif can_fold:
            folded_groups += 1
            runtime_si_torch = None
            runtime_si_np = None
            norm_mod = g.fold_norm_module
            assert norm_mod is not None and g.fold_weight_key is not None
            with torch.no_grad():
                nw = norm_mod.weight.detach().to(device=device, dtype=torch.float32) * best_si
                norm_mod.weight.copy_(nw.to(dtype=norm_mod.weight.dtype))
                norm_overrides[g.fold_weight_key] = np.ascontiguousarray(nw.cpu().numpy(), dtype="<f4")
                if g.fold_bias_key is not None and getattr(norm_mod, "bias", None) is not None:
                    nb = norm_mod.bias.detach().to(device=device, dtype=torch.float32) * best_si
                    norm_mod.bias.copy_(nb.to(dtype=norm_mod.bias.dtype))
                    norm_overrides[g.fold_bias_key] = np.ascontiguousarray(nb.cpu().numpy(), dtype="<f4")
        else:
            explicit_smooth_groups += 1
            runtime_si_torch = best_si
            runtime_si_np = np.ascontiguousarray(best_si.cpu().numpy(), dtype="<f4")

        # Update member module weights in place on GPU and install dynamic W8A8 activation hooks for holdout check.
        w_deq_cat = q_cat.to(torch.float32) * sw_cat[:, None]
        q_cat_np = np.ascontiguousarray(q_cat.cpu().numpy(), dtype=np.int8)
        sw_cat_np = np.ascontiguousarray(sw_cat.cpu().numpy(), dtype="<f4")
        row_off = 0
        for mem, m_rows in zip(g.members, member_rows):
            with torch.no_grad():
                mem.module.weight.copy_(w_deq_cat[row_off : row_off + m_rows].to(dtype=mem.module.weight.dtype))
            q_np = q_cat_np[row_off : row_off + m_rows]
            sw_np = sw_cat_np[row_off : row_off + m_rows]
            row_off += m_rows
            n_parts = len(mem.tensor_names)
            if n_parts == 1:
                quant_tensors[mem.tensor_names[0]] = QuantizedLinear(
                    q_weight=np.ascontiguousarray(q_np),
                    weight_scale=np.ascontiguousarray(sw_np),
                    smooth_inv=runtime_si_np,
                )
            else:
                part_out = q_np.shape[0] // n_parts
                for p_idx, t_name in enumerate(mem.tensor_names):
                    s0, s1 = p_idx * part_out, (p_idx + 1) * part_out
                    quant_tensors[t_name] = QuantizedLinear(
                        q_weight=np.ascontiguousarray(q_np[s0:s1]),
                        weight_scale=np.ascontiguousarray(sw_np[s0:s1]),
                        smooth_inv=runtime_si_np,
                    )

            def act_quant_pre_hook(
                _m: nn.Module,
                args: tuple[Any, ...],
                si_opt: torch.Tensor | None = runtime_si_torch,
            ) -> tuple[Any, ...]:
                x = args[0]
                xf = x.float()
                if si_opt is not None:
                    xf = xf * si_opt
                sa = (xf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-12)
                xq = (torch.clamp(torch.round(xf / sa), -127.0, 127.0) * sa).to(dtype=x.dtype)
                return (xq,) + args[1:]

            mem.module.register_forward_pre_hook(act_quant_pre_hook)

        del x_sub, x_hat, y_ref_cat, w_s_cat, w_deq_cat, q_cat, sw_cat, h_inv_chol

    gptq_rows_won = int(torch.stack(won_tensors).sum().item()) if won_tensors else 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    solve_sec = time.perf_counter() - t_solve
    print(
        f"[calibrate] solved {len(groups)} groups in {solve_sec:.2f}s "
        f"(folded={folded_groups}, identity_unfolded={identity_unfolded_groups}, explicit_smooth={explicit_smooth_groups}, "
        f"GPTQ improved {gptq_rows_won}/{total_rows_quantized} rows = {100.0 * gptq_rows_won / max(total_rows_quantized, 1):.1f}%)",
        flush=True,
    )

    # 4. Verify W8A8 + folded-norm graph on strictly disjoint holdout set!
    t_eval = time.perf_counter()
    cand_holdout = run_holdout()
    if device.type == "cuda":
        torch.cuda.synchronize()
    holdout_summary = _cosine_summary(ref_holdout, cand_holdout)
    print(
        f"[calibrate] holdout verification ({time.perf_counter() - t_eval:.2f}s): "
        f"min_cosine={holdout_summary['min_cosine']:.6f} mean_cosine={holdout_summary['mean_cosine']:.6f}",
        flush=True,
    )
    for k, row in holdout_summary["cases"].items():
        print(f"  {k:20s} n={row['count']:3d}  min={row['min_cosine']:.6f}  mean={row['mean_cosine']:.6f}", flush=True)

    tagger_metrics: dict[str, Any] | None = None
    if is_tagger and tagger_raw_cfg is not None:
        tagger_metrics = _tagger_holdout_metrics(
            ref_holdout["holdout_logits"],
            cand_holdout["holdout_logits"],
            tagger_raw_cfg,
        )
        print(
            f"[calibrate] tagger holdout: F1={tagger_metrics['tag_f1']:.4f} "
            f"(P={tagger_metrics['tag_precision']:.4f}, R={tagger_metrics['tag_recall']:.4f}, "
            f"prob_mean_diff={tagger_metrics['prob_mean_abs_diff']:.5f}, "
            f"prob_max_diff={tagger_metrics['prob_max_abs_diff']:.4f})",
            flush=True,
        )

    if holdout_summary["min_cosine"] is not None and holdout_summary["min_cosine"] < 0.98:
        raise SystemExit(f"holdout min_cosine {holdout_summary['min_cosine']:.6f} < 0.98 safety gate")
    if holdout_summary["mean_cosine"] is not None and holdout_summary["mean_cosine"] < 0.995:
        raise SystemExit(f"holdout mean_cosine {holdout_summary['mean_cosine']:.6f} < 0.995 safety gate")

    report = {
        "scheme": "w8a8_smooth_clip_gptq_fold",
        "datasets": {
            "images": (
                "local_image_dir"
                if calib_image_dir is not None
                else [f"{FLICKR30K_REPO}@{FLICKR30K_REVISION[:12]}", f"{COCO_REPO}@{COCO_REVISION[:12]}"]
            ),
            "texts": (
                []
                if is_tagger
                else [
                    f"{FLICKR30K_REPO}@{FLICKR30K_REVISION[:12]}",
                    f"{COCO_REPO}@{COCO_REVISION[:12]}",
                    f"{WIKIPEDIA_REPO}@{WIKIPEDIA_REVISION[:12]}(en,zh,ja)",
                ]
            ),
            "calib_images": num_calib_images,
            "val_images": num_val_images,
            "calib_texts": 0 if is_tagger else num_calib_texts,
            "val_texts": 0 if is_tagger else num_val_texts,
            "audios": (
                [
                    f"{FLEURS_REPO}@{FLEURS_REVISION[:12]}(en,zh,ja)",
                    f"{ESC50_REPO}@{ESC50_REVISION[:12]}",
                    f"{LIBRISPEECH_REPO}@{LIBRISPEECH_REVISION[:12]}",
                ]
                if want_audio
                else []
            ),
            "calib_audios": num_calib_audios if want_audio else 0,
            "val_audios": num_val_audios if want_audio else 0,
            "seed": seed,
        },
        "solver": {
            "alpha_grid": list(ALPHA_GRID),
            "alpha_histogram": alpha_hist,
            "max_smooth_scale": MAX_SMOOTH_SCALE,
            "dead_channel_floor_ratio": DEAD_CHANNEL_FLOOR_RATIO,
            "weight_clip_grid": [0.85, 1.0, 16],
            "gptq": bool(use_gptq),
            "gptq_rows_improved": gptq_rows_won,
            "total_rows": total_rows_quantized,
            "prenorm_folded_groups": folded_groups,
            "identity_unfolded_groups": identity_unfolded_groups,
            "explicit_smooth_groups": explicit_smooth_groups,
            "torch_compile": can_compile,
            "total_seconds": round(time.perf_counter() - t_start, 2),
        },
        "holdout_verification": holdout_summary,
    }
    if tagger_metrics is not None:
        report["tagger_holdout"] = tagger_metrics
    return CalibrationResult(
        model_name=base_model,
        quant_tensors=quant_tensors,
        norm_overrides=norm_overrides,
        report=report,
    )


def save_calibration_safetensors(path: Path, result: CalibrationResult) -> None:
    """Save a binary `.safetensors` calibration cache (never base64 JSON)."""
    import json

    tensors: dict[str, np.ndarray] = {}
    for name, ql in result.quant_tensors.items():
        tensors[f"q::{name}"] = ql.q_weight
        tensors[f"s::{name}"] = ql.weight_scale
        if ql.smooth_inv is not None:
            tensors[f"si::{name}"] = ql.smooth_inv
    for name, arr in result.norm_overrides.items():
        tensors[f"norm::{name}"] = arr
    metadata = {
        "format": "picurate-w8a8-calib-v2",
        "model": result.model_name,
        "report_json": json.dumps(result.report, separators=(",", ":")),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path), metadata=metadata)


def load_calibration_safetensors(path: Path, expected_model: str) -> CalibrationResult:
    """Load a binary `.safetensors` calibration cache."""
    import json

    base_model = expected_model.removesuffix("-text").removesuffix("_text")
    quant_q: dict[str, np.ndarray] = {}
    quant_s: dict[str, np.ndarray] = {}
    quant_si: dict[str, np.ndarray] = {}
    norm_overrides: dict[str, np.ndarray] = {}
    with safe_open(str(path), framework="numpy") as f:
        meta = f.metadata() or {}
        if meta.get("format") != "picurate-w8a8-calib-v2":
            raise SystemExit(f"{path}: unsupported calibration safetensors format {meta.get('format')!r}")
        if meta.get("model") != base_model:
            raise SystemExit(f"{path}: calibration is for {meta.get('model')!r}, expected {base_model!r}")
        report = json.loads(meta.get("report_json", "{}"))
        for key in f.keys():
            if key.startswith("q::"):
                quant_q[key[3:]] = f.get_tensor(key)
            elif key.startswith("s::"):
                quant_s[key[3:]] = f.get_tensor(key)
            elif key.startswith("si::"):
                quant_si[key[4:]] = f.get_tensor(key)
            elif key.startswith("norm::"):
                norm_overrides[key[6:]] = f.get_tensor(key)
    quant_tensors = {
        name: QuantizedLinear(
            q_weight=quant_q[name],
            weight_scale=quant_s[name],
            smooth_inv=quant_si.get(name),
        )
        for name in quant_q
    }
    if tagger_metrics is not None:
        report["tagger_holdout"] = tagger_metrics
    return CalibrationResult(
        model_name=base_model,
        quant_tensors=quant_tensors,
        norm_overrides=norm_overrides,
        report=report,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("embeddinggemma2", "siglip2", "pixai-tagger"), required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--calib-images", type=int, default=96)
    parser.add_argument("--val-images", type=int, default=32)
    parser.add_argument("--calib-texts", type=int, default=128)
    parser.add_argument("--val-texts", type=int, default=32)
    parser.add_argument("--calib-audios", type=int, default=96)
    parser.add_argument("--val-audios", type=int, default=32)
    parser.add_argument("--calib-image-dir", type=Path, default=None)
    parser.add_argument("--no-gptq", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--no-fold-prenorm", action="store_true")
    parser.add_argument("--out", type=Path, default=None, help="Optional output .safetensors calibration artifact")
    args = parser.parse_args()

    res = calibrate_w8a8(
        args.model,
        device_str=args.device,
        num_calib_images=args.calib_images,
        num_val_images=args.val_images,
        num_calib_texts=args.calib_texts,
        num_val_texts=args.val_texts,
        num_calib_audios=args.calib_audios,
        num_val_audios=args.val_audios,
        calib_image_dir=args.calib_image_dir,
        use_gptq=not args.no_gptq,
        use_compile=not args.no_compile,
        fold_prenorm=not args.no_fold_prenorm,
    )
    if args.out is not None:
        save_calibration_safetensors(args.out, res)
        print(f"[calibrate] saved binary calibration artifact to {args.out}", flush=True)


if __name__ == "__main__":
    main()
