"""Convert an official checkpoint into a packed FP32 or GPU-calibrated W8A8 safetensors model directory."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
from _common import (
    EMBEDDINGGEMMA2_REPO,
    EMBEDDINGGEMMA2_REVISION,
    PIXAI_TAGGER_REPO,
    PIXAI_TAGGER_REVISION,
    SIGLIP2_REPO,
    SIGLIP2_REVISION,
)
from calibrate import (
    CalibrationResult,
    QuantizedLinear,
    calibrate_w8a8,
    load_calibration_safetensors,
    save_calibration_safetensors,
)
from huggingface_hub import hf_hub_download
from safetensors import safe_open

PACKED_FORMAT = "picurate-packed-v1"
ALIGNMENT = 64
CHUNK_BYTES = 16 * 1024 * 1024

# 2-D lookup/position tables that are gathered by row rather than used in linear GEMM.
_NON_LINEAR_2D = frozenset(
    {
        "language_model.embed_tokens.weight",
        "text_model.embeddings.token_embedding.weight",
        "text_model.embeddings.position_embedding.weight",
        "vision_model.embeddings.position_embedding.weight",
        "pos_embed_tiled",
        "head_pool.pos_embed",
    }
)


def _pack_fp32_weight(tensor: torch.Tensor) -> np.ndarray:
    if tensor.ndim != 2:
        raise SystemExit("packed FP32 linear weights must be 2-D")
    weight = tensor.detach().to(device="cpu", dtype=torch.float32)
    out_dim, in_dim = weight.shape
    if out_dim % 16 != 0:
        raise SystemExit(f"FP32 panel shape {list(weight.shape)} must have out%16==0")
    # Packed panel layout: [out/16, in, 16].
    panels = weight.reshape(out_dim // 16, 16, in_dim).permute(0, 2, 1).contiguous()
    return panels.numpy().astype("<f4", copy=False)


def _pack_quantized_linear(
    ql: QuantizedLinear,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    q_w = np.asarray(ql.q_weight, dtype=np.int8)
    if q_w.ndim != 2:
        raise SystemExit("quantized linear weights must be 2-D")
    out_dim, in_dim = q_w.shape
    if out_dim % 16 != 0 or in_dim % 4 != 0:
        raise SystemExit(f"INT8 packed shape {list(q_w.shape)} must have out%16==0 and in%4==0")
    scale_w = np.ascontiguousarray(ql.weight_scale, dtype="<f4")
    if scale_w.shape != (out_dim,):
        raise SystemExit(f"weight_scale shape {scale_w.shape} != ({out_dim},)")
    colsum = q_w.astype(np.int32).sum(axis=1).astype("<f4", copy=False)
    # Packed panel layout: [out/16, in/4, 16 output cols, 4 k bytes], shared by AVX2 and AVX512-VNNI.
    panels = q_w.reshape(out_dim // 16, 16, in_dim // 4, 4)
    packed = np.ascontiguousarray(panels.transpose(0, 2, 1, 3), dtype=np.int8)
    smooth_inv = None
    if ql.smooth_inv is not None:
        smooth_inv = np.ascontiguousarray(ql.smooth_inv, dtype="<f4")
        if smooth_inv.shape != (in_dim,):
            raise SystemExit(f"smooth_inv shape {smooth_inv.shape} != ({in_dim},)")
    return packed, scale_w, np.ascontiguousarray(colsum, dtype="<f4"), smooth_inv


def _siglip2_text_config(raw: dict) -> dict:
    text = raw.get("text_config", {})
    return {
        "vocab_size": int(text.get("vocab_size", 256000)),
        "hidden_size": int(text.get("hidden_size", 1152)),
        "intermediate_size": int(text.get("intermediate_size", 4304)),
        "num_hidden_layers": int(text.get("num_hidden_layers", 27)),
        "num_attention_heads": int(text.get("num_attention_heads", 16)),
        "max_position_embeddings": int(text.get("max_position_embeddings", 64)),
        "projection_size": int(text.get("projection_size", text.get("hidden_size", 1152))),
        "layer_norm_eps": float(text.get("layer_norm_eps", 1e-6)),
        "hidden_act": str(text.get("hidden_act", "gelu_pytorch_tanh")),
    }


def _embeddinggemma2_text_config(raw: dict) -> dict:
    text = raw.get("text_config", {})
    layer_types = list(text.get("layer_types", []))
    per_layer = text.get("per_layer_config", {}) or {}
    default_head_dim = int(text.get("head_dim", 256))
    default_kv_heads = int(text.get("num_key_value_heads", 2))

    def layer_override(index: int, key: str, default: int) -> int:
        for candidate in (f"{index:02d}", str(index), index):
            if candidate in per_layer:
                return int(per_layer[candidate].get(key, default))
        return default

    rope = text.get("rope_parameters", {})
    return {
        "vocab_size": int(text.get("vocab_size", 262144)),
        "hidden_size": int(text.get("hidden_size", 512)),
        "intermediate_size": int(text.get("intermediate_size", 2048)),
        "num_hidden_layers": int(text.get("num_hidden_layers", 24)),
        "num_attention_heads": int(text.get("num_attention_heads", 4)),
        "embedding_dim": int(text.get("embedding_dim", 768)),
        "hidden_size_per_layer_input": int(text.get("hidden_size_per_layer_input", 512)),
        "rms_norm_eps": float(text.get("rms_norm_eps", 1e-6)),
        "sliding_window": int(text.get("sliding_window", 512)),
        "hidden_activation": str(text.get("hidden_activation", "gelu_pytorch_tanh")),
        "layer_types": layer_types,
        "layer_head_dims": [layer_override(i, "head_dim", default_head_dim) for i in range(len(layer_types))],
        "layer_num_key_value_heads": [layer_override(i, "num_key_value_heads", default_kv_heads) for i in range(len(layer_types))],
        "sliding_rope_theta": float(rope.get("sliding_attention", {}).get("rope_theta", 10000.0)),
        "full_rope_theta": float(rope.get("full_attention", {}).get("rope_theta", 1000000.0)),
        "max_length": 8192,
        "image_token_id": int(raw.get("image_token_id", 258880)),
        "audio_token_id": int(raw.get("audio_token_id", 258881)),
        "boa_token_id": int(raw.get("boa_token_id", 256000)),
        "eoa_token_id": int(raw.get("eoa_token_index", raw.get("eoa_token_id", 258883))),
        "pad_token_id": int(raw.get("pad_token_id", 0)),
    }


def _embeddinggemma2_vision_config(raw: dict) -> dict:
    vision = raw.get("vision_config", {})
    rope = vision.get("rope_parameters", {})
    return {
        "hidden_size": int(vision.get("hidden_size", 768)),
        "intermediate_size": int(vision.get("intermediate_size", 3072)),
        "num_hidden_layers": int(vision.get("num_hidden_layers", 16)),
        "num_attention_heads": int(vision.get("num_attention_heads", 12)),
        "num_key_value_heads": int(vision.get("num_key_value_heads", 12)),
        "head_dim": int(vision.get("head_dim", 64)),
        "patch_size": int(vision.get("patch_size", 16)),
        "pooling_kernel_size": int(vision.get("pooling_kernel_size", 3)),
        "position_embedding_size": int(vision.get("position_embedding_size", 10240)),
        "rms_norm_eps": float(vision.get("rms_norm_eps", 1e-6)),
        "rope_theta": float(rope.get("rope_theta", 100.0)),
        "hidden_activation": str(vision.get("hidden_activation", "gelu_pytorch_tanh")),
        "standardize": bool(vision.get("standardize", False)),
        "default_output_length": int(vision.get("default_output_length", 280)),
    }


def _embeddinggemma2_audio_config(raw: dict, preproc: dict | None = None) -> dict:
    audio = raw.get("audio_config", {}) or {}
    fe = preproc or {}
    sub_ch = list(audio.get("subsampling_conv_channels", [128, 32]))
    return {
        "hidden_size": int(audio.get("hidden_size", 1024)),
        "num_hidden_layers": int(audio.get("num_hidden_layers", 12)),
        "num_attention_heads": int(audio.get("num_attention_heads", 8)),
        "attention_chunk_size": int(audio.get("attention_chunk_size", 12)),
        "attention_context_left": int(audio.get("attention_context_left", 13)),
        "attention_context_right": int(audio.get("attention_context_right", 0)),
        "attention_logit_cap": float(audio.get("attention_logit_cap", 50.0)),
        "attention_invalid_logits_value": float(audio.get("attention_invalid_logits_value", -1.0e9)),
        "conv_kernel_size": int(audio.get("conv_kernel_size", 5)),
        "gradient_clipping": float(audio.get("gradient_clipping", 1.0e10)),
        "hidden_act": str(audio.get("hidden_act", "silu")),
        "output_proj_dims": int(audio.get("output_proj_dims", 1536)),
        "residual_weight": float(audio.get("residual_weight", 0.5)),
        "rms_norm_eps": float(audio.get("rms_norm_eps", 1e-6)),
        "subsampling_conv_channels": [int(c) for c in sub_ch],
        "use_clipped_linears": bool(audio.get("use_clipped_linears", True)),
        "sampling_rate": int(fe.get("sampling_rate", 16000)),
        "feature_size": int(fe.get("feature_size", 128)),
        "fft_length": int(fe.get("fft_length", 512)),
        "frame_length": int(fe.get("frame_length", 320)),
        "hop_length": int(fe.get("hop_length", 160)),
        "min_frequency": float(fe.get("min_frequency", 0.0)),
        "max_frequency": float(fe.get("max_frequency", 8000.0)),
        "mel_floor": float(fe.get("mel_floor", 0.001)),
    }


def _siglip2_vision_config(raw: dict) -> dict:
    vision = raw.get("vision_config", {})
    return {
        "hidden_size": int(vision.get("hidden_size", 1152)),
        "intermediate_size": int(vision.get("intermediate_size", 4304)),
        "num_hidden_layers": int(vision.get("num_hidden_layers", 27)),
        "num_attention_heads": int(vision.get("num_attention_heads", 16)),
        "layer_norm_eps": 1e-6,
        "hidden_act": "gelu_pytorch_tanh",
        "patch_size": 16,
        "position_embedding_grid": 16,
    }


def _write_model_dir(
    out_dir: Path,
    *,
    model_name: str,
    repo: str,
    revision: str,
    config: dict,
    extra: dict,
    checkpoint: Any,
    keys: list[str],
    tokenizer_path: Path | None,
    calib: CalibrationResult | None = None,
) -> None:
    quant_tensors = calib.quant_tensors if calib is not None else {}
    norm_overrides = calib.norm_overrides if calib is not None else {}
    has_quant = any(name in quant_tensors for name in keys)
    precision = "w8a8" if has_quant else "fp32"

    raw_specs: list[dict[str, Any]] = []
    for name in keys:
        view = checkpoint.get_slice(name)
        dtype = str(view.get_dtype())
        if dtype not in ("F32", "BF16"):
            raise SystemExit(f"{name}: unsupported checkpoint dtype {dtype}")
        shape = list(view.get_shape())
        is_linear = len(shape) == 2 and name not in _NON_LINEAR_2D
        if is_linear and name in quant_tensors:
            out_dim, in_dim = shape
            ql = quant_tensors[name]
            if ql.q_weight.shape != (out_dim, in_dim):
                raise SystemExit(f"{name}: quantized shape {ql.q_weight.shape} != {(out_dim, in_dim)}")
            if out_dim % 16 != 0 or in_dim % 4 != 0:
                raise SystemExit(f"{name}: INT8 packed shape must have out%16==0 and in%4==0")
            raw_specs.extend(
                [
                    {
                        "name": f"{name}.int8_packed",
                        "source": name,
                        "kind": "int8_packed",
                        "shape": [out_dim // 16, in_dim // 4, 16, 4],
                        "dtype": "I8",
                        "bytes": out_dim * in_dim,
                    },
                    {
                        "name": f"{name}.weight_scale",
                        "source": name,
                        "kind": "weight_scale",
                        "shape": [out_dim],
                        "dtype": "F32",
                        "bytes": out_dim * 4,
                    },
                    {
                        "name": f"{name}.weight_colsum",
                        "source": name,
                        "kind": "weight_colsum",
                        "shape": [out_dim],
                        "dtype": "F32",
                        "bytes": out_dim * 4,
                    },
                ]
            )
            if ql.smooth_inv is not None:
                raw_specs.append(
                    {
                        "name": f"{name}.smooth_inv",
                        "source": name,
                        "kind": "smooth_inv",
                        "shape": [in_dim],
                        "dtype": "F32",
                        "bytes": in_dim * 4,
                    }
                )
        elif is_linear:
            out_dim, in_dim = shape
            if out_dim % 16 != 0:
                raise SystemExit(f"{name}: packed FP32 linear weight must have out%16==0")
            raw_specs.append(
                {
                    "name": f"{name}.fp32_packed",
                    "source": name,
                    "kind": "fp32_packed",
                    "shape": [out_dim // 16, in_dim, 16],
                    "dtype": "F32",
                    "bytes": out_dim * in_dim * 4,
                }
            )
        else:
            elements = math.prod(shape)
            raw_specs.append(
                {
                    "name": name,
                    "source": name,
                    "kind": "norm_override" if name in norm_overrides else "raw_f32",
                    "shape": shape,
                    "dtype": "F32",
                    "bytes": elements * 4,
                }
            )

    # Place 64-byte-divisible tensors first so every packed matrix and vector lands on a 64-byte
    # cache-line boundary while keeping contiguous safetensors `data_offsets` (no gaps).
    raw_specs.sort(key=lambda item: (0 if item["bytes"] % ALIGNMENT == 0 else 1, item["source"], item["name"]))

    st_header: dict[str, Any] = {
        "__metadata__": {
            "format": PACKED_FORMAT,
            "model": model_name,
            "precision": precision,
            "repo": repo,
            "revision": revision,
        }
    }
    offset = 0
    for spec in raw_specs:
        end = offset + spec["bytes"]
        st_header[spec["name"]] = {
            "dtype": spec["dtype"],
            "shape": spec["shape"],
            "data_offsets": [offset, end],
        }
        spec["offset"] = offset
        offset = end
    total_data_bytes = offset

    header_bytes = json.dumps(st_header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (ALIGNMENT - ((8 + len(header_bytes)) % ALIGNMENT)) % ALIGNMENT
    header_bytes += b" " * pad
    data_start = 8 + len(header_bytes)
    assert data_start % ALIGNMENT == 0

    config_doc = {
        "format": 1,
        "model": model_name,
        "precision": precision,
        "repo": repo,
        "revision": revision,
        "config": config,
        "extra": extra,
    }

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = out_dir.with_name(f".{out_dir.name}.tmp-{os.getpid()}")
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)
    try:
        (stage_dir / "config.json").write_text(
            json.dumps(config_doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        if tokenizer_path is not None:
            shutil.copyfile(tokenizer_path, stage_dir / "tokenizer.json")
        weights_file = stage_dir / "model.safetensors"
        with open(weights_file, "wb") as stream:
            stream.write(struct.pack("<Q", len(header_bytes)))
            stream.write(header_bytes)
            cached_source: str | None = None
            cached_quant: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None = None
            for spec in raw_specs:
                assert stream.tell() == data_start + spec["offset"]
                source = spec["source"]
                kind = spec["kind"]
                if kind in ("int8_packed", "weight_scale", "weight_colsum", "smooth_inv"):
                    if cached_source != source or cached_quant is None:
                        cached_quant = _pack_quantized_linear(quant_tensors[source])
                        cached_source = source
                    packed, scale_w, colsum, smooth_inv = cached_quant
                    if kind == "smooth_inv":
                        assert smooth_inv is not None
                        array = smooth_inv
                    else:
                        array = {
                            "int8_packed": packed,
                            "weight_scale": scale_w,
                            "weight_colsum": colsum,
                        }[kind]
                elif kind == "fp32_packed":
                    array = _pack_fp32_weight(checkpoint.get_tensor(source))
                elif kind == "norm_override":
                    array = np.ascontiguousarray(norm_overrides[source], dtype="<f4")
                else:
                    tensor = checkpoint.get_tensor(source)
                    if tensor.dtype != torch.float32:
                        tensor = tensor.to(dtype=torch.float32)
                    array = np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype="<f4")
                view = memoryview(np.ascontiguousarray(array)).cast("B")
                if len(view) != spec["bytes"]:
                    raise AssertionError(f"{spec['name']}: byte length {len(view)} != {spec['bytes']}")
                for start in range(0, len(view), CHUNK_BYTES):
                    stream.write(view[start : start + CHUNK_BYTES])
            if stream.tell() != data_start + total_data_bytes:
                raise AssertionError("safetensors file length mismatch")

        if out_dir.exists():
            backup_dir = out_dir.with_name(f".{out_dir.name}.old-{os.getpid()}")
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            os.replace(out_dir, backup_dir)
            os.replace(stage_dir, out_dir)
            shutil.rmtree(backup_dir)
        else:
            os.replace(stage_dir, out_dir)
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir)

    print(
        f"Wrote {out_dir} ({data_start + total_data_bytes} bytes in model.safetensors, "
        f"{len(raw_specs)} tensors, precision={precision})"
    )
    print(f"repo={repo} revision={revision} model={model_name}")


class _TensorSlice:
    def __init__(self, shape: list[int]):
        self._shape = shape

    def get_shape(self) -> list[int]:
        return self._shape

    def get_dtype(self) -> str:
        return "F32"


class _DictCheckpoint:
    """In-memory safetensors-compatible adapter for reshaped/split model tensors (e.g. PixAI tagger)."""

    def __init__(self, tensors: dict[str, torch.Tensor]):
        self._tensors = tensors

    def get_slice(self, name: str) -> _TensorSlice:
        return _TensorSlice(list(self._tensors[name].shape))

    def get_tensor(self, name: str) -> torch.Tensor:
        return self._tensors[name]


def _pack_pixai_tagger(
    out_dir: Path,
    repo: str,
    revision: str,
    calib: CalibrationResult | None,
) -> None:
    from picurate.tagger.model import TaggerConfig

    config_path = Path(hf_hub_download(repo, "config.json", revision=revision))
    model_path = Path(hf_hub_download(repo, "model.safetensors", revision=revision))
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = TaggerConfig.from_json(raw)
    grid = cfg.img_size // cfg.patch_size
    dim = cfg.embed_dim
    padded_classes = ((cfg.num_classes + 15) // 16) * 16

    config = {
        "img_size": cfg.img_size,
        "patch_size": cfg.patch_size,
        "embed_dim": dim,
        "depth": cfg.depth,
        "num_heads": cfg.num_heads,
        "mlp_hidden": cfg.mlp_hidden,
        "window_size": cfg.window_size,
        "global_blocks": list(cfg.global_blocks),
        "pretrain_grid": cfg.pretrain_grid,
        "rope_pt": cfg.rope_pt,
        "num_classes": cfg.num_classes,
        "head_padded_classes": padded_classes,
    }
    extra: dict[str, Any] = {
        "tags": raw["tags"],
        "tags_split": raw["tags_split"],
        "category_best_threshold": raw.get("category_best_threshold"),
        "tags_best_threshold": raw.get("tags_best_threshold"),
    }
    if calib is not None:
        extra["quantization"] = calib.report

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(model_path, framework="pt") as ckpt:
        # Conv2d(3, dim, P, P, bias=False) -> [dim, 3*P*P] packed FP32 linear.
        patch_w = ckpt.get_tensor("patch_embed.proj.weight").to(dtype=torch.float32)
        tensors["patch_embed.proj.weight"] = patch_w.reshape(dim, -1).contiguous()

        # Pre-tile [1, pretrain_grid^2 + 1, dim] -> [grid * grid, dim] row-major FP32.
        pos_raw = ckpt.get_tensor("pos_embed").to(dtype=torch.float32)
        p = cfg.pretrain_grid
        pos_grid = pos_raw[:, 1:].reshape(1, p, p, dim)
        reps = grid // p + 1
        pos_tiled = pos_grid.tile(1, reps, reps, 1)[:, :grid, :grid].reshape(grid * grid, dim).contiguous()
        tensors["pos_embed_tiled"] = pos_tiled

        for key in ("ln_pre.weight", "ln_pre.bias"):
            tensors[key] = ckpt.get_tensor(key).to(dtype=torch.float32)

        for i in range(cfg.depth):
            pref = f"blocks.{i}"
            for suffix in (
                "norm1.weight",
                "norm1.bias",
                "attn.proj.weight",
                "attn.proj.bias",
                "norm2.weight",
                "norm2.bias",
                "mlp.fc1.weight",
                "mlp.fc1.bias",
                "mlp.fc2.weight",
                "mlp.fc2.bias",
            ):
                k = f"{pref}.{suffix}"
                tensors[k] = ckpt.get_tensor(k).to(dtype=torch.float32)
            qkv_w = ckpt.get_tensor(f"{pref}.attn.qkv.weight").to(dtype=torch.float32)
            qkv_b = ckpt.get_tensor(f"{pref}.attn.qkv.bias").to(dtype=torch.float32)
            for idx, name in enumerate(("q_proj", "k_proj", "v_proj")):
                tensors[f"{pref}.attn.{name}.weight"] = qkv_w[idx * dim : (idx + 1) * dim].contiguous()
                tensors[f"{pref}.attn.{name}.bias"] = qkv_b[idx * dim : (idx + 1) * dim].contiguous()

        for key in (
            "head_pool.norm.weight",
            "head_pool.norm.bias",
            "head_pool.q",
            "head_pool.pos_embed",
            "head_pool.proj.weight",
            "head_pool.proj.bias",
        ):
            tensors[key] = ckpt.get_tensor(key).to(dtype=torch.float32)
        pool_kv_w = ckpt.get_tensor("head_pool.kv.weight").to(dtype=torch.float32)
        pool_kv_b = ckpt.get_tensor("head_pool.kv.bias").to(dtype=torch.float32)
        for idx, name in enumerate(("k_proj", "v_proj")):
            tensors[f"head_pool.{name}.weight"] = pool_kv_w[idx * dim : (idx + 1) * dim].contiguous()
            tensors[f"head_pool.{name}.bias"] = pool_kv_b[idx * dim : (idx + 1) * dim].contiguous()

        head_w = ckpt.get_tensor("head.weight").to(dtype=torch.float32)
        head_b = ckpt.get_tensor("head.bias").to(dtype=torch.float32)
        pad_rows = padded_classes - cfg.num_classes
        if pad_rows > 0:
            head_w = torch.cat([head_w, torch.zeros((pad_rows, dim), dtype=torch.float32)], dim=0)
            head_b = torch.cat([head_b, torch.zeros((pad_rows,), dtype=torch.float32)], dim=0)
        tensors["head.weight"] = head_w.contiguous()
        tensors["head.bias"] = head_b.contiguous()

    adapter = _DictCheckpoint(tensors)
    _write_model_dir(
        out_dir,
        model_name="pixai_tagger",
        repo=repo,
        revision=revision,
        config=config,
        extra=extra,
        checkpoint=adapter,
        keys=sorted(tensors.keys()),
        tokenizer_path=None,
        calib=calib,
    )


def _pack_common(
    model_choice: str,
    out_dir: Path,
    repo: str,
    revision: str,
    calib: CalibrationResult | None,
) -> None:
    if model_choice == "pixai-tagger":
        _pack_pixai_tagger(out_dir, repo, revision, calib)
        return
    config_path = Path(hf_hub_download(repo, "config.json", revision=revision))
    model_path = Path(hf_hub_download(repo, "model.safetensors", revision=revision))
    tokenizer_path = Path(hf_hub_download(repo, "tokenizer.json", revision=revision))
    raw = json.loads(config_path.read_text(encoding="utf-8"))

    if model_choice == "siglip2-text":
        model_name = "siglip2_text"
        config = _siglip2_text_config(raw)
        prefixes: tuple[str, ...] = ("text_model.",)
        has_logit_extra = True
    elif model_choice == "siglip2":
        model_name = "siglip2"
        config = {"text": _siglip2_text_config(raw), "vision": _siglip2_vision_config(raw)}
        prefixes = ("text_model.", "vision_model.")
        has_logit_extra = True
    elif model_choice == "embeddinggemma2-text":
        model_name = "embeddinggemma2_text"
        config = _embeddinggemma2_text_config(raw)
        prefixes = ("language_model.",)
        has_logit_extra = False
    else:
        preproc_path = Path(hf_hub_download(repo, "preprocessor_config.json", revision=revision))
        preproc = json.loads(preproc_path.read_text(encoding="utf-8"))
        model_name = "embeddinggemma2"
        config = {
            "text": _embeddinggemma2_text_config(raw),
            "vision": _embeddinggemma2_vision_config(raw),
            "audio": _embeddinggemma2_audio_config(raw, preproc),
        }
        prefixes = ("language_model.", "vision_tower.", "embed_vision.", "audio_tower.", "embed_audio.")
        has_logit_extra = False

    with safe_open(model_path, framework="pt") as checkpoint:
        keys = sorted(name for name in checkpoint.keys() if name.startswith(prefixes))
        if not keys:
            raise SystemExit(f"{model_path}: no matching tensors found for {model_choice}")
        extra: dict[str, Any] = {}
        if has_logit_extra:
            for field in ("logit_scale", "logit_bias"):
                extra[field] = float(checkpoint.get_tensor(field).reshape(-1)[0].item())
        if calib is not None:
            extra["quantization"] = calib.report
        _write_model_dir(
            out_dir,
            model_name=model_name,
            repo=repo,
            revision=revision,
            config=config,
            extra=extra,
            checkpoint=checkpoint,
            keys=keys,
            tokenizer_path=tokenizer_path,
            calib=calib,
        )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("siglip2-text", "embeddinggemma2-text", "siglip2", "embeddinggemma2", "pixai-tagger"),
        default="siglip2-text",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--repo", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--quantize", choices=("none", "w8a8"), default="none")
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
    parser.add_argument("--load-quant", type=Path, default=None, help="Load binary .safetensors calibration artifact")
    parser.add_argument("--save-quant", type=Path, default=None, help="Save binary .safetensors calibration artifact")
    args = parser.parse_args()

    want_w8a8 = args.quantize == "w8a8" or args.load_quant is not None
    suffix = "-int8" if want_w8a8 else ""
    out = args.out or (root / "models" / f"{args.model}{suffix}")
    if args.model.startswith("siglip2"):
        default_repo, default_rev = SIGLIP2_REPO, SIGLIP2_REVISION
    elif args.model == "pixai-tagger":
        default_repo, default_rev = PIXAI_TAGGER_REPO, PIXAI_TAGGER_REVISION
    else:
        default_repo, default_rev = EMBEDDINGGEMMA2_REPO, EMBEDDINGGEMMA2_REVISION
    repo = args.repo or default_repo
    revision = args.revision or default_rev

    calib: CalibrationResult | None = None
    if args.load_quant is not None:
        calib = load_calibration_safetensors(args.load_quant, args.model)
    elif want_w8a8:
        calib = calibrate_w8a8(
            args.model,
            repo=repo,
            revision=revision,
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
        if args.save_quant is not None:
            save_calibration_safetensors(args.save_quant, calib)

    _pack_common(args.model, out, repo, revision, calib)


if __name__ == "__main__":
    main()
