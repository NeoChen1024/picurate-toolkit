"""Convert an official checkpoint into the packed FP32 mmap blob read by the native engine."""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
from _common import (
    EMBEDDINGGEMMA2_REPO,
    EMBEDDINGGEMMA2_REVISION,
    SIGLIP2_REPO,
    SIGLIP2_REVISION,
)
from huggingface_hub import hf_hub_download
from safetensors import safe_open

MAGIC = b"PICRCPU1"
VERSION = 2
HEADER = struct.Struct("<8sIIQQQQQQQQ")
ALIGNMENT = 64
CHUNK_BYTES = 16 * 1024 * 1024


def _align(value: int) -> int:
    return (value + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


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


def _write_blob(
    out: Path,
    *,
    model_name: str,
    repo: str,
    revision: str,
    config: dict,
    extra: dict,
    checkpoint: Any,
    keys: list[str],
    attachments: dict[str, bytes],
) -> None:
    entries: list[dict[str, Any]] = []
    offset = 0
    for name in keys:
        view = checkpoint.get_slice(name)
        dtype = str(view.get_dtype())
        if dtype not in ("F32", "BF16"):
            raise SystemExit(f"{name}: unsupported checkpoint dtype {dtype}")
        shape = list(view.get_shape())
        elements = math.prod(shape)
        size = elements * 4
        offset = _align(offset)
        entries.append({"name": name, "shape": shape, "dtype": "f32", "offset": offset, "bytes": size})
        offset += size

    attachment_entries: list[dict[str, Any]] = []
    for name in sorted(attachments):
        offset = _align(offset)
        data = attachments[name]
        attachment_entries.append({"name": name, "offset": offset, "bytes": len(data)})
        offset += len(data)
    data_bytes = offset

    metadata = {
        "format": 1,
        "model": model_name,
        "repo": repo,
        "revision": revision,
        "config": config,
        "extra": extra,
    }
    meta_bytes = json.dumps(metadata, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode("utf-8")
    dir_bytes = json.dumps(entries, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    attachment_dir_bytes = json.dumps(attachment_entries, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    meta_offset = HEADER.size
    dir_offset = meta_offset + len(meta_bytes)
    attachment_dir_offset = dir_offset + len(dir_bytes)
    data_offset = _align(attachment_dir_offset + len(attachment_dir_bytes))
    file_size = data_offset + data_bytes

    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_name(out.name + ".tmp")
    try:
        with open(temp, "wb") as stream:
            header = HEADER.pack(
                MAGIC,
                VERSION,
                0,
                meta_offset,
                len(meta_bytes),
                dir_offset,
                len(dir_bytes),
                attachment_dir_offset,
                len(attachment_dir_bytes),
                data_offset,
                file_size,
            )
            stream.write(header)
            stream.write(meta_bytes)
            stream.write(dir_bytes)
            stream.write(attachment_dir_bytes)
            stream.write(b"\0" * (data_offset - stream.tell()))
            for entry in entries:
                target = data_offset + entry["offset"]
                if stream.tell() > target:
                    raise AssertionError(f"overlapping tensor data at {entry['name']}")
                if stream.tell() < target:
                    stream.write(b"\0" * (target - stream.tell()))
                tensor = checkpoint.get_tensor(entry["name"])
                if tensor.dtype != torch.float32:
                    tensor = tensor.to(dtype=torch.float32)
                array = np.ascontiguousarray(tensor.detach().cpu().numpy())
                if list(array.shape) != entry["shape"] or array.nbytes != entry["bytes"]:
                    raise AssertionError(f"{entry['name']}: tensor content does not match directory entry")
                view = memoryview(array).cast("B")
                for start in range(0, len(view), CHUNK_BYTES):
                    stream.write(view[start : start + CHUNK_BYTES])
            for entry in attachment_entries:
                target = data_offset + entry["offset"]
                if stream.tell() > target:
                    raise AssertionError(f"overlapping attachment data at {entry['name']}")
                if stream.tell() < target:
                    stream.write(b"\0" * (target - stream.tell()))
                view = memoryview(attachments[entry["name"]]).cast("B")
                for start in range(0, len(view), CHUNK_BYTES):
                    stream.write(view[start : start + CHUNK_BYTES])
            if stream.tell() != file_size:
                raise AssertionError(f"blob size {stream.tell()} != expected {file_size}")
        os.replace(temp, out)
    finally:
        if temp.exists():
            temp.unlink()

    print(
        f"Wrote {out} ({file_size} bytes, {len(entries)} tensors, "
        f"{len(attachment_entries)} attachments, {data_bytes} data bytes)"
    )
    print(f"repo={repo} revision={revision} model={model_name}")


def pack_siglip2_text(out: Path, repo: str = SIGLIP2_REPO, revision: str = SIGLIP2_REVISION) -> None:
    config_path = hf_hub_download(repo, "config.json", revision=revision)
    model_path = hf_hub_download(repo, "model.safetensors", revision=revision)
    tokenizer_path = hf_hub_download(repo, "tokenizer.json", revision=revision)
    with open(config_path, encoding="utf-8") as stream:
        config = _siglip2_text_config(json.load(stream))
    with safe_open(model_path, framework="pt") as checkpoint:
        keys = sorted(name for name in checkpoint.keys() if name.startswith("text_model."))
        if not keys:
            raise SystemExit(f"{model_path}: no text_model.* tensors found")
        extra = {name: float(checkpoint.get_tensor(name).reshape(-1)[0].item()) for name in ("logit_scale", "logit_bias")}
        _write_blob(
            out,
            model_name="siglip2_text",
            repo=repo,
            revision=revision,
            config=config,
            extra=extra,
            checkpoint=checkpoint,
            keys=keys,
            attachments={"tokenizer.json": Path(tokenizer_path).read_bytes()},
        )


def pack_embeddinggemma2(out: Path, repo: str = EMBEDDINGGEMMA2_REPO, revision: str = EMBEDDINGGEMMA2_REVISION) -> None:
    config_path = hf_hub_download(repo, "config.json", revision=revision)
    model_path = hf_hub_download(repo, "model.safetensors", revision=revision)
    tokenizer_path = hf_hub_download(repo, "tokenizer.json", revision=revision)
    with open(config_path, encoding="utf-8") as stream:
        raw = json.load(stream)
    config = {
        "text": _embeddinggemma2_text_config(raw),
        "vision": _embeddinggemma2_vision_config(raw),
    }
    with safe_open(model_path, framework="pt") as checkpoint:
        keys = sorted(name for name in checkpoint.keys() if name.startswith(("language_model.", "vision_tower.", "embed_vision.")))
        if not keys:
            raise SystemExit(f"{model_path}: no EmbeddingGemma 2 tensors found")
        _write_blob(
            out,
            model_name="embeddinggemma2",
            repo=repo,
            revision=revision,
            config=config,
            extra={},
            checkpoint=checkpoint,
            keys=keys,
            attachments={"tokenizer.json": Path(tokenizer_path).read_bytes()},
        )


def pack_siglip2(out: Path, repo: str = SIGLIP2_REPO, revision: str = SIGLIP2_REVISION) -> None:
    config_path = hf_hub_download(repo, "config.json", revision=revision)
    model_path = hf_hub_download(repo, "model.safetensors", revision=revision)
    tokenizer_path = hf_hub_download(repo, "tokenizer.json", revision=revision)
    with open(config_path, encoding="utf-8") as stream:
        raw = json.load(stream)
    config = {
        "text": _siglip2_text_config(raw),
        "vision": _siglip2_vision_config(raw),
    }
    with safe_open(model_path, framework="pt") as checkpoint:
        keys = sorted(name for name in checkpoint.keys() if name.startswith(("text_model.", "vision_model.")))
        if not keys:
            raise SystemExit(f"{model_path}: no SigLIP2 tensors found")
        extra = {name: float(checkpoint.get_tensor(name).reshape(-1)[0].item()) for name in ("logit_scale", "logit_bias")}
        _write_blob(
            out,
            model_name="siglip2",
            repo=repo,
            revision=revision,
            config=config,
            extra=extra,
            checkpoint=checkpoint,
            keys=keys,
            attachments={"tokenizer.json": Path(tokenizer_path).read_bytes()},
        )


def pack_embeddinggemma2_text(out: Path, repo: str = EMBEDDINGGEMMA2_REPO, revision: str = EMBEDDINGGEMMA2_REVISION) -> None:
    config_path = hf_hub_download(repo, "config.json", revision=revision)
    model_path = hf_hub_download(repo, "model.safetensors", revision=revision)
    tokenizer_path = hf_hub_download(repo, "tokenizer.json", revision=revision)
    with open(config_path, encoding="utf-8") as stream:
        config = _embeddinggemma2_text_config(json.load(stream))
    with safe_open(model_path, framework="pt") as checkpoint:
        keys = sorted(name for name in checkpoint.keys() if name.startswith("language_model."))
        if not keys:
            raise SystemExit(f"{model_path}: no language_model.* tensors found")
        _write_blob(
            out,
            model_name="embeddinggemma2_text",
            repo=repo,
            revision=revision,
            config=config,
            extra={},
            checkpoint=checkpoint,
            keys=keys,
            attachments={"tokenizer.json": Path(tokenizer_path).read_bytes()},
        )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("siglip2-text", "embeddinggemma2-text", "siglip2", "embeddinggemma2"),
        default="siglip2-text",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--repo", default=None)
    parser.add_argument("--revision", default=None)
    args = parser.parse_args()
    out = args.out or (root / "blobs" / f"{args.model}.bin")
    if args.model == "siglip2-text":
        pack_siglip2_text(out, args.repo or SIGLIP2_REPO, args.revision or SIGLIP2_REVISION)
    elif args.model == "embeddinggemma2-text":
        pack_embeddinggemma2_text(out, args.repo or EMBEDDINGGEMMA2_REPO, args.revision or EMBEDDINGGEMMA2_REVISION)
    elif args.model == "siglip2":
        pack_siglip2(out, args.repo or SIGLIP2_REPO, args.revision or SIGLIP2_REVISION)
    else:
        pack_embeddinggemma2(out, args.repo or EMBEDDINGGEMMA2_REPO, args.revision or EMBEDDINGGEMMA2_REVISION)


if __name__ == "__main__":
    main()
