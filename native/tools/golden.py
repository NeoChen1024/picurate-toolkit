"""Dump reproducible FP32 CPU golden tensors for the two reference models.

EmbeddingGemma 2 uses the released EmbeddingGemma 2 inference stack (Transformers + SentenceTransformers).
SigLIP2 NaFlex uses the repository's Python towers, which follow Google's bilinear official implementation.
Outputs are local, untracked fixtures under ``native/golden``; every array's shape, dtype and digest is recorded in
each manifest.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from _common import (
    EG2_DOCUMENT_TEXT,
    EG2_QUERY_TEXT,
    EG2_SLIDING_WINDOW_TEXT,
    EG2_ZH_TEXT,
    EMBEDDINGGEMMA2_REPO,
    EMBEDDINGGEMMA2_REVISION,
    SIGLIP2_REPO,
    SIGLIP2_REVISION,
    SIGLIP2_TEXTS,
    host_info,
    make_audio,
    make_image,
    package_versions,
    save_sample,
)


def _tensor_numpy(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy().copy()


def _store_hook(store: dict[str, np.ndarray], name: str):
    """Record a tensor output without replacing the module's output."""

    def hook(_module, _args, output):
        if not isinstance(output, torch.Tensor):
            raise TypeError(f"hook {name!r} expected a tensor, got {type(output).__name__}")
        store[name] = _tensor_numpy(output)

    return hook


def _eg2_manifest(samples: list[dict], threads: int) -> dict:
    return {
        "format": 1,
        "model": "embeddinggemma2",
        "repo": EMBEDDINGGEMMA2_REPO,
        "revision": EMBEDDINGGEMMA2_REVISION,
        "reference": "released EmbeddingGemma 2 implementation (Transformers + SentenceTransformers)",
        "python": sys.version.split()[0],
        "packages": package_versions(),
        "host": host_info(),
        "device": "cpu",
        "dtype": "float32",
        "threads": threads,
        "samples": samples,
    }


def dump_embeddinggemma2(out_dir: Path, threads: int) -> Path:
    from sentence_transformers import SentenceTransformer

    model_dir = out_dir / "embeddinggemma2"
    samples = []
    landscape = make_image("landscape_320x240")
    portrait = make_image("portrait_180x320")
    chirp_2s = make_audio("chirp_2s")
    chord_1s = make_audio("chord_1s")
    cases = [
        {
            "name": "text_raw",
            "inputs": ["king"],
            "manifest": {"inputs": ["king"]},
        },
        {
            "name": "text_query",
            "inputs": [EG2_QUERY_TEXT],
            "prompt_name": "query",
            "manifest": {"inputs": [EG2_QUERY_TEXT], "prompt_name": "query"},
        },
        {
            "name": "text_document",
            "inputs": [EG2_DOCUMENT_TEXT],
            "prompt_name": "document",
            "manifest": {"inputs": [EG2_DOCUMENT_TEXT], "prompt_name": "document"},
        },
        {
            "name": "text_zh",
            "inputs": [EG2_ZH_TEXT],
            "manifest": {"inputs": [EG2_ZH_TEXT]},
        },
        {
            "name": "text_sliding_window",
            "inputs": [EG2_SLIDING_WINDOW_TEXT],
            "manifest": {"inputs": [EG2_SLIDING_WINDOW_TEXT]},
        },
        {
            "name": "text_batch",
            "inputs": ["king", EG2_QUERY_TEXT],
            "manifest": {"inputs": ["king", EG2_QUERY_TEXT]},
        },
        {
            "name": "image_landscape_280",
            "inputs": [{"image": landscape}],
            "manifest": {"image": "landscape_320x240", "max_soft_tokens": 280},
        },
        {
            "name": "interleaved_two_70",
            "inputs": [{"text": "Compare <|image|> with <|image|> in the test.", "image": [landscape, portrait]}],
            "processing_kwargs": {"image": {"max_soft_tokens": 70}},
            "manifest": {
                "text": "Compare <|image|> with <|image|> in the test.",
                "images": ["landscape_320x240", "portrait_180x320"],
                "max_soft_tokens": 70,
            },
        },
        {
            "name": "audio_chirp_2s",
            "inputs": [{"audio": chirp_2s}],
            "manifest": {"audio": "chirp_2s"},
        },
        {
            "name": "audio_batch_padded",
            "inputs": [{"audio": chirp_2s}, {"audio": chord_1s}],
            "manifest": {"audios": ["chirp_2s", "chord_1s"]},
        },
        {
            "name": "interleaved_image_audio",
            "inputs": [
                {
                    "text": "Compare <|image|> with <|audio|> in the test.",
                    "image": [landscape],
                    "audio": [chord_1s],
                }
            ],
            "processing_kwargs": {"image": {"max_soft_tokens": 70}},
            "manifest": {
                "text": "Compare <|image|> with <|audio|> in the test.",
                "images": ["landscape_320x240"],
                "audios": ["chord_1s"],
                "max_soft_tokens": 70,
            },
        },
    ]

    print("Loading EmbeddingGemma 2 (official reference, CPU FP32)...", flush=True)
    model = SentenceTransformer(
        EMBEDDINGGEMMA2_REPO,
        revision=EMBEDDINGGEMMA2_REVISION,
        device="cpu",
        model_kwargs={"dtype": torch.float32},
        processor_kwargs={"revision": EMBEDDINGGEMMA2_REVISION},
    )
    transformer = cast(Any, model[0])
    gemma = transformer.model

    for case in cases:
        prompt = case.get("prompt") if "prompt" in case else None
        if case.get("prompt_name"):
            prompt = model.prompts[case["prompt_name"]]
        features = transformer.preprocess(case["inputs"], prompt=prompt, processing_kwargs=case.get("processing_kwargs"))
        model_kwargs = {
            key: features[key]
            for key in (
                "input_ids",
                "attention_mask",
                "pixel_values",
                "image_position_ids",
                "input_features",
                "input_features_mask",
            )
            if key in features
        }
        arrays: dict[str, np.ndarray] = {}
        for key, value in model_kwargs.items():
            arrays[key] = _tensor_numpy(value)
        has_image = "pixel_values" in model_kwargs
        has_audio = "input_features" in model_kwargs

        captures: dict[str, np.ndarray] = {}
        handles = []
        try:
            handles.append(gemma.language_model.embed_tokens.register_forward_hook(_store_hook(captures, "text_embeddings_scaled")))
            handles.append(gemma.language_model.ple.register_forward_hook(_store_hook(captures, "text_ple")))
            handles.append(gemma.language_model.norm.register_forward_hook(_store_hook(captures, "text_final_norm")))
            handles.append(gemma.language_model.embedding_projection.register_forward_hook(_store_hook(captures, "text_projected")))
            for i, layer in enumerate(gemma.language_model.layers):
                handles.append(layer.register_forward_hook(_store_hook(captures, f"text_layer_{i:02d}")))
            if has_image:
                handles.append(
                    gemma.vision_tower.patch_embedder.register_forward_hook(_store_hook(captures, "vision_patch_embedding"))
                )
                for i, layer in enumerate(gemma.vision_tower.encoder.layers):
                    handles.append(layer.register_forward_hook(_store_hook(captures, f"vision_layer_{i:02d}")))

                def store_vision_output(_module, _args, output):
                    captures["vision_pooled_tokens"] = _tensor_numpy(output.last_hidden_state)

                handles.append(gemma.vision_tower.register_forward_hook(store_vision_output))
                handles.append(gemma.embed_vision.register_forward_hook(_store_hook(captures, "vision_soft_tokens")))
            if has_audio:

                def store_audio_sscp(_module, _args, output):
                    captures["audio_subsample"] = _tensor_numpy(output[0])
                    captures["audio_output_mask"] = _tensor_numpy(output[1])

                handles.append(gemma.audio_tower.subsample_conv_projection.register_forward_hook(store_audio_sscp))
                for i, layer in enumerate(gemma.audio_tower.layers):
                    handles.append(layer.register_forward_hook(_store_hook(captures, f"audio_layer_{i:02d}")))
                handles.append(gemma.audio_tower.output_proj.register_forward_hook(_store_hook(captures, "audio_output_proj")))
                handles.append(gemma.embed_audio.register_forward_hook(_store_hook(captures, "audio_projected_all")))
            with torch.no_grad():
                output = gemma(**model_kwargs)
        finally:
            for handle in handles:
                handle.remove()

        if has_audio and "audio_projected_all" in captures and "audio_output_mask" in captures:
            mask_bool = captures["audio_output_mask"].astype(bool)
            captures["audio_soft_tokens"] = captures["audio_projected_all"][mask_bool]
            arrays["audio_num_soft_tokens"] = mask_bool.sum(axis=-1).astype(np.int64)

        projected = output.last_hidden_state.float()
        attention_mask = model_kwargs["attention_mask"].to(projected.device, torch.float32)
        counts = attention_mask.sum(-1, keepdim=True).clamp_min(1e-9)
        final_raw = (projected * attention_mask.unsqueeze(-1)).sum(1) / counts
        final_normalized = final_raw / final_raw.norm(p=2, dim=-1, keepdim=True)
        arrays["projected_tokens"] = _tensor_numpy(projected)
        arrays["final_raw"] = _tensor_numpy(final_raw)
        arrays["final_normalized"] = _tensor_numpy(final_normalized)
        arrays.update(captures)

        if has_image:
            positions = arrays["image_position_ids"]
            valid = (positions != -1).all(axis=-1)
            spatial = []
            for i in range(positions.shape[0]):
                real = positions[i][valid[i]]
                if len(real):
                    spatial.append([int(real[:, 1].max()) + 1, int(real[:, 0].max()) + 1])
                else:
                    spatial.append([0, 0])
            arrays["image_valid"] = valid
            arrays["image_spatial_shapes"] = np.asarray(spatial, dtype=np.int64)
            arrays["image_num_soft_tokens"] = (valid.sum(axis=-1) // 9).astype(np.int64)

        path = model_dir / "samples" / f"{case['name']}.npz"
        array_meta = save_sample(path, arrays)
        sample_meta = {
            "name": case["name"],
            "manifest": case["manifest"],
            "prompt": prompt,
            "processing_kwargs": case.get("processing_kwargs"),
            "file": str(path.relative_to(out_dir)),
            "shapes": {
                key: arrays[key].shape
                for key in (
                    "input_ids",
                    "attention_mask",
                    "pixel_values",
                    "image_position_ids",
                    "input_features",
                    "input_features_mask",
                )
                if key in arrays
            },
            "final_normalized_l2": final_normalized.norm(dim=-1).tolist(),
            "arrays": array_meta,
        }
        if "image_num_soft_tokens" in arrays:
            sample_meta["image_num_soft_tokens"] = arrays["image_num_soft_tokens"].tolist()
            sample_meta["image_spatial_shapes"] = arrays["image_spatial_shapes"].tolist()
        if "audio_num_soft_tokens" in arrays:
            sample_meta["audio_num_soft_tokens"] = arrays["audio_num_soft_tokens"].tolist()
        samples.append(sample_meta)
        print(
            f"  {case['name']}: input_ids={tuple(arrays['input_ids'].shape)} "
            f"img_soft={sample_meta.get('image_num_soft_tokens')} "
            f"aud_soft={sample_meta.get('audio_num_soft_tokens')} layers={len(captures)}",
            flush=True,
        )

    manifest = _eg2_manifest(samples, threads)
    manifest_path = model_dir / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest_path


def _siglip2_manifest(samples: list[dict], threads: int, extra: dict) -> dict:
    return {
        "format": 1,
        "model": "siglip2",
        "repo": SIGLIP2_REPO,
        "revision": SIGLIP2_REVISION,
        "reference": "repository SigLIP2 towers (Google official bilinear implementation)",
        "python": sys.version.split()[0],
        "packages": package_versions(),
        "host": host_info(),
        "device": "cpu",
        "dtype": "float32",
        "threads": threads,
        "extra": extra,
        "samples": samples,
    }


def dump_siglip2(out_dir: Path, threads: int) -> Path:
    from picurate.common.siglip_image import DEFAULT_SEQ_LEN, PATCH, image_size_for_seq, load_image_tower, to_patches
    from picurate.common.siglip_text import load_text_encoder

    model_dir = out_dir / "siglip2"
    samples = []

    print("Loading SigLIP2 reference towers (CPU FP32, sdpa)...", flush=True)
    text_encoder = cast(Any, load_text_encoder(device="cpu", dtype=torch.float32))
    image_tower = cast(Any, load_image_tower(device="cpu", dtype=torch.float32, attention="sdpa"))

    # Text batch: fixed 64 positions, no attention mask in the reference path.
    token_ids = np.asarray(_tensor_numpy(text_encoder.tokenizer(SIGLIP2_TEXTS)), dtype=np.int64)
    text_arrays: dict[str, np.ndarray] = {"token_ids": token_ids}
    text_captures: dict[str, np.ndarray] = {}
    text_handles = []
    try:
        text_handles.append(
            text_encoder.tower.layers[0].register_forward_pre_hook(
                lambda _m, args: text_captures.__setitem__("text_initial_embedding", _tensor_numpy(args[0]))
            )
        )
        for i, layer in enumerate(text_encoder.tower.layers):
            text_handles.append(layer.register_forward_hook(_store_hook(text_captures, f"text_layer_{i:02d}")))
        text_handles.append(
            text_encoder.tower.final_layer_norm.register_forward_hook(_store_hook(text_captures, "text_final_norm"))
        )
        with torch.no_grad():
            text_raw = text_encoder.tower(torch.from_numpy(token_ids))
    finally:
        for handle in text_handles:
            handle.remove()
    text_final = text_raw.detach().float().cpu().numpy().copy()
    text_arrays.update(text_captures)
    text_arrays["final_raw"] = text_final
    text_arrays["final_normalized"] = text_final / np.linalg.norm(text_final, axis=1, keepdims=True)
    text_path = model_dir / "samples" / "texts.npz"
    text_meta = {
        "name": "texts",
        "inputs": SIGLIP2_TEXTS,
        "file": str(text_path.relative_to(out_dir)),
        "shapes": {"token_ids": token_ids.shape},
        "final_normalized_l2": np.linalg.norm(text_arrays["final_normalized"], axis=1).tolist(),
        "arrays": save_sample(text_path, text_arrays),
    }
    samples.append(text_meta)
    print(f"  texts: token_ids={tuple(token_ids.shape)} layers={len(text_captures)}", flush=True)

    image_cases = [
        {"name": "image_landscape_1024", "images": ["landscape_320x240"], "seq_len": 1024},
        {"name": "image_batch_256", "images": ["landscape_320x240", "portrait_180x320"], "seq_len": 256},
    ]
    for case in image_cases:
        imgs = [make_image(name) for name in case["images"]]
        seq_len = case["seq_len"]
        count = len(imgs)
        patches = torch.zeros((count, seq_len, PATCH * PATCH * 3), dtype=torch.float32)
        coords = torch.zeros((count, seq_len, 2), dtype=torch.int64)
        valid = torch.zeros((count, seq_len), dtype=torch.bool)
        raw_patches = []
        raw_coords = []
        offsets = [0]
        spatial_shapes = []
        for i, img in enumerate(imgs):
            raw, coord = to_patches(img, seq_len)
            n = raw.shape[0]
            patches[i, :n].copy_(torch.from_numpy((raw.astype(np.float32) / 255.0 - 0.5) / 0.5))
            coords[i, :n].copy_(torch.from_numpy(coord.astype(np.int64)))
            valid[i, :n] = True
            raw_patches.append(raw)
            raw_coords.append(coord.astype(np.int32))
            offsets.append(offsets[-1] + n)
            rows = int(coord[:, 0].max()) + 1 if n else 0
            cols = int(coord[:, 1].max()) + 1 if n else 0
            h, w = image_size_for_seq(img.height, img.width, seq_len)
            if (rows, cols) != (h // PATCH, w // PATCH):
                raise AssertionError(f"unexpected patch grid for {img.size}: {(rows, cols)} vs {(h // PATCH, w // PATCH)}")
            spatial_shapes.append([rows, cols])

        image_arrays: dict[str, np.ndarray] = {
            "patches": _tensor_numpy(patches),
            "patch_coord": _tensor_numpy(coords),
            "patch_valid": _tensor_numpy(valid),
            "raw_patches": np.concatenate(raw_patches, axis=0),
            "raw_coords": np.concatenate(raw_coords, axis=0),
            "image_offsets": np.asarray(offsets, dtype=np.int64),
            "spatial_shapes": np.asarray(spatial_shapes, dtype=np.int64),
        }
        image_captures: dict[str, np.ndarray] = {}
        image_handles = []
        try:
            image_handles.append(image_tower.embeds.register_forward_hook(_store_hook(image_captures, "image_patch_embedding")))
            for i, block in enumerate(image_tower.blocks):
                image_handles.append(block.register_forward_hook(_store_hook(image_captures, f"image_layer_{i:02d}")))
            image_handles.append(image_tower.norm.register_forward_hook(_store_hook(image_captures, "image_final_norm")))
            image_handles.append(image_tower.attn_pool.register_forward_hook(_store_hook(image_captures, "image_pool_projection")))
            with torch.no_grad():
                image_raw = image_tower({"patches": patches, "patch_coord": coords, "patch_valid": valid})
        finally:
            for handle in image_handles:
                handle.remove()
        image_final = image_raw.detach().float().cpu().numpy().copy()
        image_arrays.update(image_captures)
        image_arrays["final_raw"] = image_final
        image_arrays["final_normalized"] = image_final / np.linalg.norm(image_final, axis=1, keepdims=True)
        image_path = model_dir / "samples" / f"{case['name']}.npz"
        image_meta = {
            "name": case["name"],
            "manifest": {"images": case["images"], "seq_len": seq_len},
            "file": str(image_path.relative_to(out_dir)),
            "shapes": {"patches": tuple(patches.shape), "raw_patches": image_arrays["raw_patches"].shape},
            "spatial_shapes": spatial_shapes,
            "image_offsets": offsets,
            "final_normalized_l2": np.linalg.norm(image_arrays["final_normalized"], axis=1).tolist(),
            "arrays": save_sample(image_path, image_arrays),
        }
        samples.append(image_meta)
        print(
            f"  {case['name']}: patches={image_arrays['raw_patches'].shape[0]} "
            f"grids={spatial_shapes} layers={len(image_captures)}",
            flush=True,
        )

    manifest = _siglip2_manifest(
        samples,
        threads,
        {
            "siglip2_text_attention_mask": False,
            "siglip2_image_attention": "sdpa",
            "pixel_reference": "picurate.common.siglip_image.to_patches (matches Siglip2ImageProcessorPil)",
            "logit_scale": text_encoder.logit_scale,
            "logit_bias": text_encoder.logit_bias,
        },
    )
    manifest_path = model_dir / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("all", "embeddinggemma2", "siglip2"), default="all")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "golden")
    parser.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: leave PyTorch default)")
    args = parser.parse_args()
    if args.threads is not None:
        if args.threads < 1:
            parser.error("--threads must be positive")
        torch.set_num_threads(args.threads)
    threads = torch.get_num_threads()
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.model in ("all", "embeddinggemma2"):
        path = dump_embeddinggemma2(out_dir, threads)
        print(f"Wrote {path}")
    if args.model in ("all", "siglip2"):
        path = dump_siglip2(out_dir, threads)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
