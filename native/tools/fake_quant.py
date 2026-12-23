"""Calibrate SmoothQuant W8A8 fake quantization and freeze per-model quant configs."""

from __future__ import annotations

import argparse
import base64
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from _common import (
    EG2_DOCUMENT_TEXT,
    EG2_LONG_TEXT,
    EG2_QUERY_TEXT,
    EG2_ZH_TEXT,
    EMBEDDINGGEMMA2_REPO,
    EMBEDDINGGEMMA2_REVISION,
    SIGLIP2_TEXTS,
    make_image,
)
from sentence_transformers import SentenceTransformer

from picurate.common.siglip_image import PATCH, load_image_tower, to_patches
from picurate.common.siglip_text import load_text_encoder

ROOT = Path(__file__).resolve().parents[1]

_QKV_RE = re.compile(r"^(?P<prefix>.+)\.self_attn\.(?P<proj>q_proj|k_proj|v_proj)(?P<linear>\.linear)?$")
_GATE_UP_RE = re.compile(r"^(?P<prefix>.+)\.mlp\.(?P<proj>gate_proj|up_proj)(?P<linear>\.linear)?$")
_EG2_OTHER_RE = re.compile(
    r"^(?:language_model\.layers\.\d+\.(?:self_attn\.o_proj|mlp\.down_proj|"
    r"ple_block\.per_layer_input_gate|ple_block\.per_layer_projection)|"
    r"vision_tower\.encoder\.layers\.\d+\.(?:self_attn\.o_proj\.linear|mlp\.down_proj\.linear)|"
    r"language_model\.ple\.per_layer_model_projection)$"
)
_SIGLIP_LAYER_RE = re.compile(r"^layers\.(\d+)\.(self_attn|mlp)\.(q_proj|k_proj|v_proj|out_proj|fc1|fc2)$")
_SIGLIP_IMAGE_LAYER_RE = re.compile(r"^blocks\.(\d+)\.(attn|mlp)\.(qkv|proj|fc1|fc2)$")


@dataclass
class LinearMember:
    module: nn.Linear
    tensor_names: list[str]


@dataclass
class Group:
    name: str
    members: list[LinearMember]
    in_dim: int
    out_dim: int
    act_max: torch.Tensor | None = None
    smooth_inv: torch.Tensor | None = None
    quantized: bool = True


def _as_module(model: Any) -> nn.Module:
    if isinstance(model, nn.Module):
        return model
    tower = getattr(model, "tower", None)
    if isinstance(tower, nn.Module):
        return tower
    raise TypeError(f"object has no nn.Module tower: {type(model)!r}")


def _module_groups(model: nn.Module, model_name: str) -> list[Group]:
    groups: dict[str, list[LinearMember]] = {}
    dims: dict[str, tuple[int, int]] = {}

    for module_name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        tensor_names: list[str] = []
        group_key: str | None = None

        if model_name == "embeddinggemma2":
            if not module_name.startswith("0.model."):
                continue
            name = module_name[len("0.model.") :]
            qkv = _QKV_RE.match(name)
            gate_up = _GATE_UP_RE.match(name)
            if qkv is not None and (name.startswith("language_model.layers.") or name.startswith("vision_tower.encoder.layers.")):
                prefix = qkv.group("prefix")
                linear = qkv.group("linear") or ""
                group_key = f"{prefix}.self_attn.qkv"
                tensor_names = [f"{prefix}.self_attn.{p}_proj{linear}.weight" for p in ("q", "k", "v")]
                # one module contributes one tensor name; peers are added through their own modules
                tensor_names = [f"{name}.weight"]
            elif gate_up is not None and (
                name.startswith("language_model.layers.") or name.startswith("vision_tower.encoder.layers.")
            ):
                prefix = gate_up.group("prefix")
                group_key = f"{prefix}.mlp.gate_up"
                tensor_names = [f"{name}.weight"]
            elif _EG2_OTHER_RE.match(name):
                group_key = name
                tensor_names = [f"{name}.weight"]
        elif model_name == "siglip2":
            if module_name == "text_tokenizer":
                continue
            # The text tower modules live under `layers.*`; image tower under `blocks.*`.
            if module_name.startswith("layers."):
                match = _SIGLIP_LAYER_RE.match(module_name)
                if match is not None:
                    index, block, proj = match.groups()
                    tensor = f"text_model.encoder.layers.{index}.{block}.{proj}.weight"
                    if proj in ("q_proj", "k_proj", "v_proj"):
                        group_key = f"text_model.encoder.layers.{index}.self_attn.qkv"
                    else:
                        group_key = tensor.removesuffix(".weight")
                    tensor_names = [tensor]
            elif module_name.startswith("blocks."):
                match = _SIGLIP_IMAGE_LAYER_RE.match(module_name)
                if match is not None:
                    index, block, proj = match.groups()
                    if block == "attn" and proj == "qkv":
                        group_key = f"vision_model.encoder.layers.{index}.self_attn.qkv"
                        tensor_names = [f"vision_model.encoder.layers.{index}.self_attn.{p}_proj.weight" for p in ("q", "k", "v")]
                    elif block == "attn" and proj == "proj":
                        group_key = f"vision_model.encoder.layers.{index}.self_attn.out_proj"
                        tensor_names = [f"{group_key}.weight"]
                    elif block == "mlp" and proj in ("fc1", "fc2"):
                        group_key = f"vision_model.encoder.layers.{index}.mlp.{proj}"
                        tensor_names = [f"{group_key}.weight"]

        if group_key is None:
            continue
        if group_key not in groups:
            groups[group_key] = []
            dims[group_key] = (module.in_features, module.out_features)
        groups[group_key].append(LinearMember(module=module, tensor_names=tensor_names))

    result: list[Group] = []
    for key in sorted(groups):
        in_dim, out_dim = dims[key]
        for member in groups[key]:
            if member.module.in_features != in_dim or member.module.out_features != out_dim:
                # SigLIP2 image `qkv` is a single 3*width module, not three separate members.
                continue
        result.append(Group(name=key, members=groups[key], in_dim=in_dim, out_dim=out_dim))
    return result


def _siglip_image_batch(image: Any, seq_len: int) -> dict[str, torch.Tensor]:
    raw, coord = to_patches(image, seq_len)
    n = raw.shape[0]
    patches = torch.zeros((1, seq_len, PATCH * PATCH * 3), dtype=torch.float32)
    coords = torch.zeros((1, seq_len, 2), dtype=torch.int64)
    valid = torch.zeros((1, seq_len), dtype=torch.bool)
    patches[0, :n].copy_(torch.from_numpy((raw.astype(np.float32) / 255.0 - 0.5) / 0.5))
    coords[0, :n].copy_(torch.from_numpy(coord.astype(np.int64)))
    valid[0, :n] = True
    return {"patches": patches, "patch_coord": coords, "patch_valid": valid}


def _build_model(model_name: str) -> tuple[nn.Module, Callable[[], None], Callable[[], dict[str, np.ndarray]]]:
    if model_name == "embeddinggemma2":
        eg2 = SentenceTransformer(
            EMBEDDINGGEMMA2_REPO,
            revision=EMBEDDINGGEMMA2_REVISION,
            device="cpu",
            model_kwargs={"dtype": torch.float32},
            config_kwargs={"audio_config": None},
            processor_kwargs={"revision": EMBEDDINGGEMMA2_REVISION},
        )
        landscape = make_image("landscape_320x240")
        portrait = make_image("portrait_180x320")
        texts = [EG2_QUERY_TEXT, EG2_DOCUMENT_TEXT, EG2_ZH_TEXT]

        def calibrate() -> None:
            for text in texts:
                eg2.encode([text], normalize_embeddings=True, convert_to_numpy=True, batch_size=1)
            eg2.encode(
                [{"image": landscape}],
                processing_kwargs={"image": {"max_soft_tokens": 70}},
                normalize_embeddings=True,
                convert_to_numpy=True,
                batch_size=1,
            )
            eg2.encode(
                [{"image": portrait}],
                processing_kwargs={"image": {"max_soft_tokens": 280}},
                normalize_embeddings=True,
                convert_to_numpy=True,
                batch_size=1,
            )

        def evaluate() -> dict[str, np.ndarray]:
            out: dict[str, np.ndarray] = {}
            for label, text in [
                ("query", EG2_QUERY_TEXT),
                ("long", EG2_LONG_TEXT),
                ("zh", EG2_ZH_TEXT),
            ]:
                out[f"text_{label}"] = np.asarray(
                    eg2.encode([text], normalize_embeddings=True, convert_to_numpy=True, batch_size=1)
                )
            for label, image, budget in [
                ("image70", landscape, 70),
                ("image280", portrait, 280),
            ]:
                out[label] = np.asarray(
                    eg2.encode(
                        [{"image": image}],
                        processing_kwargs={"image": {"max_soft_tokens": budget}},
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        batch_size=1,
                    )
                )
            return out

        return _as_module(eg2), calibrate, evaluate

    if model_name == "siglip2":
        text_encoder = load_text_encoder(device="cpu", dtype=torch.float32)
        image_tower = load_image_tower(device="cpu", dtype=torch.float32, attention="sdpa")
        landscape = make_image("landscape_320x240")
        portrait = make_image("portrait_180x320")

        class Siglip2Wrapper(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.text_encoder = text_encoder
                self.image_tower = image_tower

        wrapper = Siglip2Wrapper()

        # Expose the two towers under the names expected by `_module_groups` without changing
        # the actual module hierarchy: `text_encoder` is a dataclass wrapper and `image_tower` is
        # an ImageTower. We map module paths below by walking each tower separately.
        def calibrate() -> None:
            text_encoder.encode(list(SIGLIP2_TEXTS))
            image_tower(_siglip_image_batch(landscape, 256))
            image_tower(_siglip_image_batch(portrait, 256))

        def evaluate() -> dict[str, np.ndarray]:
            out: dict[str, np.ndarray] = {}
            out["text"] = np.asarray(text_encoder.encode(list(SIGLIP2_TEXTS)))
            out["image256"] = np.asarray(image_tower(_siglip_image_batch(landscape, 256)))
            out["image1024"] = np.asarray(image_tower(_siglip_image_batch(landscape, 1024)))
            return out

        return wrapper, calibrate, evaluate

    raise ValueError(model_name)


def _groups_for_model(model_name: str, wrapper: nn.Module) -> tuple[list[Group], list[nn.Module]]:
    """Build groups across one or both towers while keeping tensor-name mapping."""
    if model_name == "embeddinggemma2":
        return _module_groups(wrapper, "embeddinggemma2"), [wrapper]
    # SigLIP2 text and image towers need separate module-name mappings, then merge.
    text = wrapper.text_encoder.tower
    image = wrapper.image_tower
    groups = _module_groups(text, "siglip2")
    # Rewrite group/member tensor names for text tower mapping already uses `layers.*`.
    image_groups = _module_groups(image, "siglip2")
    # The image tower module names are `blocks.*`, so `_module_groups` maps them correctly.
    groups.extend(image_groups)
    return groups, [text, image]


def _hook_modules(groups: list[Group], fn: Callable[[Group, nn.Linear, torch.Tensor], None]) -> list[Any]:
    handles: list[Any] = []
    for group in groups:
        for member in group.members:

            def hook(_module: nn.Module, args: tuple[Any, ...], g: Group = group) -> None:
                if not args:
                    return
                x = args[0]
                if isinstance(x, torch.Tensor):
                    fn(g, _module, x)

            handles.append(member.module.register_forward_pre_hook(hook))
    return handles


def _calibrate(
    groups: list[Group],
    run: Callable[[], None],
) -> None:
    def observe(group: Group, _module: nn.Module, x: torch.Tensor) -> None:
        flat = x.detach().float().reshape(-1, x.shape[-1])
        amax = flat.abs().amax(dim=0).cpu()
        if group.act_max is None:
            group.act_max = amax
        else:
            group.act_max = torch.maximum(group.act_max, amax)

    handles = _hook_modules(groups, observe)
    try:
        run()
    finally:
        for handle in handles:
            handle.remove()


def _compute_smoothing(groups: list[Group], alpha: float) -> None:
    for group in groups:
        if group.act_max is None:
            group.smooth_inv = torch.ones(group.in_dim, dtype=torch.float32)
            continue
        act_max = group.act_max.float().clamp_min(1e-8)
        weight_max = None
        for member in group.members:
            wmax = member.module.weight.detach().float().abs().amax(dim=0).cpu()
            weight_max = wmax if weight_max is None else torch.maximum(weight_max, wmax)
        assert weight_max is not None
        weight_max = weight_max.clamp_min(1e-8)
        smooth = (act_max.pow(alpha) / weight_max.pow(1.0 - alpha)).clamp_min(1e-8)
        # Keep both activation and weight scaling near unity while preserving relative channel scales.
        smooth = smooth / torch.exp(torch.log(smooth).mean())
        smooth = smooth.clamp(1e-3, 1e3)
        group.smooth_inv = (1.0 / smooth).float()


def _install_fake_quant(groups: list[Group]) -> None:
    for group in groups:
        if not group.quantized:
            continue
        assert group.smooth_inv is not None
        smooth_inv = group.smooth_inv
        for member in group.members:
            module = member.module
            orig_weight = module.weight.detach().float()
            orig_bias = module.bias.detach().float() if module.bias is not None else None
            # `smooth_inv = 1 / s`; activations are multiplied by `smooth_inv` and weights by `s`.
            w_scaled = orig_weight / smooth_inv
            scale_w = w_scaled.abs().amax(dim=1).clamp_min(1e-8) / 127.0
            q_w = torch.clamp(torch.round(w_scaled / scale_w[:, None]), -127, 127).float()
            module.weight = nn.Parameter(q_w, requires_grad=False)
            module.bias = None
            state: dict[str, torch.Tensor | None] = {"scale_a": None}

            def pre_hook(
                _module: nn.Module,
                args: tuple[Any, ...],
                *,
                si: torch.Tensor = smooth_inv,
                st: dict[str, torch.Tensor | None] = state,
            ) -> tuple[Any, ...]:
                x = args[0]
                x_scaled = x * si.to(dtype=x.dtype, device=x.device)
                max_abs = x_scaled.abs().amax(dim=-1, keepdim=True)
                scale_a = (max_abs / 127.0).clamp_min(1e-12)
                q_x = torch.clamp(torch.round(x_scaled / scale_a), -127, 127)
                st["scale_a"] = scale_a
                return (q_x,) + args[1:]

            def post_hook(
                _module: nn.Module,
                _args: tuple[Any, ...],
                output: torch.Tensor,
                *,
                st: dict[str, torch.Tensor | None] = state,
                sw: torch.Tensor = scale_w,
                ob: torch.Tensor | None = orig_bias,
            ) -> torch.Tensor:
                scale_a = st["scale_a"]
                assert scale_a is not None
                y = output * (scale_a * sw.to(dtype=output.dtype, device=output.device))
                if ob is not None:
                    y = y + ob.to(dtype=y.dtype, device=y.device)
                return y

            module.register_forward_pre_hook(pre_hook)
            module.register_forward_hook(post_hook)
            # Stash original references for cleanup; the script runs one quantized evaluation.
            module._fq_orig_weight = orig_weight  # type: ignore[attr-defined]
            module._fq_orig_bias = orig_bias  # type: ignore[attr-defined]


def _cosine_summary(reference: dict[str, np.ndarray], candidate: dict[str, np.ndarray]) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    cosines: list[float] = []
    for key in reference:
        if key not in candidate:
            continue
        a = np.asarray(reference[key], dtype=np.float64).reshape(reference[key].shape[0], -1)
        b = np.asarray(candidate[key], dtype=np.float64).reshape(candidate[key].shape[0], -1)
        denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        values = (a * b).sum(axis=1) / np.maximum(denom, 1e-30)
        rows[key] = {
            "shape": list(reference[key].shape),
            "min_cosine": float(values.min()),
            "mean_cosine": float(values.mean()),
        }
        cosines.extend(values.tolist())
    return {
        "cases": rows,
        "min_cosine": float(min(cosines)) if cosines else None,
        "mean_cosine": float(sum(cosines) / len(cosines)) if cosines else None,
    }


def _serialize(model_name: str, groups: list[Group], alpha: float, report: dict[str, Any]) -> dict[str, Any]:
    return {
        "format": 1,
        "model": model_name,
        "scheme": "w8a8_smooth_vnni",
        "alpha": alpha,
        "verification": report,
        "groups": [
            {
                "name": group.name,
                "tensors": [name for member in group.members for name in member.tensor_names],
                "quantized": bool(group.quantized),
                "smooth_inv_f32_b64": (
                    base64.b64encode(np.asarray(group.smooth_inv, dtype="<f4").tobytes()).decode("ascii")
                    if group.smooth_inv is not None
                    else None
                ),
            }
            for group in groups
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("embeddinggemma2", "siglip2"), required=True)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()
    torch.set_grad_enabled(False)

    wrapper, calibrate, evaluate = _build_model(args.model)
    groups, modules = _groups_for_model(args.model, wrapper)
    print(f"{args.model}: {len(groups)} projection groups across {len(modules)} tower(s)", flush=True)

    reference = evaluate() if not args.no_verify else {}
    _calibrate(groups, calibrate)
    _compute_smoothing(groups, args.alpha)
    report: dict[str, Any] = {}
    if not args.no_verify:
        _install_fake_quant(groups)
        candidate = evaluate()
        report = _cosine_summary(reference, candidate)
        print(
            f"fake-quant vs FP32: min_cosine={report['min_cosine']:.6f} " f"mean_cosine={report['mean_cosine']:.6f}",
            flush=True,
        )
        for name, row in report["cases"].items():
            print(f"  {name:16} min={row['min_cosine']:.6f} mean={row['mean_cosine']:.6f}", flush=True)

    out = args.out or (ROOT / "quant" / f"{args.model}.w8a8.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(_serialize(args.model, groups, args.alpha, report), separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
