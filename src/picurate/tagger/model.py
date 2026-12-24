"""The PixAI tagger network (a SAM3-style ViTDet backbone with an attention-pooling multi-label head), written for
inference only, plus its image preprocessing and checkpoint loading.

The checkpoint ships its own ``trust_remote_code`` module; this is an independent rewrite of the same architecture
restricted to what the published config uses, so no remote code runs and the model can be cast and compiled freely.
Two differences from the remote module are deliberate:

* RoPE is applied with real cos/sin tables kept in fp32 instead of a complex64 buffer. ``Module.to(torch.float16)``
  silently casts a complex buffer to a real one (dropping the imaginary part), which makes every fp16/bf16 output of
  the remote module garbage; the real form also compiles without graph breaks.
* The model is built on the meta device and the checkpoint assigned into it, skipping a pointless random init of
  486M parameters.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import PIL.Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as vF
from safetensors.torch import load_file

from .w8a8_triton import quantize_rowwise_triton, w8a8_int_linear

logger = logging.getLogger(__name__)

default_repo_id = "pixai-labs/pixai-tagger-v1.0"
# The architecture below is written against this snapshot's config; pinning it keeps a silent upstream change from
# loading weights into a network they no longer fit.
default_revision = "9fe10addf9326e292da8a85a98ea74cd91b41771"


# -- network ---------------------------------------------------------------------------------------------------------


def _axial_rope_angles(head_dim: int, side: int, scale: float, theta: float = 10000.0) -> torch.Tensor:
    """``(side*side, head_dim/2)`` rotation angles for 2D axial RoPE over a row-major ``side x side`` token grid: the
    first half of the channel pairs rotate with the column index, the second half with the row index."""
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 4, device="cpu")[: head_dim // 4].float() / head_dim))
    t = torch.arange(side * side, dtype=torch.float32, device="cpu")
    tx = (t % side) * scale
    ty = torch.div(t, side, rounding_mode="floor") * scale
    return torch.cat([torch.outer(tx, freqs), torch.outer(ty, freqs)], dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate adjacent channel pairs of ``x`` (..., L, D) by the per-token angles; computed in fp32."""
    xf = x.float().unflatten(-1, (-1, 2))
    a, b = xf[..., 0], xf[..., 1]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2).type_as(x)


class W8A8Linear(nn.Module):
    """Per-channel INT8 weight + dynamic per-token INT8 activation linear with optional SmoothQuant ``smooth_inv``.

    Uses Triton fused INT8 GEMM (dequant + bias + optional exact GELU / residual add) on CUDA SM >= 7.5 with
    ``torch._int_mm`` and CPU float32 fallbacks, and traces cleanly under ``torch.compile(dynamic=False)``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        has_smooth: bool = False,
        act_gelu: bool = False,
        use_triton: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.act_gelu = act_gelu
        self.use_triton = use_triton
        self.register_buffer("weight_int8", torch.empty((out_features, in_features), dtype=torch.int8))
        self.register_buffer("weight_scale", torch.empty(out_features, dtype=torch.float32))
        self.register_buffer("bias", torch.empty(out_features, dtype=torch.float32))
        if has_smooth:
            self.register_buffer("smooth_inv", torch.empty(in_features, dtype=torch.float32))
        else:
            self.register_buffer("smooth_inv", None)

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None) -> torch.Tensor:
        out_dtype = x.dtype
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)
        if self.use_triton and x_2d.is_cuda and not torch.compiler.is_compiling():
            # Eager CUDA fast path: fused Triton quantize avoids materializing multi-hundred-MiB FP32 temporaries.
            # Under torch.compile, the pure-PyTorch path below lets Inductor fuse quantize into LayerNorm/SDPA.
            x_q, x_scale = quantize_rowwise_triton(x_2d, self.smooth_inv)
        else:
            xf = x_2d.float()
            if self.smooth_inv is not None:
                xf = xf * self.smooth_inv
            x_scale_col = (xf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-12)
            x_q = (xf / x_scale_col).round().clamp(-127.0, 127.0).to(torch.int8)
            x_scale = x_scale_col.squeeze(-1)
        out = w8a8_int_linear(
            x_q,
            self.weight_int8,
            x_scale,
            self.weight_scale,
            self.bias,
            residual=residual,
            act_gelu=self.act_gelu,
            out_dtype=out_dtype,
            use_triton=self.use_triton,
        )
        return out.reshape(*orig_shape[:-1], self.out_features)


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        side: int,
        rope_scale: float,
        *,
        quantized: bool = False,
        qkv_smooth: bool = False,
        proj_smooth: bool = False,
        use_triton: bool = True,
    ):
        super().__init__()
        self.num_heads = num_heads
        if quantized:
            self.qkv: nn.Module = W8A8Linear(dim, dim * 3, has_smooth=qkv_smooth, use_triton=use_triton)
            self.proj: nn.Module = W8A8Linear(dim, dim, has_smooth=proj_smooth, use_triton=use_triton)
        else:
            self.qkv = nn.Linear(dim, dim * 3)
            self.proj = nn.Linear(dim, dim)
        angles = _axial_rope_angles(dim // num_heads, side, rope_scale)
        # Not in the checkpoint; kept fp32 whatever the model dtype (see ``load_model``).
        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None) -> torch.Tensor:
        B, H, W, C = x.shape
        L = H * W
        q, k, v = self.qkv(x).reshape(B, L, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        q = _apply_rope(q, self.rope_cos, self.rope_sin)
        k = _apply_rope(k, self.rope_cos, self.rope_sin)
        x = F.scaled_dot_product_attention(q, k, v)
        out_in = x.transpose(1, 2).reshape(B, H, W, C)
        if isinstance(self.proj, W8A8Linear):
            return self.proj(out_in, residual=residual)
        out = self.proj(out_in)
        return out if residual is None else residual + out


class Mlp(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden: int,
        *,
        quantized: bool = False,
        fc1_smooth: bool = False,
        fc2_smooth: bool = False,
        use_triton: bool = True,
    ):
        super().__init__()
        if quantized:
            # Fuse exact GELU directly into fc1's epilogue to avoid an extra full-hidden-size VRAM pass.
            self.fc1: nn.Module = W8A8Linear(dim, hidden, has_smooth=fc1_smooth, act_gelu=True, use_triton=use_triton)
            self.act: nn.Module = nn.Identity()
            self.fc2: nn.Module = W8A8Linear(hidden, dim, has_smooth=fc2_smooth, use_triton=use_triton)
        else:
            self.fc1 = nn.Linear(dim, hidden)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None) -> torch.Tensor:
        h = self.act(self.fc1(x))
        if isinstance(self.fc2, W8A8Linear):
            return self.fc2(h, residual=residual)
        out = self.fc2(h)
        return out if residual is None else residual + out


class Block(nn.Module):
    """Pre-norm transformer block; ``window > 0`` restricts attention to non-overlapping ``window x window`` tiles."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_hidden: int,
        grid: int,
        window: int,
        rope_pt: int,
        *,
        quantized: bool = False,
        qkv_smooth: bool = False,
        proj_smooth: bool = False,
        fc1_smooth: bool = False,
        fc2_smooth: bool = False,
        use_triton: bool = True,
    ):
        super().__init__()
        self.window = window
        side = window or grid
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.attn = Attention(
            dim,
            num_heads,
            side,
            rope_pt / side,
            quantized=quantized,
            qkv_smooth=qkv_smooth,
            proj_smooth=proj_smooth,
            use_triton=use_triton,
        )
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.mlp = Mlp(
            dim,
            mlp_hidden,
            quantized=quantized,
            fc1_smooth=fc1_smooth,
            fc2_smooth=fc2_smooth,
            use_triton=use_triton,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        if self.window:
            B, H, W, C = x.shape
            w = self.window
            x = x.view(B, H // w, w, W // w, w, C).permute(0, 1, 3, 2, 4, 5).reshape(-1, w, w, C)
            x = self.attn(x)
            x = x.view(B, H // w, W // w, w, w, C).permute(0, 1, 3, 2, 4, 5).reshape(B, H, W, C)
            x = shortcut + x
        else:
            x = self.attn(x, residual=shortcut)
        return self.mlp(self.norm2(x), residual=x)


class AttentionPool(nn.Module):
    """One learned query attending over all patch tokens."""

    def __init__(self, dim: int, num_heads: int, num_patches: int):
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.LayerNorm(dim)
        self.q = nn.Parameter(torch.empty(dim))
        self.kv = nn.Linear(dim, dim * 2)
        self.pos_embed = nn.Parameter(torch.empty(num_patches, dim))
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        x = self.norm(x) + self.pos_embed
        k, v = self.kv(x).view(B, N, 2, self.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        q = self.q.view(1, self.num_heads, 1, -1).expand(B, -1, -1, -1)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.reshape(B, D))


@dataclass(frozen=True, slots=True)
class TaggerConfig:
    img_size: int
    patch_size: int
    embed_dim: int
    depth: int
    num_heads: int
    mlp_hidden: int
    window_size: int
    global_blocks: tuple[int, ...]
    pretrain_grid: int
    rope_pt: int
    num_classes: int

    @classmethod
    def from_json(cls, cfg: dict) -> TaggerConfig:
        # Fail loudly on any switch this rewrite does not implement instead of computing something else.
        expected = {
            "use_rope": True,
            "use_interp_rope": True,
            "use_abs_pos": True,
            "tile_abs_pos": True,
            "pretrain_use_cls_token": True,
            "retain_cls_token": False,
            "rel_pos_blocks": [],
            "init_values": None,
            "ln_pre": True,
            "ln_post": False,
            "bias_patch_embed": False,
            "qkv_bias": True,
            "act_layer": "GELU",
            "norm_layer": "LayerNorm",
            "in_chans": 3,
        }
        wrong = {k: cfg.get(k) for k, v in expected.items() if cfg.get(k) != v}
        if wrong:
            raise ValueError(f"Unsupported tagger config (this implementation expects {expected}): {wrong}")
        grid = cfg["img_size"] // cfg["patch_size"]
        window = cfg["window_size"]
        if grid % window:
            raise ValueError(f"Token grid {grid} is not a multiple of the window size {window}")
        return cls(
            img_size=cfg["img_size"],
            patch_size=cfg["patch_size"],
            embed_dim=cfg["embed_dim"],
            depth=cfg["depth"],
            num_heads=cfg["num_heads"],
            mlp_hidden=int(cfg["embed_dim"] * cfg["mlp_ratio"]),
            window_size=window,
            global_blocks=tuple(cfg["global_att_blocks"]),
            pretrain_grid=cfg["pretrain_img_size"] // cfg["patch_size"],
            # The remote code passes the window size as the RoPE "pretrain" size when the config leaves it unset.
            rope_pt=cfg.get("rope_pt_size") or window,
            num_classes=cfg["num_classes"],
        )

    @classmethod
    def from_packed_json(cls, cfg: dict) -> TaggerConfig:
        grid = int(cfg["img_size"]) // int(cfg["patch_size"])
        window = int(cfg["window_size"])
        if grid % window:
            raise ValueError(f"Token grid {grid} is not a multiple of the window size {window}")
        return cls(
            img_size=int(cfg["img_size"]),
            patch_size=int(cfg["patch_size"]),
            embed_dim=int(cfg["embed_dim"]),
            depth=int(cfg["depth"]),
            num_heads=int(cfg["num_heads"]),
            mlp_hidden=int(cfg["mlp_hidden"]),
            window_size=window,
            global_blocks=tuple(int(i) for i in cfg["global_blocks"]),
            pretrain_grid=int(cfg["pretrain_grid"]),
            rope_pt=int(cfg["rope_pt"]),
            num_classes=int(cfg["num_classes"]),
        )


class ViTDetTagger(nn.Module):
    def __init__(
        self,
        cfg: TaggerConfig,
        *,
        quantized: bool = False,
        smooth_flags: dict[str, bool] | None = None,
        pre_tiled_pos_embed: bool = False,
        use_triton: bool = True,
    ):
        super().__init__()
        self.cfg = cfg
        self.quantized = quantized
        dim = cfg.embed_dim
        grid = cfg.img_size // cfg.patch_size
        self.grid = grid
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, dim, cfg.patch_size, cfg.patch_size, bias=False)
        if pre_tiled_pos_embed:
            self.pos_embed = nn.Parameter(torch.empty(1, grid, grid, dim), requires_grad=False)
            self._pre_tiled_pos = True
        else:
            self.pos_embed = nn.Parameter(torch.zeros(1, cfg.pretrain_grid**2 + 1, dim))  # + unused cls slot
            self._pre_tiled_pos = False
        self.ln_pre = nn.LayerNorm(dim, eps=1e-5)
        flags = smooth_flags or {}
        self.blocks = nn.ModuleList(
            Block(
                dim,
                cfg.num_heads,
                cfg.mlp_hidden,
                grid,
                0 if i in cfg.global_blocks else cfg.window_size,
                cfg.rope_pt,
                quantized=quantized,
                qkv_smooth=flags.get(f"blocks.{i}.attn.qkv", False),
                proj_smooth=flags.get(f"blocks.{i}.attn.proj", False),
                fc1_smooth=flags.get(f"blocks.{i}.mlp.fc1", False),
                fc2_smooth=flags.get(f"blocks.{i}.mlp.fc2", False),
                use_triton=use_triton,
            )
            for i in range(cfg.depth)
        )
        self.head_pool = AttentionPool(dim, cfg.num_heads, grid * grid)
        self.head = nn.Linear(dim, cfg.num_classes)

    def _tiled_pos_embed(self) -> torch.Tensor:
        """The pretrain-size position grid repeated (not interpolated) over the token grid, ``(1, H, W, C)``."""
        if self._pre_tiled_pos:
            return self.pos_embed
        p = self.cfg.pretrain_grid
        pos = self.pos_embed[:, 1:].reshape(1, p, p, -1)
        reps = self.grid // p + 1
        return pos.tile(1, reps, reps, 1)[:, : self.grid, : self.grid]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, 3, S, S)`` normalized images -> ``(B, num_classes)`` logits."""
        x = self.patch_embed.proj(x).permute(0, 2, 3, 1)
        x = self.ln_pre(x + self._tiled_pos_embed())
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.head_pool(x.flatten(1, 2)))


# -- preprocessing ---------------------------------------------------------------------------------------------------


class TaggerPreprocess:
    """PIL -> ``(3, S, S)`` array in ``dtype``: transparency flattened onto white, aspect-preserving resize so the long
    side is ``S``, centered on black padding, normalized to [-1, 1]. Matches the checkpoint's own image processor.
    Reuses ``picurate_native.preprocess_tagger_rgb_u8`` when installed; picklable for decoder workers."""

    def __init__(self, size: int, dtype: np.dtype):
        self.size = size
        self.dtype = dtype

    def __call__(self, img: PIL.Image.Image) -> np.ndarray:
        if img.mode != "RGB":
            rgba = img.convert("RGBA")
            canvas = PIL.Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            canvas.alpha_composite(rgba)
            img = canvas.convert("RGB")
        try:
            import picurate_native
        except ImportError:
            picurate_native = None
        if picurate_native is not None and hasattr(picurate_native, "preprocess_tagger_rgb_u8"):
            w, h = img.size
            chw_u8 = picurate_native.preprocess_tagger_rgb_u8(w, h, img.tobytes(), self.size)
            out = chw_u8.astype(np.float32)
            out *= 1.0 / 127.5
            out -= 1.0
            return out.astype(self.dtype, copy=False)
        x = vF.to_tensor(img)
        s = self.size
        h, w = x.shape[-2:]
        if h != s or w != s:
            r = min(s / h, s / w)
            nh, nw = int(h * r), int(w * r)
            x = vF.resize(x, [nh, nw])
            left, top = (s - nw) // 2, (s - nh) // 2
            x = vF.pad(x, [left, top, s - nw - left, s - nh - top], 0)
        return x.sub_(0.5).div_(0.5).numpy().astype(self.dtype, copy=False)


# -- loading ---------------------------------------------------------------------------------------------------------


@dataclass(slots=True)
class LoadedTagger:
    model: ViTDetTagger
    config: dict  # the raw config.json (or packed extra): tag names, category split, per-category thresholds
    quantized: bool = False


def is_packed_tagger_config(raw: dict[str, Any]) -> bool:
    return raw.get("format") == 1 and raw.get("model") == "pixai_tagger"


def _unpack_fp32_panel(panel: torch.Tensor, out_dim: int | None = None) -> torch.Tensor:
    """Unpack ``[out_padded/16, in_dim, 16]`` FP32 panels back to row-major ``(out_dim, in_dim)``."""
    mat = panel.permute(0, 2, 1).reshape(-1, panel.shape[1])
    if out_dim is not None:
        mat = mat[:out_dim]
    return mat.contiguous()


def _unpack_int8_panel(panel: torch.Tensor) -> torch.Tensor:
    """Unpack ``[out/16, in/4, 16, 4]`` INT8 panels back to row-major ``(out, in)`` ``int8``."""
    out_blocks, in_blocks, c_out, c_in = panel.shape
    return panel.permute(0, 2, 1, 3).reshape(out_blocks * c_out, in_blocks * c_in).contiguous()


def _load_packed_state(
    raw_tensors: dict[str, torch.Tensor], cfg: TaggerConfig, precision: str
) -> tuple[dict[str, torch.Tensor], dict[str, bool]]:
    """Convert a packed ``picurate-cpu`` PixAI tagger safetensors dict into a ``ViTDetTagger`` state dict."""
    dim = cfg.embed_dim
    grid = cfg.img_size // cfg.patch_size
    p = cfg.patch_size
    state: dict[str, torch.Tensor] = {}
    smooth_flags: dict[str, bool] = {}

    state["patch_embed.proj.weight"] = _unpack_fp32_panel(raw_tensors["patch_embed.proj.weight.fp32_packed"], dim).reshape(
        dim, 3, p, p
    )
    state["pos_embed"] = raw_tensors["pos_embed_tiled"].reshape(1, grid, grid, dim).contiguous()
    state["ln_pre.weight"] = raw_tensors["ln_pre.weight"]
    state["ln_pre.bias"] = raw_tensors["ln_pre.bias"]

    for i in range(cfg.depth):
        pref = f"blocks.{i}"
        state[f"{pref}.norm1.weight"] = raw_tensors[f"{pref}.norm1.weight"]
        state[f"{pref}.norm1.bias"] = raw_tensors[f"{pref}.norm1.bias"]
        state[f"{pref}.norm2.weight"] = raw_tensors[f"{pref}.norm2.weight"]
        state[f"{pref}.norm2.bias"] = raw_tensors[f"{pref}.norm2.bias"]

        if precision == "w8a8":
            qkv_ws = [
                _unpack_int8_panel(raw_tensors[f"{pref}.attn.{n}.weight.int8_packed"]) for n in ("q_proj", "k_proj", "v_proj")
            ]
            qkv_scales = [raw_tensors[f"{pref}.attn.{n}.weight.weight_scale"] for n in ("q_proj", "k_proj", "v_proj")]
            qkv_biases = [raw_tensors[f"{pref}.attn.{n}.bias"] for n in ("q_proj", "k_proj", "v_proj")]
            state[f"{pref}.attn.qkv.weight_int8"] = torch.cat(qkv_ws, dim=0).contiguous()
            state[f"{pref}.attn.qkv.weight_scale"] = torch.cat(qkv_scales, dim=0).contiguous()
            state[f"{pref}.attn.qkv.bias"] = torch.cat(qkv_biases, dim=0).contiguous()
            qkv_smooths = [raw_tensors.get(f"{pref}.attn.{n}.weight.smooth_inv") for n in ("q_proj", "k_proj", "v_proj")]
            if any(s is not None for s in qkv_smooths):
                if not all(s is not None and torch.equal(s, qkv_smooths[0]) for s in qkv_smooths):
                    raise ValueError(f"Mismatched smooth_inv across q/k/v in {pref}")
                smooth_flags[f"{pref}.attn.qkv"] = True
                state[f"{pref}.attn.qkv.smooth_inv"] = qkv_smooths[0]  # type: ignore[assignment]

            for mod_name in ("attn.proj", "mlp.fc1", "mlp.fc2"):
                full = f"{pref}.{mod_name}"
                state[f"{full}.weight_int8"] = _unpack_int8_panel(raw_tensors[f"{full}.weight.int8_packed"])
                state[f"{full}.weight_scale"] = raw_tensors[f"{full}.weight.weight_scale"]
                state[f"{full}.bias"] = raw_tensors[f"{full}.bias"]
                smooth = raw_tensors.get(f"{full}.weight.smooth_inv")
                if smooth is not None:
                    smooth_flags[full] = True
                    state[f"{full}.smooth_inv"] = smooth
        elif precision == "fp32":
            qkv_ws = [
                _unpack_fp32_panel(raw_tensors[f"{pref}.attn.{n}.weight.fp32_packed"], dim) for n in ("q_proj", "k_proj", "v_proj")
            ]
            qkv_biases = [raw_tensors[f"{pref}.attn.{n}.bias"] for n in ("q_proj", "k_proj", "v_proj")]
            state[f"{pref}.attn.qkv.weight"] = torch.cat(qkv_ws, dim=0).contiguous()
            state[f"{pref}.attn.qkv.bias"] = torch.cat(qkv_biases, dim=0).contiguous()
            for mod_name, out_d in (("attn.proj", dim), ("mlp.fc1", cfg.mlp_hidden), ("mlp.fc2", dim)):
                full = f"{pref}.{mod_name}"
                state[f"{full}.weight"] = _unpack_fp32_panel(raw_tensors[f"{full}.weight.fp32_packed"], out_d)
                state[f"{full}.bias"] = raw_tensors[f"{full}.bias"]
        else:
            raise ValueError(f"Unsupported packed tagger precision {precision!r}; expected 'w8a8' or 'fp32'")

    state["head_pool.norm.weight"] = raw_tensors["head_pool.norm.weight"]
    state["head_pool.norm.bias"] = raw_tensors["head_pool.norm.bias"]
    state["head_pool.q"] = raw_tensors["head_pool.q"]
    state["head_pool.pos_embed"] = raw_tensors["head_pool.pos_embed"]
    kv_w = torch.cat(
        [
            _unpack_fp32_panel(raw_tensors["head_pool.k_proj.weight.fp32_packed"], dim),
            _unpack_fp32_panel(raw_tensors["head_pool.v_proj.weight.fp32_packed"], dim),
        ],
        dim=0,
    ).contiguous()
    kv_b = torch.cat([raw_tensors["head_pool.k_proj.bias"], raw_tensors["head_pool.v_proj.bias"]], dim=0).contiguous()
    state["head_pool.kv.weight"] = kv_w
    state["head_pool.kv.bias"] = kv_b
    state["head_pool.proj.weight"] = _unpack_fp32_panel(raw_tensors["head_pool.proj.weight.fp32_packed"], dim)
    state["head_pool.proj.bias"] = raw_tensors["head_pool.proj.bias"]

    state["head.weight"] = _unpack_fp32_panel(raw_tensors["head.weight.fp32_packed"], cfg.num_classes)
    state["head.bias"] = raw_tensors["head.bias"][: cfg.num_classes].contiguous()
    return state, smooth_flags


def _effective_revision(model: str, revision: str | None) -> str | None:
    return default_revision if revision is None and model == default_repo_id else revision


def model_identity(model: str, revision: str | None = None) -> str:
    """What a tag database is bound to: ``repo@revision`` (``main`` when unpinned), or a local directory's path."""
    if os.path.isdir(model):
        return os.path.abspath(model)
    return f"{model}@{_effective_revision(model, revision) or 'main'}"


def _resolve_files(model: str, revision: str | None) -> tuple[str, str]:
    """``(config.json, model.safetensors)`` paths from a local directory or a Hub repo (downloaded/cached)."""
    if os.path.isdir(model):
        return os.path.join(model, "config.json"), os.path.join(model, "model.safetensors")
    from huggingface_hub import hf_hub_download

    revision = _effective_revision(model, revision)
    return (
        hf_hub_download(model, "config.json", revision=revision),
        hf_hub_download(model, "model.safetensors", revision=revision),
    )


def load_model(
    model: str = default_repo_id,
    *,
    revision: str | None = None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    use_triton: bool = True,
) -> LoadedTagger:
    config_path, weights_path = _resolve_files(model, revision)
    with open(config_path, encoding="utf-8") as f:
        raw_config = json.load(f)

    if is_packed_tagger_config(raw_config):
        precision = str(raw_config.get("precision", ""))
        quantized = precision == "w8a8"
        cfg = TaggerConfig.from_packed_json(raw_config["config"])
        config = raw_config["extra"]
        raw_tensors = load_file(weights_path)
        state, smooth_flags = _load_packed_state(raw_tensors, cfg, precision)
        del raw_tensors
        with torch.device("meta"):
            net = ViTDetTagger(
                cfg,
                quantized=quantized,
                smooth_flags=smooth_flags,
                pre_tiled_pos_embed=True,
                use_triton=use_triton,
            )
        net.load_state_dict(state, strict=True, assign=True)
    else:
        quantized = False
        config = raw_config
        cfg = TaggerConfig.from_json(config)
        with torch.device("meta"):
            net = ViTDetTagger(cfg)
        # The RoPE tables are computed on the CPU explicitly, so they are real tensors even under the meta context.
        net.load_state_dict(load_file(weights_path), strict=True, assign=True)

    net = net.to(device).eval()
    # Only the floating-point parameters change dtype: the RoPE tables and W8A8 INT8/scale/bias/smooth buffers stay
    # in their exact int8/fp32 dtypes.
    if dtype != torch.float32:
        for p in net.parameters():
            p.data = p.data.to(dtype)
    if len(config["tags"]) != cfg.num_classes or sum(n for _, n in config["tags_split"]) != cfg.num_classes:
        raise ValueError("Tag list / category split do not match the number of classes")
    return LoadedTagger(net, config, quantized=quantized)
