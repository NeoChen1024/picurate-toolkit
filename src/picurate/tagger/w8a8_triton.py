"""Triton fused W8A8 INT8 linear kernel with ``torch.compile`` support and ``torch._int_mm`` fallback.

Why a custom Triton kernel instead of plain ``torch._int_mm``:

* ``torch._int_mm`` materializes a full ``(M, N)`` ``int32`` matrix in VRAM before dequantizing. For the PixAI tagger's
  ``mlp.fc1`` at ``batch_size=16`` (``M=82944, N=4736``), that intermediate buffer is 1.57 GiB of VRAM and adds a full
  write + read round trip before GELU.
* Accumulating ``int32`` in Triton registers and applying ``acc * (x_scale * w_scale) + bias`` plus optional exact GELU
  or residual addition directly in the epilogue avoids the ``int32`` VRAM allocation completely and saves the standalone
  GELU and residual-add passes.
* Registered via ``torch.library.custom_op`` with a fake implementation so ``torch.compile(dynamic=False)`` traces
  through without graph breaks while still fusing preceding ``LayerNorm`` / ``smooth_inv`` / dynamic quantization into
  one pass.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

# Fixed tile configuration avoids per-process autotune startup latency on short CLI runs.
# Tuned on SM 8.9 for ViTDetTagger shapes (M = B * 5184, K/N in {1024, 3072, 4736}):
# BM=128, BN=64, BK=128, 3 stages, 4 warps avoids register spilling and hits ~0.57/0.23/0.93/0.75 ms on B=4.
_BM, _BN, _BK, _GM, _NUM_STAGES, _NUM_WARPS = 128, 64, 128, 8, 3, 4


if _HAS_TRITON:

    @triton.jit
    def _quantize_rowwise_int8_kernel(
        x_ptr,
        smooth_ptr,
        q_ptr,
        scale_ptr,
        n_cols,
        stride_xm,
        stride_qm,
        HAS_SMOOTH: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fused smooth_inv * x + per-token symmetric INT8 quantization (1 read, 0 FP32 temporaries)."""
        row = tl.program_id(0)
        x_row = x_ptr + row * stride_xm
        q_row = q_ptr + row * stride_qm

        # Pass 1: row max(|x * smooth_inv|).
        row_max = 0.0
        for col0 in range(0, n_cols, BLOCK_K):
            cols = col0 + tl.arange(0, BLOCK_K)
            mask = cols < n_cols
            v = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_SMOOTH:
                s = tl.load(smooth_ptr + cols, mask=mask, other=1.0).to(tl.float32)
                v = v * s
            row_max = tl.maximum(row_max, tl.max(tl.abs(v), axis=0))

        scale = tl.maximum(row_max / 127.0, 1e-12)
        inv_scale = 1.0 / scale
        tl.store(scale_ptr + row, scale)

        # Pass 2: quantize and store int8.
        for col0 in range(0, n_cols, BLOCK_K):
            cols = col0 + tl.arange(0, BLOCK_K)
            mask = cols < n_cols
            v = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
            if HAS_SMOOTH:
                s = tl.load(smooth_ptr + cols, mask=mask, other=1.0).to(tl.float32)
                v = v * s
            q = tl.extra.cuda.libdevice.rint(v * inv_scale)
            q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
            tl.store(q_row + cols, q, mask=mask)

    @triton.jit
    def _w8a8_linear_kernel(
        a_ptr,
        b_ptr,
        sa_ptr,
        sb_ptr,
        bias_ptr,
        res_ptr,
        c_ptr,
        m,
        n,
        k,
        stride_am,
        stride_ak,
        stride_bn,
        stride_bk,
        stride_rm,
        stride_rn,
        stride_cm,
        stride_cn,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GM: tl.constexpr,
        EVEN_K: tl.constexpr,
        ACT_GELU: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(m, BM)
        num_pid_n = tl.cdiv(n, BN)
        num_pid_in_group = GM * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GM
        group_size_m = min(num_pid_m - first_pid_m, GM)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_k = tl.arange(0, BK)

        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        # B is stored as (N, K) row-major; load transposed as (K, N) tiles.
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

        acc = tl.zeros((BM, BN), dtype=tl.int32)
        mask_m = offs_m < m
        mask_n = offs_n < n
        for k0 in range(0, tl.cdiv(k, BK)):
            if EVEN_K:
                a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
                b = tl.load(b_ptrs, mask=mask_n[None, :], other=0)
            else:
                mask_k = (k0 * BK + offs_k) < k
                a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0)
                b = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0)
            acc = tl.dot(a, b, acc=acc, out_dtype=tl.int32)
            a_ptrs += BK * stride_ak
            b_ptrs += BK * stride_bk

        sa = tl.load(sa_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        sb = tl.load(sb_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        out = acc.to(tl.float32) * (sa[:, None] * sb[None, :]) + bias[None, :]

        if ACT_GELU:
            out = 0.5 * out * (1.0 + tl.math.erf(out * 0.7071067811865476))
        if HAS_RESIDUAL:
            res = tl.load(
                res_ptr + offs_m[:, None] * stride_rm + offs_n[None, :] * stride_rn,
                mask=mask_m[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.float32)
            out = out + res

        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, out.to(c_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@torch.library.custom_op("picurate::w8a8_triton_mm", mutates_args=())
def _w8a8_triton_mm(
    x_q: torch.Tensor,
    w_int8: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor,
    residual: torch.Tensor | None,
    act_gelu: bool,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    m, k = x_q.shape
    n = w_int8.shape[0]
    out = torch.empty((m, n), device=x_q.device, dtype=out_dtype)
    if m == 0 or n == 0:
        return out
    has_res = residual is not None
    res_tensor = residual if residual is not None else out
    even_k = (k % _BK) == 0
    grid = (triton.cdiv(m, _BM) * triton.cdiv(n, _BN),)
    _w8a8_linear_kernel[grid](
        x_q,
        w_int8,
        x_scale,
        w_scale,
        bias,
        res_tensor,
        out,
        m,
        n,
        k,
        x_q.stride(0),
        x_q.stride(1),
        w_int8.stride(0),
        w_int8.stride(1),
        res_tensor.stride(0),
        res_tensor.stride(1),
        out.stride(0),
        out.stride(1),
        BM=_BM,
        BN=_BN,
        BK=_BK,
        GM=_GM,
        EVEN_K=even_k,
        ACT_GELU=act_gelu,
        HAS_RESIDUAL=has_res,
        num_stages=_NUM_STAGES,
        num_warps=_NUM_WARPS,
    )
    return out


@_w8a8_triton_mm.register_fake
def _(
    x_q: torch.Tensor,
    w_int8: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor,
    residual: torch.Tensor | None,
    act_gelu: bool,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return x_q.new_empty((x_q.shape[0], w_int8.shape[0]), dtype=out_dtype)


def quantize_rowwise_triton(
    x_2d: torch.Tensor,
    smooth_inv: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused eager-mode Triton per-token symmetric INT8 quantization with optional ``smooth_inv``."""
    if not _HAS_TRITON or not x_2d.is_cuda:
        xf = x_2d.float()
        if smooth_inv is not None:
            xf = xf * smooth_inv
        x_scale_col = (xf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-12)
        x_q = (xf / x_scale_col).round().clamp(-127.0, 127.0).to(torch.int8)
        return x_q, x_scale_col.squeeze(-1)
    x_c = x_2d.contiguous()
    m, k = x_c.shape
    x_q = torch.empty((m, k), device=x_c.device, dtype=torch.int8)
    x_scale = torch.empty((m,), device=x_c.device, dtype=torch.float32)
    if m == 0 or k == 0:
        return x_q, x_scale
    block_k = 1024 if k <= 1024 else 2048
    has_smooth = smooth_inv is not None
    smooth_t = smooth_inv if smooth_inv is not None else x_scale
    _quantize_rowwise_int8_kernel[(m,)](
        x_c,
        smooth_t,
        x_q,
        x_scale,
        k,
        x_c.stride(0),
        x_q.stride(0),
        HAS_SMOOTH=has_smooth,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return x_q, x_scale


def _can_use_triton(x_q: torch.Tensor, w_int8: torch.Tensor) -> bool:
    if not _HAS_TRITON or not x_q.is_cuda:
        return False
    m, k = x_q.shape
    n = w_int8.shape[0]
    if m < 16 or n < 16 or k < 16:
        return False
    major, minor = torch.cuda.get_device_capability(x_q.device)
    return (major, minor) >= (7, 5)


def w8a8_int_linear(
    x_q: torch.Tensor,
    w_int8: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    act_gelu: bool = False,
    out_dtype: torch.dtype,
    use_triton: bool = True,
) -> torch.Tensor:
    """Compute ``(x_q @ w_int8.T) * (x_scale[:, None] * w_scale[None, :]) + bias`` with optional fused GELU / residual.

    ``x_q`` is ``(M, K)`` ``int8``, ``w_int8`` is ``(N, K)`` ``int8``, ``x_scale`` is ``(M,)`` ``float32``,
    ``w_scale`` and ``bias`` are ``(N,)`` ``float32``. Uses Triton on CUDA SM >= 7.5, falls back to ``torch._int_mm``
    on CUDA when Triton is disabled or unavailable, and falls back to exact float32 simulation on CPU or tiny shapes.
    """
    if use_triton and _can_use_triton(x_q, w_int8):
        res_2d = None if residual is None else residual.reshape(-1, w_int8.shape[0]).contiguous()
        return _w8a8_triton_mm(
            x_q.contiguous(),
            w_int8,
            x_scale.contiguous(),
            w_scale,
            bias,
            res_2d,
            act_gelu,
            out_dtype,
        )

    m, k = x_q.shape
    n = w_int8.shape[0]
    if x_q.is_cuda and m > 16 and k % 8 == 0 and n % 8 == 0:
        acc = torch._int_mm(x_q.contiguous(), w_int8.t()).float()
    else:
        acc = torch.mm(x_q.float(), w_int8.t().float())
    out = acc * (x_scale.unsqueeze(1) * w_scale.unsqueeze(0)) + bias.unsqueeze(0)
    if act_gelu:
        out = F.gelu(out)
    if residual is not None:
        out = out + residual.reshape(-1, n).float()
    return out.to(out_dtype)
