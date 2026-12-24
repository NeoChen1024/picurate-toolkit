"""Triton fused inference kernels for the PixAI ViTDet tagger (shared by FP16/BF16 and W8A8 INT8 paths).

Three fused operations eliminate the main memory-bandwidth bottlenecks while staying 100% compatible with
``torch.compile(dynamic=False, fullgraph=True)``:

* ``fp_fused_linear``: FP16/BF16 GEMM with FP32 accumulation and fused ``bias + exact GELU`` (``mlp.fc1``) or
  ``bias + residual`` (``mlp.fc2`` and global ``attn.proj``). Registered via ``torch.library.custom_op`` so
  ``torch.compile`` traces through with zero graph breaks.
* ``w8a8_int_linear`` + ``quantize_rowwise_triton``: per-channel INT8 weight + dynamic per-token INT8 activation GEMM
  with ``int32`` register accumulation and fused ``dequant + bias + optional exact GELU / residual`` epilogue, avoiding
  the large ``int32`` VRAM intermediate required by ``torch._int_mm``.
* ``qkv_split_rope``: single-pass QKV split + FP32 2D axial RoPE on ``q`` and ``k`` -> contiguous ``(B, H, L, D)``
  tensors ready for FlashAttention in eager CUDA mode (under ``torch.compile``, the pure-PyTorch path lets Inductor
  fuse QKV reshape + RoPE directly).

Fixed tile configurations avoid per-process Triton autotuning latency on fresh CLI runs.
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

# Tuned fixed tile configurations on SM 8.9 for ViTDetTagger shapes (M = B * 5184, K/N in {1024, 3072, 4736}).
# Tagger batch size is capped at <= 64 so 32-bit Triton pointer arithmetic stays well below 2^31 - 1.
_FP_BM, _FP_BN, _FP_BK, _FP_GM, _FP_STAGES, _FP_WARPS = 128, 128, 32, 8, 3, 4
_I8_BM, _I8_BN, _I8_BK, _I8_GM, _I8_STAGES, _I8_WARPS = 128, 64, 128, 8, 3, 4
_TRITON_I32_MAX = (1 << 31) - 1


def _check_triton_i32_elements(numel: int, op_name: str) -> None:
    if numel > _TRITON_I32_MAX:
        raise ValueError(f"{op_name} tensor ({numel} elements) exceeds 32-bit Triton offset limit; use batch_size <= 64")


if _HAS_TRITON:

    @triton.jit
    def _fp_linear_kernel(
        a_ptr,
        b_ptr,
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
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        mask_m = offs_m < m
        mask_n = offs_n < n
        for k0 in range(0, tl.cdiv(k, BK)):
            if EVEN_K:
                a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
                b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
            else:
                mask_k = (k0 * BK + offs_k) < k
                a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
            acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)
            a_ptrs += BK * stride_ak
            b_ptrs += BK * stride_bk

        bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        out = acc + bias[None, :]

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
        """Fused smooth_inv * x + per-token symmetric INT8 quantization (zero FP32 temporaries)."""
        row = tl.program_id(0)
        x_row = x_ptr + row * stride_xm
        q_row = q_ptr + row * stride_qm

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

    @triton.jit
    def _qkv_split_rope_kernel(
        qkv_ptr,
        cos_ptr,
        sin_ptr,
        q_ptr,
        k_ptr,
        v_ptr,
        seq_len,
        num_heads,
        stride_qkv_b,
        stride_qkv_l,
        stride_out_b,
        stride_out_h,
        stride_out_l,
        HEAD_DIM: tl.constexpr,
        HALF_D: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        """Split ``(B, L, 3 * H * D)`` into contiguous ``(B, H, L, D)`` Q, K, V while applying fp32 RoPE to Q and K."""
        bh = tl.program_id(0)
        l_blk = tl.program_id(1)
        b = bh // num_heads
        h = bh % num_heads
        c = num_heads * HEAD_DIM

        offs_l = l_blk * BLOCK_L + tl.arange(0, BLOCK_L)
        offs_i = tl.arange(0, HALF_D)
        mask_l = offs_l < seq_len

        base_in = qkv_ptr + b * stride_qkv_b + offs_l[:, None] * stride_qkv_l + h * HEAD_DIM
        even_off = 2 * offs_i[None, :]
        odd_off = even_off + 1

        cos = tl.load(cos_ptr + offs_l[:, None] * HALF_D + offs_i[None, :], mask=mask_l[:, None], other=1.0).to(tl.float32)
        sin = tl.load(sin_ptr + offs_l[:, None] * HALF_D + offs_i[None, :], mask=mask_l[:, None], other=0.0).to(tl.float32)

        out_base = b * stride_out_b + h * stride_out_h + offs_l[:, None] * stride_out_l

        qa = tl.load(base_in + even_off, mask=mask_l[:, None], other=0.0).to(tl.float32)
        qb = tl.load(base_in + odd_off, mask=mask_l[:, None], other=0.0).to(tl.float32)
        tl.store(q_ptr + out_base + even_off, (qa * cos - qb * sin).to(q_ptr.dtype.element_ty), mask=mask_l[:, None])
        tl.store(q_ptr + out_base + odd_off, (qa * sin + qb * cos).to(q_ptr.dtype.element_ty), mask=mask_l[:, None])

        ka = tl.load(base_in + c + even_off, mask=mask_l[:, None], other=0.0).to(tl.float32)
        kb = tl.load(base_in + c + odd_off, mask=mask_l[:, None], other=0.0).to(tl.float32)
        tl.store(k_ptr + out_base + even_off, (ka * cos - kb * sin).to(k_ptr.dtype.element_ty), mask=mask_l[:, None])
        tl.store(k_ptr + out_base + odd_off, (ka * sin + kb * cos).to(k_ptr.dtype.element_ty), mask=mask_l[:, None])

        va = tl.load(base_in + 2 * c + even_off, mask=mask_l[:, None], other=0.0)
        vb = tl.load(base_in + 2 * c + odd_off, mask=mask_l[:, None], other=0.0)
        tl.store(v_ptr + out_base + even_off, va, mask=mask_l[:, None])
        tl.store(v_ptr + out_base + odd_off, vb, mask=mask_l[:, None])


# -- torch.library custom ops (zero graph breaks under torch.compile) ------------------------------------------------


@torch.library.custom_op("picurate::fp_triton_mm", mutates_args=())
def _fp_triton_mm(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor,
    residual: torch.Tensor | None,
    act_gelu: bool,
) -> torch.Tensor:
    m, k = x.shape
    n = w.shape[0]
    _check_triton_i32_elements(m * max(k, n), "fp_triton_mm")
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    if m == 0 or n == 0:
        return out
    has_res = residual is not None
    res_tensor = residual if residual is not None else out
    even_k = (k % _FP_BK) == 0
    grid = (triton.cdiv(m, _FP_BM) * triton.cdiv(n, _FP_BN),)
    _fp_linear_kernel[grid](
        x,
        w,
        bias,
        res_tensor,
        out,
        m,
        n,
        k,
        x.stride(0),
        x.stride(1),
        w.stride(0),
        w.stride(1),
        res_tensor.stride(0),
        res_tensor.stride(1),
        out.stride(0),
        out.stride(1),
        BM=_FP_BM,
        BN=_FP_BN,
        BK=_FP_BK,
        GM=_FP_GM,
        EVEN_K=even_k,
        ACT_GELU=act_gelu,
        HAS_RESIDUAL=has_res,
        num_stages=_FP_STAGES,
        num_warps=_FP_WARPS,
    )
    return out


@_fp_triton_mm.register_fake
def _(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor,
    residual: torch.Tensor | None,
    act_gelu: bool,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], w.shape[0]))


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
    _check_triton_i32_elements(m * max(k, n), "w8a8_triton_mm")
    out = torch.empty((m, n), device=x_q.device, dtype=out_dtype)
    if m == 0 or n == 0:
        return out
    has_res = residual is not None
    res_tensor = residual if residual is not None else out
    even_k = (k % _I8_BK) == 0
    grid = (triton.cdiv(m, _I8_BM) * triton.cdiv(n, _I8_BN),)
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
        BM=_I8_BM,
        BN=_I8_BN,
        BK=_I8_BK,
        GM=_I8_GM,
        EVEN_K=even_k,
        ACT_GELU=act_gelu,
        HAS_RESIDUAL=has_res,
        num_stages=_I8_STAGES,
        num_warps=_I8_WARPS,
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


# -- public dispatch helpers -----------------------------------------------------------------------------------------


def _can_use_triton_gemm(a: torch.Tensor, w: torch.Tensor, min_cc: tuple[int, int] = (7, 5)) -> bool:
    if not _HAS_TRITON or not a.is_cuda:
        return False
    m, k = a.shape
    n = w.shape[0]
    if m < 16 or n < 16 or k < 16:
        return False
    major, minor = torch.cuda.get_device_capability(a.device)
    return (major, minor) >= min_cc


def fp_fused_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    residual: torch.Tensor | None = None,
    act_gelu: bool = False,
    use_triton: bool = True,
) -> torch.Tensor:
    """Floating-point linear with optional fused exact GELU or residual add.

    Uses Triton with FP32 accumulation on CUDA FP16/BF16 when fusing GELU or a residual add; falls back to
    ``F.linear`` (cuBLAS) for plain projections, FP32, or CPU.
    """
    orig_shape = x.shape
    x_2d = x.reshape(-1, weight.shape[1])
    if (
        use_triton
        and (act_gelu or residual is not None)
        and bias is not None
        and x_2d.dtype in (torch.float16, torch.bfloat16)
        and _can_use_triton_gemm(x_2d, weight, min_cc=(7, 0))
    ):
        res_2d = None if residual is None else residual.reshape(-1, weight.shape[0]).contiguous()
        out = _fp_triton_mm(x_2d.contiguous(), weight, bias, res_2d, act_gelu)
        return out.reshape(*orig_shape[:-1], weight.shape[0])

    out = F.linear(x, weight, bias)
    if act_gelu:
        out = F.gelu(out)
    if residual is not None:
        out = residual + out
    return out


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
    _check_triton_i32_elements(m * k, "quantize_rowwise_triton")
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
    """Compute ``(x_q @ w_int8.T) * (x_scale[:, None] * w_scale[None, :]) + bias`` with optional fused GELU / residual."""
    if use_triton and _can_use_triton_gemm(x_q, w_int8, min_cc=(7, 5)):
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


def _apply_rope_torch(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate adjacent channel pairs of ``x`` (..., L, D) by the per-token angles; computed in fp32."""
    xf = x.float().unflatten(-1, (-1, 2))
    a, b = xf[..., 0], xf[..., 1]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2).type_as(x)


def qkv_split_rope(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    *,
    use_triton: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split ``qkv`` ``(B, H, W, 3*C)`` into ``(B, num_heads, L, head_dim)`` Q, K, V with fp32 2D axial RoPE on Q/K.

    In eager CUDA mode, runs a single fused Triton kernel (one read of QKV, zero FP32 intermediates). Under
    ``torch.compile`` or on CPU, uses pure PyTorch so Inductor can fuse QKV reshape and RoPE directly.
    """
    b, h, w, c3 = qkv.shape
    seq_len = h * w
    head_dim = (c3 // 3) // num_heads
    half_d = head_dim // 2
    if (
        use_triton
        and _HAS_TRITON
        and qkv.is_cuda
        and not torch.compiler.is_compiling()
        and head_dim % 2 == 0
        and half_d > 0
        and (half_d & (half_d - 1)) == 0
    ):
        _check_triton_i32_elements(b * seq_len * c3, "qkv_split_rope")
        qkv_3d = qkv.reshape(b, seq_len, c3).contiguous()
        q = torch.empty((b, num_heads, seq_len, head_dim), device=qkv.device, dtype=qkv.dtype)
        k = torch.empty_like(q)
        v = torch.empty_like(q)
        block_l = 32
        grid = (b * num_heads, triton.cdiv(seq_len, block_l))
        _qkv_split_rope_kernel[grid](
            qkv_3d,
            cos,
            sin,
            q,
            k,
            v,
            seq_len,
            num_heads,
            qkv_3d.stride(0),
            qkv_3d.stride(1),
            q.stride(0),
            q.stride(1),
            q.stride(2),
            HEAD_DIM=head_dim,
            HALF_D=half_d,
            BLOCK_L=block_l,
            num_warps=4,
        )
        return q, k, v

    q, k, v = qkv.reshape(b, seq_len, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4).unbind(0)
    return _apply_rope_torch(q, cos, sin), _apply_rope_torch(k, cos, sin), v
