"""Exact pairwise Euclidean distances between embeddings, in blocks, on CPU or GPU.

On CUDA with Triton available, embeddings stay in fp16 and distances use the direct-difference Triton kernel in
:mod:`.l2_triton` (fp32 math, no cancellation). On CPU with ``picurate_native`` installed, embeddings stay in fp16 (or
fp32 if supplied as fp32) and distances use the ``F16C`` + AVX2/AVX512 direct-difference SIMD kernel without importing
PyTorch. Otherwise PyTorch's ``torch.cdist`` is used as a fallback.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Iterator
from typing import Any

import numpy as np

default_euclidean_distance_threshold = 0.1  # same images will have distance 0.0 to 1 depending on encoding model, adjust as needed

# Upper bound on the size of one (query_block, N) fp32 distance block. Keeps peak VRAM predictable on small GPUs.
default_distance_block_bytes = 256 * 2**20


def _load_native_module() -> Any | None:
    try:
        import picurate_native

        return picurate_native
    except ImportError:
        return None


def _triton_usable(device_str: str) -> bool:
    return device_str.startswith("cuda") and importlib.util.find_spec("triton") is not None


class _CpuDistanceArray(np.ndarray):
    """Zero-copy ``np.ndarray`` view exposing ``.cpu()`` and ``.numpy()`` so CPU callers never need ``torch``."""

    def cpu(self) -> _CpuDistanceArray:
        return self

    def numpy(self) -> np.ndarray:
        return np.asarray(self)


class DistanceIndex:
    """An ``(N, D)`` embedding matrix resident on a device, able to produce exact L2 distance blocks."""

    def __init__(self, embeddings: np.ndarray, device: str):
        if embeddings.ndim != 2:
            raise ValueError(f"embeddings must be (N, D), got shape {embeddings.shape}")
        device_str = str(device)
        self.n, self.dim = embeddings.shape
        self.use_triton = False
        self.use_native_cpu = False
        self._native = None
        self._native_f16 = False
        self._np_db: np.ndarray | None = None
        self._kernel = None
        self.dbT: Any = None
        self.db: Any = None

        native = _load_native_module() if device_str == "cpu" else None
        if native is not None:
            self.device: Any = "cpu"
            self.use_native_cpu = True
            self._native = native
            if embeddings.dtype == np.float16:
                self._native_f16 = True
                self._np_db = np.ascontiguousarray(embeddings)
            else:
                self._native_f16 = False
                self._np_db = np.ascontiguousarray(embeddings, dtype=np.float32)
            return

        import torch

        torch.set_float32_matmul_precision("highest")
        self.device = torch.device(device_str)
        self.use_triton = _triton_usable(self.device.type)
        host = torch.from_numpy(np.ascontiguousarray(embeddings))
        if self.use_triton:
            from .l2_triton import l2_distance_T  # imported lazily so CPU-only installs never touch triton

            self._kernel = l2_distance_T
            # Transpose on the host into an explicit (D, N) row-major buffer so stride(1) == 1 even when N == 1.
            host_f16 = host.to(torch.float16)
            dbT_host = torch.empty((host_f16.shape[1], host_f16.shape[0]), dtype=torch.float16)
            dbT_host.copy_(host_f16.T)
            if dbT_host.shape[1] == 1 and dbT_host.stride(1) != 1:
                dbT_host = dbT_host.as_strided(dbT_host.shape, (dbT_host.stride(0), 1))
            self.dbT = dbT_host.to(self.device)  # (D, N)
            if self.dbT.shape[1] == 1 and self.dbT.stride(1) != 1:
                self.dbT = self.dbT.as_strided(self.dbT.shape, (self.dbT.stride(0), 1))
        else:
            self.db = host.to(self.device, dtype=torch.float32)  # (N, D)

    @property
    def nbytes(self) -> int:
        if self._np_db is not None:
            return int(self._np_db.nbytes)
        t = self.dbT if self.dbT is not None else self.db
        assert t is not None
        return t.numel() * t.element_size()

    def backend_name(self) -> str:
        if self.use_native_cpu:
            return (
                "picurate_native fp16-store/fp32-math F16C direct kernel"
                if self._native_f16
                else "picurate_native fp32 direct kernel"
            )
        return "triton fp16-store/fp32-math direct kernel" if self.use_triton else "torch.cdist fp32"

    def distances(self, start: int, end: int, other: DistanceIndex | None = None, other_start: int = 0) -> Any:
        """Distances from rows ``[start, end)`` of this index to rows ``[other_start, N_other)`` of ``other``.

        Returns a ``(end - start, N_other - other_start)`` fp32 array or tensor. ``other`` defaults to ``self``.
        """
        other = self if other is None else other
        if other.use_native_cpu != self.use_native_cpu or other.use_triton != self.use_triton or other.device != self.device:
            raise ValueError("Both indices must live on the same device and backend")
        if self.use_native_cpu:
            assert self._native is not None and self._np_db is not None and other._np_db is not None
            if self._native_f16 and other._native_f16:
                arr = self._native.l2_distance_block_f16(
                    self._np_db[start:end].view(np.uint16),
                    other._np_db[other_start:].view(np.uint16),
                )
            else:
                q = self._np_db[start:end].astype(np.float32, copy=False)
                b = other._np_db[other_start:].astype(np.float32, copy=False)
                arr = self._native.l2_distance_block_f32(np.ascontiguousarray(q), np.ascontiguousarray(b))
            return arr.view(_CpuDistanceArray)

        if self._kernel is not None and self.dbT is not None and other.dbT is not None:
            return self._kernel(self.dbT[:, start:end], other.dbT[:, other_start:])
        import torch

        assert self.db is not None and other.db is not None
        return torch.cdist(self.db[start:end], other.db[other_start:], p=2)

    def query_block_size(self, other: DistanceIndex | None = None, budget_bytes: int = default_distance_block_bytes) -> int:
        """Number of query rows per block so that one distance block stays under ``budget_bytes``."""
        n_cols = (self if other is None else other).n
        return max(1, min(1024, budget_bytes // (4 * max(n_cols, 1))))

    def iter_blocks(
        self, other: DistanceIndex | None = None, budget_bytes: int = default_distance_block_bytes
    ) -> Iterator[tuple[int, int]]:
        block = self.query_block_size(other, budget_bytes)
        for start in range(0, self.n, block):
            yield start, min(start + block, self.n)

    def release(self) -> None:
        self.db = None
        self.dbT = None
        self._np_db = None


def find_close_pairs_self(
    index: DistanceIndex, threshold: float, start: int, end: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pairs ``(i, j, d)`` with ``start <= i < end``, ``j > i`` and ``d <= threshold`` within a single index.

    Only the strictly upper triangle is searched, so every unordered pair is reported exactly once over all blocks.
    """
    if index.use_native_cpu:
        assert index._native is not None and index._np_db is not None
        if index._native_f16:
            return index._native.find_close_pairs_f16(
                index._np_db[start:end].view(np.uint16),
                index._np_db[start:].view(np.uint16),
                float(threshold),
                start,
                start,
                True,
            )
        return index._native.find_close_pairs_f32(
            index._np_db[start:end],
            index._np_db[start:],
            float(threshold),
            start,
            start,
            True,
        )

    import torch

    d = index.distances(start, end, other_start=start)  # (end - start, N - start)
    rows = torch.arange(d.shape[0], device=d.device)[:, None]
    cols = torch.arange(d.shape[1], device=d.device)[None, :]
    ii, jj = ((d <= threshold) & (cols > rows)).nonzero(as_tuple=True)
    return (ii + start).cpu().numpy(), (jj + start).cpu().numpy(), d[ii, jj].cpu().numpy()


def find_close_pairs_cross(
    queries: DistanceIndex, base: DistanceIndex, threshold: float, start: int, end: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pairs ``(i, j, d)`` with ``start <= i < end`` from ``queries`` and any ``j`` in ``base`` with ``d <= threshold``."""
    if queries.use_native_cpu and base.use_native_cpu:
        assert queries._native is not None and queries._np_db is not None and base._np_db is not None
        if queries._native_f16 and base._native_f16:
            return queries._native.find_close_pairs_f16(
                queries._np_db[start:end].view(np.uint16),
                base._np_db.view(np.uint16),
                float(threshold),
                start,
                0,
                False,
            )
        q = np.ascontiguousarray(queries._np_db[start:end].astype(np.float32, copy=False))
        b = np.ascontiguousarray(base._np_db.astype(np.float32, copy=False))
        return queries._native.find_close_pairs_f32(q, b, float(threshold), start, 0, False)

    d = queries.distances(start, end, other=base)
    ii, jj = (d <= threshold).nonzero(as_tuple=True)
    return (ii + start).cpu().numpy(), jj.cpu().numpy(), d[ii, jj].cpu().numpy()


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The Euclidean distance matrix between two sets of vectors, in numpy: the reference for the tests and the
    encoding test command. Accepts ``a``, ``b`` as (D,), (1, D) or (N, D) / (M, D); returns (N, M)."""
    a = np.atleast_2d(a)
    b = np.atleast_2d(b)
    diff = a[:, np.newaxis, :] - b[np.newaxis, :, :]
    return np.linalg.norm(diff, axis=-1)
