"""Scores for the Culling tab, computed on the CPU: cosine similarity of every image's stored embedding to query
vectors, and tag probabilities. Nothing here imports Qt.

The embeddings stay in memory as the database stores them, float16 (2.3 KiB per image for SigLIP2 so400m), with one
float32 norm per row. When ``picurate_native`` is installed, row norms and cosine similarities run directly over the
float16 matrix via hardware ``F16C`` + AVX2/AVX512 SIMD kernels in Rust without importing PyTorch. Otherwise PyTorch
converts cache-sized blocks to float32 on eight threads.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..dedupe.db_store import load_rows

BLOCK = 1024  # rows per float32 block: 4.5 MiB at D = 1152
THREADS = 8


def _load_native_module() -> Any | None:
    try:
        import picurate_native

        return picurate_native
    except ImportError:
        return None


@dataclass
class EmbeddingIndex:
    """The stored embeddings of a list of items, row ``i`` for ``items[i]``; items without one score NaN."""

    model_id: str
    matrix: np.ndarray  # (N, D) float16
    norms: np.ndarray  # (N,) float32, NaN where there is no embedding

    @classmethod
    def load(cls, path: Path, items: Sequence[bytes]) -> EmbeddingIndex:
        model_id, matrix, found = load_rows(str(path), items)
        matrix = np.ascontiguousarray(matrix)
        index = cls(model_id, matrix, np.ones(len(items), dtype=np.float32))
        native = _load_native_module()
        if native is not None and matrix.dtype == np.float16:
            norms = native.f16_row_norms(matrix.view(np.uint16))
        else:
            import torch

            norms = index._blocks(lambda block: torch.linalg.vector_norm(block, dim=1, keepdim=True), 1)[:, 0]
        norms[~found | (norms == 0)] = np.nan
        index.norms = norms
        return index

    def vector(self, row: int) -> np.ndarray | None:
        """Row ``row`` as a float32 vector, or None without an embedding."""
        return None if np.isnan(self.norms[row]) else self.matrix[row].astype(np.float32)

    def cosine(self, queries: np.ndarray) -> np.ndarray:
        """``(N, k)`` float32 cosine similarities of every row to the ``(k, D)`` query vectors."""
        native = _load_native_module()
        if native is not None and self.matrix.dtype == np.float16:
            return native.f16_cosine_scores(
                np.ascontiguousarray(self.matrix).view(np.uint16),
                np.ascontiguousarray(self.norms, dtype=np.float32),
                np.ascontiguousarray(queries, dtype=np.float32),
            )
        import torch

        q = torch.from_numpy(np.asarray(queries, dtype=np.float32))
        q = (q / torch.linalg.vector_norm(q, dim=1, keepdim=True)).T.contiguous()
        out = self._blocks(lambda block: block @ q, q.shape[1])
        out /= self.norms[:, None]
        return out

    def _blocks(self, function, width: int) -> np.ndarray:
        """``function`` of every float32 block of rows, gathered into an ``(N, width)`` float32 array. Sets torch to one
        thread while it runs (the threads here are the parallelism); callers run torch from one thread at a time."""
        import torch

        matrix = torch.from_numpy(self.matrix)
        out = np.empty((len(self.matrix), width), dtype=np.float32)
        target = torch.from_numpy(out)

        def run(start: int) -> None:
            target[start : start + BLOCK] = function(matrix[start : start + BLOCK].float())

        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with ThreadPoolExecutor(THREADS) as pool:
                list(pool.map(run, range(0, len(self.matrix), BLOCK)))
        finally:
            torch.set_num_threads(threads)
        return out
