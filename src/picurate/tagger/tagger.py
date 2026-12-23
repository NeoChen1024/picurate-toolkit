"""Runs the tagger on batches of preprocessed images, asynchronously, for ``encoding_pipeline.run_pipeline`` or the
fast ``picurate_native`` ``uint8`` pinned-memory prefetcher."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import PIL.Image
import torch

from ..common.images import ImageRecord, Item, Roots
from .model import TaggerPreprocess, default_repo_id, load_model, model_identity

logger = logging.getLogger(__name__)

PRECISIONS = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def _load_native_module() -> Any | None:
    try:
        import picurate_native

        return picurate_native
    except ImportError:
        return None


@dataclass(slots=True)
class PendingProbs:
    out: torch.Tensor
    n: int
    host: torch.Tensor | None  # pinned staging buffer, kept alive until the copy has run


class Tagger:
    """Loads the tagger once and turns batches of ``TaggerPreprocess`` arrays into ``(N, num_tags)`` probabilities.

    ``dtype`` defaults to fp16 on CUDA (probabilities within ~1e-3 of fp32) and fp32 elsewhere.

    ``compile=True`` compiles for one static input shape, and every batch, the last one included, is padded to
    ``batch_size`` so it never recompiles. When ``picurate_native`` is installed, ``encode_candidates`` runs Rust's
    multi-threaded white-composited letterbox prefetcher directly into a double-buffered ``pin_memory=True`` ``uint8``
    ring transferred on a dedicated CUDA ``h2d_stream`` and normalized on the GPU.
    """

    def __init__(
        self,
        model: str = default_repo_id,
        *,
        revision: str | None = None,
        device: str = "cpu",
        dtype: str | None = None,
        compile: bool = False,
        batch_size: int = 4,
    ):
        if dtype is None:
            dtype = "fp16" if device.startswith("cuda") else "fp32"
        try:
            self.tdtype = PRECISIONS[dtype]
        except KeyError:
            raise ValueError(f"Unknown dtype {dtype!r}; expected one of {tuple(PRECISIONS)}") from None
        self.device = device
        self.dtype_name = dtype
        self.model_id = model_identity(model, revision)
        self.batch_size = batch_size
        self.compiled = compile
        if device.startswith("cuda") and self.tdtype == torch.float32:
            # TF32 matmuls: the tagger's probabilities tolerate it (fp16 is the default here), unlike dedupe's distances.
            torch.set_float32_matmul_precision("high")
        logger.info("Loading tagger %s on %s (%s%s)", model, device, dtype, ", compiled" if compile else "")
        loaded = load_model(model, revision=revision, device=device, dtype=self.tdtype)
        self.model = loaded.model
        self.config = loaded.config
        self.image_size = self.model.cfg.img_size
        self._forward = torch.compile(self.model, dynamic=False) if compile else self.model
        # numpy has no bf16: the workers emit fp32 then and the cast happens on the device.
        self.array_dtype = np.dtype(np.float16) if self.tdtype == torch.float16 else np.dtype(np.float32)

    def get_preprocessor(self) -> TaggerPreprocess:
        return TaggerPreprocess(self.image_size, self.array_dtype)

    @torch.inference_mode()
    def submit(self, preprocessed: Sequence[np.ndarray]) -> PendingProbs:
        """Queue one forward pass and return without waiting for it; ``collect`` gets the result."""
        n = len(preprocessed)
        if n == 0:
            raise ValueError("Empty batch")
        rows = max(n, self.batch_size) if self.compiled else n
        pin = self.device.startswith("cuda")
        host = torch.zeros((rows, *preprocessed[0].shape), dtype=torch.from_numpy(preprocessed[0][:0]).dtype, pin_memory=pin)
        for i, a in enumerate(preprocessed):
            host[i].copy_(torch.from_numpy(np.ascontiguousarray(a)))
        x = host.to(self.device, non_blocking=pin).to(self.tdtype)
        return PendingProbs(self._forward(x)[:n].float().sigmoid(), n, host)

    def collect(self, pending: PendingProbs) -> np.ndarray:
        return pending.out.cpu().numpy()

    @torch.inference_mode()
    def encode_candidates(
        self,
        roots: Roots,
        candidates: Sequence[Item],
        finish_batch: Callable[[list[ImageRecord], PendingProbs], object],
        *,
        batch_size: int,
        workers: int | None = None,
        progress: Callable[[int], object] | None = None,
    ) -> int | None:
        """Fast GIL-free Rust white-composited letterbox prefetcher into a double-buffered pinned ``uint8`` ring.

        Returns the number of finished images, or ``None`` when ``picurate_native`` is unavailable.
        """
        native = _load_native_module()
        if native is None:
            return None
        if not candidates:
            return 0

        is_cuda = self.device.startswith("cuda")
        paths = [item.file(roots) for item in candidates]
        s = self.image_size
        prefetcher = native.TaggerBatchPrefetcher(
            paths,
            image_size=s,
            batch_size=batch_size,
            decode_threads=workers or 0,
            io_threads=1,
            prefetch_batches=3,
        )

        ring_rows = max(batch_size, self.batch_size)
        chw_ring = [torch.zeros((ring_rows, 3, s, s), dtype=torch.uint8, pin_memory=is_cuda) for _ in range(2)]
        h2d_stream = torch.cuda.Stream(device=self.device) if is_cuda else None
        h2d_done = [torch.cuda.Event() for _ in range(2)] if is_cuda else None

        done_total = 0
        in_flight: tuple[list[ImageRecord], PendingProbs] | None = None
        fallback_queue: list[tuple[Item, str, float, int, bytes]] = []
        slot = 0

        def drain_in_flight() -> None:
            nonlocal in_flight, done_total
            if in_flight is None:
                return
            recs, pending = in_flight
            in_flight = None
            finish_batch(recs, pending)
            done_total += len(recs)

        while True:
            if is_cuda and h2d_done is not None:
                h2d_done[slot].synchronize()
            fetched = prefetcher.next_into(chw_ring[slot].numpy())
            if fetched is None:
                break
            metas, n, failures = fetched

            for kind, idx, mtime, size, b3, msg in failures:
                if kind == "io":
                    logger.warning("Skipping %s: %s", paths[idx], msg)
                    if progress is not None:
                        progress(1)
                else:
                    fallback_queue.append((candidates[idx], paths[idx], mtime, size, b3))

            if n > 0:
                records = [
                    ImageRecord(
                        candidates[idx].path,
                        mtime,
                        size,
                        w,
                        h,
                        fmt,
                        candidates[idx].source_id,
                        candidates[idx].id,
                        b3,
                    )
                    for idx, mtime, size, w, h, fmt, b3 in metas
                ]
                rows = max(n, self.batch_size) if self.compiled else n
                if n < rows:
                    chw_ring[slot][n:rows].zero_()
                if is_cuda and h2d_stream is not None and h2d_done is not None:
                    with torch.cuda.stream(h2d_stream):
                        dev_u8 = chw_ring[slot][:rows].to(self.device, non_blocking=True)
                        h2d_done[slot].record(h2d_stream)
                    torch.cuda.current_stream(self.device).wait_event(h2d_done[slot])
                else:
                    dev_u8 = chw_ring[slot][:rows]
                x = dev_u8.to(self.tdtype).mul_(1.0 / 127.5).sub_(1.0)
                out = self._forward(x)[:n].float().sigmoid()
                drain_in_flight()
                in_flight = (records, PendingProbs(out, n, None))
                if progress is not None:
                    progress(n)
                slot ^= 1

        drain_in_flight()

        if fallback_queue:
            prep = self.get_preprocessor()
            fb_records: list[ImageRecord] = []
            fb_arrays: list[np.ndarray] = []
            for item, fpath, mtime, size, b3 in fallback_queue:
                try:
                    with PIL.Image.open(fpath) as img:
                        fmt = img.format or os.path.splitext(item.path)[1].lstrip(".").upper()
                        w, h = img.size
                        arr = prep(img)
                    fb_records.append(ImageRecord(item.path, mtime, size, w, h, fmt, item.source_id, item.id, b3))
                    fb_arrays.append(arr)
                    if len(fb_arrays) >= batch_size:
                        finish_batch(fb_records, self.submit(fb_arrays))
                        done_total += len(fb_records)
                        fb_records.clear()
                        fb_arrays.clear()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Skipping %s: %s", fpath, exc)
                if progress is not None:
                    progress(1)
            if fb_arrays:
                finish_batch(fb_records, self.submit(fb_arrays))
                done_total += len(fb_records)

        return done_total

    def close(self) -> None:
        del self._forward
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
