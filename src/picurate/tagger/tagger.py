"""Runs the tagger on batches of preprocessed images, asynchronously, for ``encoding_pipeline.run_pipeline``, the
fast ``picurate_native`` ``uint8`` pinned-memory prefetcher (PyTorch GPU/CPU), or the zero-PyTorch native Rust
CPU engine (``NativeTagger``)."""

from __future__ import annotations

import concurrent.futures
import io
import json
import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import PIL.Image
from blake3 import blake3

from ..common.images import ALPHA_BG_WHITE255, ImageRecord, Item, Roots, canonicalize_pil_rgb, load_native_module
from ..common.native_client import NativeDaemonClient, NativeDaemonError

logger = logging.getLogger(__name__)

DEFAULT_TAGGER_REPO = "pixai-labs/pixai-tagger-v1.0"
PRECISIONS = ("fp32", "fp16", "bf16")
MAX_TAGGER_BATCH_SIZE = 64


def validate_tagger_batch_size(batch_size: int) -> int:
    if not (1 <= batch_size <= MAX_TAGGER_BATCH_SIZE):
        raise ValueError(f"batch_size must be between 1 and {MAX_TAGGER_BATCH_SIZE}, got {batch_size}")
    return batch_size


def _load_native_module() -> Any | None:
    return load_native_module()


def _torch_precision(name: str) -> Any:
    import torch

    table = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    try:
        return table[name]
    except KeyError:
        raise ValueError(f"Unknown dtype {name!r}; expected one of {PRECISIONS}") from None


@dataclass(slots=True)
class PendingProbs:
    out: Any  # torch.Tensor or np.ndarray
    n: int
    host: Any = None  # pinned staging buffer, kept alive until the copy has run


class Tagger:
    """Loads the PyTorch tagger once and turns batches of ``TaggerPreprocess`` arrays into ``(N, num_tags)``
    probabilities.

    ``dtype`` defaults to fp16 on CUDA (probabilities within ~1e-3 of fp32) and fp32 elsewhere.

    ``compile=True`` compiles for one static input shape, and every batch, the last one included, is padded to
    ``batch_size`` so it never recompiles. When ``picurate_native`` is installed, ``encode_candidates`` runs Rust's
    multi-threaded white-composited letterbox prefetcher directly into a double-buffered ``pin_memory=True`` ``uint8``
    ring transferred on a dedicated CUDA ``h2d_stream`` and normalized on the GPU.
    """

    def __init__(
        self,
        model: str = DEFAULT_TAGGER_REPO,
        *,
        revision: str | None = None,
        device: str = "cpu",
        dtype: str | None = None,
        compile: bool = False,
        batch_size: int = 4,
    ):
        import torch

        from .model import load_model, model_identity

        validate_tagger_batch_size(batch_size)
        self._torch = torch
        if dtype is None:
            dtype = "fp16" if device.startswith("cuda") else "fp32"
        self.tdtype = _torch_precision(dtype)
        self.device = device
        self.dtype_name = dtype
        self.model_id = model_identity(model, revision)
        self.batch_size = batch_size
        self.compiled = compile
        if device.startswith("cuda") and self.tdtype == torch.float32:
            # TF32 matmuls: the tagger's probabilities tolerate it (fp16 is the default here), unlike dedupe's distances.
            torch.set_float32_matmul_precision("high")
        loaded = load_model(model, revision=revision, device=device, dtype=self.tdtype)
        self.quantized = loaded.quantized
        self.dtype_name = f"w8a8-{dtype}" if self.quantized else dtype
        logger.info(
            "Loaded tagger %s on %s (%s%s)",
            model,
            device,
            self.dtype_name,
            ", compiled" if compile else "",
        )
        if self.quantized and not device.startswith("cuda"):
            logger.warning(
                "Running PyTorch W8A8 tagger on %s uses float32 simulation; use --native-model-dir for fast SIMD CPU inference",
                device,
            )
        self.model = loaded.model
        self.config = loaded.config
        self.image_size = self.model.cfg.img_size
        self._forward = torch.compile(self.model, dynamic=False) if compile else self.model
        self._logged_preprocess: str | None = None
        # numpy has no bf16: the workers emit fp32 then and the cast happens on the device.
        self.array_dtype = np.dtype(np.float16) if self.tdtype == torch.float16 else np.dtype(np.float32)

    def get_preprocessor(self) -> Any:
        from .model import TaggerPreprocess

        return TaggerPreprocess(self.image_size, self.array_dtype)

    def submit(self, preprocessed: Sequence[np.ndarray]) -> PendingProbs:
        """Queue one forward pass and return without waiting for it; ``collect`` gets the result."""
        torch = self._torch
        n = len(preprocessed)
        if n == 0:
            raise ValueError("Empty batch")
        if n > MAX_TAGGER_BATCH_SIZE:
            raise ValueError(f"batch_size must be between 1 and {MAX_TAGGER_BATCH_SIZE}, got {n}")
        with torch.inference_mode():
            rows = max(n, self.batch_size) if self.compiled else n
            pin = self.device.startswith("cuda")
            host = torch.zeros((rows, *preprocessed[0].shape), dtype=torch.from_numpy(preprocessed[0][:0]).dtype, pin_memory=pin)
            for i, a in enumerate(preprocessed):
                host[i].copy_(torch.from_numpy(np.ascontiguousarray(a)))
            x = host.to(self.device, non_blocking=pin).to(self.tdtype)
            return PendingProbs(self._forward(x)[:n].float().sigmoid(), n, host)

    def collect(self, pending: PendingProbs) -> np.ndarray:
        if isinstance(pending.out, np.ndarray):
            return pending.out
        return pending.out.cpu().numpy()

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
        validate_tagger_batch_size(batch_size)
        if not candidates:
            return 0
        native = _load_native_module()
        if native is None:
            if self._logged_preprocess != "pillow":
                self._logged_preprocess = "pillow"
                logger.info("Preprocessing images with Python/Pillow pipeline (picurate_native unavailable)")
            return None
        if self._logged_preprocess != "native":
            self._logged_preprocess = "native"
            logger.info("Preprocessing images with picurate_native Rust prefetcher")

        torch = self._torch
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

        try:
            with torch.inference_mode():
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
        finally:
            prefetcher.close()

        if fallback_queue:
            with torch.inference_mode():
                prep = self.get_preprocessor()
                fb_records: list[ImageRecord] = []
                fb_arrays: list[np.ndarray] = []
                for item, fpath, mtime, size, b3 in fallback_queue:
                    try:
                        with PIL.Image.open(fpath) as img:
                            fmt = img.format or os.path.splitext(item.path)[1].lstrip(".").upper()
                            rgb = canonicalize_pil_rgb(img, background=ALPHA_BG_WHITE255)
                            w, h = rgb.size
                            arr = prep(rgb)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Skipping %s: %s", fpath, exc)
                        if progress is not None:
                            progress(1)
                        continue
                    fb_records.append(ImageRecord(item.path, mtime, size, w, h, fmt, item.source_id, item.id, b3))
                    fb_arrays.append(arr)
                    if len(fb_arrays) >= batch_size:
                        finish_batch(fb_records, self.submit(fb_arrays))
                        done_total += len(fb_records)
                        fb_records.clear()
                        fb_arrays.clear()
                    if progress is not None:
                        progress(1)
                if fb_arrays:
                    finish_batch(fb_records, self.submit(fb_arrays))
                    done_total += len(fb_records)

        return done_total

    def close(self) -> None:
        del self._forward
        del self.model
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


class NativeTagger:
    """In-process Rust CPU tagger backed by ``picurate_native.NativeTagger`` with zero PyTorch dependency."""

    def __init__(
        self,
        model_dir: str,
        *,
        isa: str = "auto",
        batch_size: int = 4,
        ram: bool = True,
    ):
        validate_tagger_batch_size(batch_size)
        native = _load_native_module()
        if native is None:
            raise RuntimeError(
                "--native-model-dir requires the optional `picurate_native` extension; "
                "build it with `maturin develop --release` inside native/."
            )
        self._native = native
        self._engine = native.NativeTagger(model_dir, ram=ram, threads=0, worker_groups=0, isa=isa)
        self.model_id = self._engine.model_id
        self.dtype_name = f"native-{self._engine.precision}"
        self.config = json.loads(self._engine.config_json)
        self.image_size = int(self._engine.image_size)
        self.batch_size = batch_size
        logger.info(
            "Loaded native Rust tagger %s (%s, isa=%s, groups=%d, threads=%d, numa_replicas=%d)",
            self.model_id,
            self.dtype_name,
            self._engine.isa,
            self._engine.worker_groups,
            self._engine.threads,
            self._engine.numa_replicas,
        )

    def _pil_to_u8_chw(self, img: PIL.Image.Image) -> np.ndarray:
        rgb = canonicalize_pil_rgb(img, background=ALPHA_BG_WHITE255)
        w, h = rgb.size
        return self._native.preprocess_tagger_rgb_u8(w, h, rgb.tobytes(), self.image_size)

    def get_preprocessor(self) -> Callable[[PIL.Image.Image], np.ndarray]:
        return self._pil_to_u8_chw

    def submit(self, preprocessed: Sequence[np.ndarray]) -> PendingProbs:
        if not preprocessed:
            raise ValueError("Empty batch")
        if len(preprocessed) > MAX_TAGGER_BATCH_SIZE:
            raise ValueError(f"batch_size must be between 1 and {MAX_TAGGER_BATCH_SIZE}, got {len(preprocessed)}")
        arr = np.ascontiguousarray(np.stack(preprocessed, axis=0), dtype=np.uint8)
        probs = self._engine.predict_u8_chw(arr)
        return PendingProbs(probs, len(preprocessed), None)

    def collect(self, pending: PendingProbs) -> np.ndarray:
        return np.asarray(pending.out, dtype=np.float32)

    def encode_candidates(
        self,
        roots: Roots,
        candidates: Sequence[Item],
        finish_batch: Callable[[list[ImageRecord], PendingProbs], object],
        *,
        batch_size: int,
        workers: int | None = None,
        progress: Callable[[int], object] | None = None,
    ) -> int:
        validate_tagger_batch_size(batch_size)
        if not candidates:
            return 0
        paths = [item.file(roots) for item in candidates]
        streamer = self._engine.stream_files(paths, batch_size=batch_size, io_threads=1, prefetch_batches=2)

        done_total = 0
        fallback_queue: list[tuple[Item, str, float, int, bytes]] = []

        try:
            while True:
                fetched = streamer.next_batch()
                if fetched is None:
                    break
                metas, probs, failures = fetched
                for kind, idx, mtime, size, b3, msg in failures:
                    if kind == "io":
                        logger.warning("Skipping %s: %s", paths[idx], msg)
                        if progress is not None:
                            progress(1)
                    else:
                        fallback_queue.append((candidates[idx], paths[idx], mtime, size, b3))
                if metas:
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
                    finish_batch(records, PendingProbs(probs, len(records), None))
                    done_total += len(records)
                    if progress is not None:
                        progress(len(records))
        finally:
            streamer.close()

        if fallback_queue:
            fb_records: list[ImageRecord] = []
            fb_arrays: list[np.ndarray] = []
            for item, fpath, mtime, size, b3 in fallback_queue:
                try:
                    with PIL.Image.open(fpath) as img:
                        fmt = img.format or os.path.splitext(item.path)[1].lstrip(".").upper()
                        rgb = canonicalize_pil_rgb(img, background=ALPHA_BG_WHITE255)
                        w, h = rgb.size
                        arr = self._pil_to_u8_chw(rgb)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Skipping %s: %s", fpath, exc)
                    if progress is not None:
                        progress(1)
                    continue
                fb_records.append(ImageRecord(item.path, mtime, size, w, h, fmt, item.source_id, item.id, b3))
                fb_arrays.append(arr)
                if len(fb_arrays) >= batch_size:
                    finish_batch(fb_records, self.submit(fb_arrays))
                    done_total += len(fb_records)
                    fb_records.clear()
                    fb_arrays.clear()
                if progress is not None:
                    progress(1)
            if fb_arrays:
                finish_batch(fb_records, self.submit(fb_arrays))
                done_total += len(fb_records)

        return done_total

    def close(self) -> None:
        self._engine = None


_EXT_MIME: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".jfif": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".gif": "image/gif",
}
_PASSTHROUGH_FORMATS: dict[str, str] = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "BMP": "image/bmp",
}
_PASSTHROUGH_MAX_BYTES = 16 * 1024 * 1024
_MAX_UNCOMPRESSED_BMP_BYTES = 12 * 1024 * 1024


def _pil_to_white_bmp(img: PIL.Image.Image) -> tuple[bytes, str]:
    rgb = canonicalize_pil_rgb(img, background=ALPHA_BG_WHITE255)
    buf = io.BytesIO()
    if rgb.width * rgb.height * 3 <= _MAX_UNCOMPRESSED_BMP_BYTES:
        rgb.save(buf, format="BMP")
        return buf.getvalue(), "image/bmp"
    rgb.save(buf, format="PNG", compress_level=1)
    return buf.getvalue(), "image/png"


class _RemoteTaggerPreprocess:
    """Picklable PIL -> ``(encoded_bytes, mime)`` preprocessor for ``RemoteNativeTagger``."""

    def __call__(self, img: PIL.Image.Image) -> tuple[bytes, str]:
        fp = getattr(img, "fp", None)
        fmt = (img.format or "").upper()
        raw = fp.getvalue() if isinstance(fp, io.BytesIO) else None
        if raw is not None and fmt in _PASSTHROUGH_FORMATS and len(raw) <= _PASSTHROUGH_MAX_BYTES:
            img.load()
            return raw, _PASSTHROUGH_FORMATS[fmt]
        return _pil_to_white_bmp(img)


class RemoteNativeTagger:
    """Remote Rust CPU tagger backed by a running ``picurate-cpu serve --tagger-dir`` daemon (zero PyTorch)."""

    def __init__(self, endpoint: str, *, batch_size: int = 4, timeout: float = 180.0):
        validate_tagger_batch_size(batch_size)
        self._serialize_rpc = False
        self._client = NativeDaemonClient(
            endpoint,
            timeout=timeout,
            max_request_samples=max(batch_size, 1),
            on_slow_daemon=self._enable_serial_rpc,
        )
        info = self._client.tagger_info()
        vocab = self._client.tagger_vocabulary()
        self.endpoint = info.endpoint
        self.model_id = info.model_id
        self.dtype_name = info.dtype_name
        self.config = vocab
        self.image_size = info.image_size
        self.batch_size = batch_size
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="picurate-tagger-rpc")
        logger.info(
            "Connected to picurate-cpu tagger daemon %s (%s, %s, image_size=%d, classes=%d)",
            self.endpoint,
            self.model_id,
            self.dtype_name,
            self.image_size,
            info.num_classes,
        )

    def _enable_serial_rpc(self) -> None:
        self._serialize_rpc = True

    def get_preprocessor(self) -> _RemoteTaggerPreprocess:
        return _RemoteTaggerPreprocess()

    def submit(self, preprocessed: Sequence[tuple[bytes, str]]) -> PendingProbs:
        if not preprocessed:
            raise ValueError("Empty batch")
        if len(preprocessed) > MAX_TAGGER_BATCH_SIZE:
            raise ValueError(f"batch_size must be between 1 and {MAX_TAGGER_BATCH_SIZE}, got {len(preprocessed)}")
        batch = list(preprocessed)
        fut = self._pool.submit(self._client.tag_image_bytes, batch)
        return PendingProbs(fut, len(batch), None)

    def collect(self, pending: PendingProbs) -> np.ndarray:
        if isinstance(pending.out, concurrent.futures.Future):
            probs, _ = pending.out.result()
            return probs
        return np.asarray(pending.out, dtype=np.float32)

    def _tag_with_fallback(
        self,
        batch_meta: list[tuple[Item, str, float, int, bytes, bytes, str, str | None]],
    ) -> list[tuple[ImageRecord, np.ndarray]]:
        payload = [(raw, mime) for _, _, _, _, _, raw, mime, _ in batch_meta]
        try:
            probs, img_metas = self._client.tag_image_bytes(payload)
            return [
                (
                    ImageRecord(item.path, mtime, size, w, h, orig_fmt or fmt, item.source_id, item.id, b3),
                    probs[idx],
                )
                for idx, ((item, _, mtime, size, b3, _, _, orig_fmt), (w, h, fmt)) in enumerate(zip(batch_meta, img_metas))
            ]
        except NativeDaemonError as exc:
            if exc.status not in (400, 413):
                raise
            logger.warning(
                "Tagger daemon rejected batch of %d images (%s); isolating per image",
                len(batch_meta),
                exc,
            )
        # One or more images in the batch failed server-side decode (for example TIFF or a corrupt file):
        # isolate per image and fall back to PIL white-composited lossless encoding when PIL can open it.
        out: list[tuple[ImageRecord, np.ndarray]] = []
        for item, fpath, mtime, size, b3, raw, mime, orig_fmt in batch_meta:
            if mime != "application/octet-stream":
                try:
                    probs, img_metas = self._client.tag_image_bytes([(raw, mime)])
                    w, h, fmt = img_metas[0]
                    out.append(
                        (
                            ImageRecord(item.path, mtime, size, w, h, orig_fmt or fmt, item.source_id, item.id, b3),
                            probs[0],
                        )
                    )
                    continue
                except NativeDaemonError as exc:
                    if exc.status not in (400, 413):
                        raise
            try:
                with PIL.Image.open(fpath) as img:
                    fmt = orig_fmt or img.format or os.path.splitext(item.path)[1].lstrip(".").upper()
                    rgb = canonicalize_pil_rgb(img, background=ALPHA_BG_WHITE255)
                    w, h = rgb.size
                    bmp_bytes, bmp_mime = _pil_to_white_bmp(rgb)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping %s: %s", fpath, exc)
                continue
            # Outside the try: only a rejection of this image skips it. A daemon that is down, overloaded past the
            # retries or cancelled must end the run instead of turning every remaining image into a skipped one.
            try:
                probs, _ = self._client.tag_image_bytes([(bmp_bytes, bmp_mime)])
            except NativeDaemonError as exc:
                if exc.status not in (400, 413):
                    raise
                logger.warning("Skipping %s: %s", fpath, exc)
                continue
            out.append((ImageRecord(item.path, mtime, size, w, h, fmt, item.source_id, item.id, b3), probs[0]))
        return out

    def encode_candidates(
        self,
        roots: Roots,
        candidates: Sequence[Item],
        finish_batch: Callable[[list[ImageRecord], PendingProbs], object],
        *,
        batch_size: int,
        workers: int | None = None,
        progress: Callable[[int], object] | None = None,
    ) -> int:
        validate_tagger_batch_size(batch_size)
        if not candidates:
            return 0
        done_total = 0
        in_flight: tuple[concurrent.futures.Future[list[tuple[ImageRecord, np.ndarray]]], int] | None = None

        def drain() -> None:
            nonlocal in_flight, done_total
            if in_flight is None:
                return
            fut, submitted = in_flight
            in_flight = None
            pairs = fut.result()
            if pairs:
                recs = [r for r, _ in pairs]
                probs = np.stack([p for _, p in pairs], axis=0)
                finish_batch(recs, PendingProbs(probs, len(recs), None))
                done_total += len(recs)
            if progress is not None:
                progress(submitted)

        batch_meta: list[tuple[Item, str, float, int, bytes, bytes, str, str | None]] = []
        for item in candidates:
            fpath = item.file(roots)
            try:
                st = os.stat(fpath)
                with open(fpath, "rb") as f:
                    raw = f.read()
                b3 = blake3(raw).digest()
            except OSError as exc:
                logger.warning("Skipping %s: %s", fpath, exc)
                if progress is not None:
                    progress(1)
                continue
            ext = os.path.splitext(item.path)[1].lower()
            mime = _EXT_MIME.get(ext)
            orig_fmt: str | None = None
            if mime is None or len(raw) > _PASSTHROUGH_MAX_BYTES:
                try:
                    with PIL.Image.open(io.BytesIO(raw)) as img:
                        orig_fmt = (img.format or ext.lstrip(".")).upper()
                        raw, mime = _pil_to_white_bmp(img)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Skipping %s: %s", fpath, exc)
                    if progress is not None:
                        progress(1)
                    continue
            batch_meta.append((item, fpath, st.st_mtime, st.st_size, b3, raw, mime, orig_fmt))
            eff_cap = min(
                batch_size,
                self._client._effective_sample_cap(per_sample_queue_bytes=self._client._tagger_sample_bytes),
            )
            if len(batch_meta) >= eff_cap:
                submitted = len(batch_meta)
                fut = self._pool.submit(self._tag_with_fallback, batch_meta)
                batch_meta = []
                drain()
                in_flight = (fut, submitted)
                if self._serialize_rpc:
                    drain()

        if batch_meta:
            submitted = len(batch_meta)
            fut = self._pool.submit(self._tag_with_fallback, batch_meta)
            drain()
            in_flight = (fut, submitted)

        drain()
        return done_total

    def close(self) -> None:
        # Nobody collects results any more (the run ended, failed or was interrupted). Without the cancel, the request
        # threads would run through their timeouts, splits and retries before the command could exit.
        self._client.cancel()
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._client.close()
