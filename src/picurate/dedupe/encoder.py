"""The image tower that turns preprocessed images into embeddings.

The tower is ``picurate.common.siglip_image`` (SigLIP2 so400m NaFlex), loaded from the base checkpoint, from a
``clip-train export`` file, through an in-process ``picurate_native.NativeSiglip2`` directory, or over HTTP/UDS from a
``picurate-cpu serve`` daemon. Images keep their aspect ratio and are resized to at most ``seq_len`` 16x16 patches, so
nothing is squashed or cropped; ``seq_len`` is part of the model identity a database is bound to.
"""

from __future__ import annotations

import concurrent.futures
import io
import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import PIL.Image
from blake3 import blake3

from ..common.images import (
    ALPHA_BG_GREY128,
    ImageRecord,
    Item,
    Roots,
    canonicalize_pil_rgb,
    exif_oriented_size,
    load_native_module,
)
from ..common.native_client import DEFAULT_SIGLIP_SEQ_LEN, SIGLIP_IMAGE_TOWER, NativeDaemonClient, NativeDaemonError

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

# SigLIP2 so400m NaFlex: the image keeps its aspect ratio and is resized to at most ``seq_len`` 16x16 patches (1024 =
# the pixel budget of the fixed 512px model, same speed and VRAM). Measured on 24 library images (norm ~10.8): a JPEG
# q90 re-save lands within 0.3-0.5 of the original, a 50% downscale within 0.4, a 25% downscale within 2.4, while
# different images sit at 5.6+. The fixed-size vit_so400m_patch16_siglip_512 (norm ~16) was wider on every variant
# relative to its inter-image spread (50% downscale up to 1.4, 25% up to 4.3, different images 8.7+). PE-Core-bigG
# (vit_pe_core_bigG_14_448.fb) was tried first but is so sensitive to compression artifacts that a JPEG q90 re-save
# lands 5-15 away.
default_model_id = SIGLIP_IMAGE_TOWER
default_seq_len = DEFAULT_SIGLIP_SEQ_LEN

precision_choices = ("fp32", "float32", "fp16", "float16", "bf16", "bfloat16")

Preprocessed = tuple[np.ndarray, np.ndarray]


def _load_native_module() -> Any | None:
    return load_native_module()


def _resolve_torch_dtype(dtype: str):
    import torch

    table = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
    }
    try:
        return table[dtype.lower()]
    except KeyError:
        raise ValueError(f"Unknown dtype {dtype!r}; expected one of {precision_choices}") from None


class _NaFlexPreprocess:
    """PIL -> ``(patches, coords)``: the image resized (aspect ratio kept, bilinear) to at most ``seq_len`` patches,
    normalized to [-1, 1] in FP32 as SigLIP was trained (then cast to ``dtype``) and patchified to ``(N, 16*16*3)``,
    plus ``(N, 2)`` int32 (row, column) patch coordinates. Picklable for worker processes."""

    def __init__(self, seq_len: int, dtype: np.dtype):
        self.seq_len = seq_len
        self.dtype = dtype

    def __call__(self, img: PIL.Image.Image) -> Preprocessed:
        from ..common.siglip_image import to_patches

        rgb = canonicalize_pil_rgb(img, background=ALPHA_BG_GREY128)
        patches, coords = to_patches(rgb, self.seq_len)
        normalized = (patches.astype(np.float32) / 255.0 - 0.5) / 0.5
        return normalized.astype(self.dtype, copy=False), coords.astype(np.int32, copy=False)


@dataclass(slots=True)
class PendingBatch:
    """A forward pass that has been queued on the device but not synchronized yet (see ``CLIPImageEncoder.submit``).

    ``host`` holds the pinned staging buffers; they are kept alive here because the asynchronous copy may still be
    reading from them.
    """

    out: Any  # torch.Tensor
    n: int
    host: tuple[Any, ...]


class CLIPImageEncoder:
    """Loads the image tower once and encodes batches of preprocessed images.

    ``model_id`` is the base tower's name (``default_model_id``) or the path of a ``clip-train export`` file, whose
    ``name`` then identifies the model. ``dtype`` defaults to fp16 on CUDA and fp32 elsewhere. fp16 inference is what
    makes the stored fp16 embeddings lossless: every value the model emits is already an fp16 number.

    When ``picurate_native`` is installed, ``encode_candidates`` bypasses ``ProcessPoolExecutor`` and runs Rust's
    multi-threaded file+BLAKE3+AVX2 resize prefetcher directly into a double-buffered ``pin_memory=True`` ``uint8``
    staging ring transferred on a dedicated CUDA ``h2d_stream`` and normalized on the GPU.
    """

    def __init__(
        self,
        model_id: str = default_model_id,
        device: str = "cpu",
        dtype: str | None = None,
        *,
        compile: bool = False,
        seq_len: int = default_seq_len,
        attention: str | None = None,
    ):
        import torch

        from ..common.siglip_image import load_image_tower

        if dtype is None:
            dtype = "fp16" if "cuda" in device else "fp32"
        self.tdtype = _resolve_torch_dtype(dtype)
        self.encoder_dtype = "fp16" if self.tdtype == torch.float16 else ("bf16" if self.tdtype == torch.bfloat16 else "fp32")
        if seq_len < 1:
            raise ValueError("seq_len must be positive")
        self.device = device
        self.seq_len = seq_len
        self._torch = torch
        logger.info("Loading image model %s on %s (%s%s)", model_id, device, dtype, ", compiled" if compile else "")
        if model_id == default_model_id:
            name = model_id
            self.model = load_image_tower(device=device, dtype=self.tdtype, attention=attention)
        elif os.path.isfile(model_id):
            name, trained_seq_len, self.model = _load_export(model_id, attention)
            if trained_seq_len and trained_seq_len != seq_len:
                logger.warning("%s was trained with a patch budget of %d, not %d", model_id, trained_seq_len, seq_len)
            self.model = self.model.to(device=device, dtype=self.tdtype).eval()
        else:
            raise ValueError(f"Unknown model {model_id!r}: expected {default_model_id!r} or the path of a clip-train export")
        # Embeddings depend on the patch budget, so it is part of the identity a database is bound to.
        self.model_id = f"{name}@{seq_len}"
        self.preprocess = _NaFlexPreprocess(seq_len, self.array_dtype)
        self._logged_preprocess: str | None = None
        if compile:
            self.model.compile_blocks()
        self._forward = self.model

    def get_preprocessor(self) -> _NaFlexPreprocess:
        """The full PIL -> numpy preprocessing, picklable so worker processes can run it. Its output is what
        ``submit`` takes."""
        return self.preprocess

    @property
    def array_dtype(self) -> np.dtype:
        """numpy dtype the preprocessor emits: the model's own dtype so the host->device copy is as small as
        possible, except bf16 which numpy lacks (fp32 then, cast on the device)."""
        return np.dtype(np.float16) if self.tdtype == self._torch.float16 else np.dtype(np.float32)

    def submit(self, preprocessed: Sequence[Preprocessed]) -> PendingBatch:
        """Queue one forward pass on the device and return without waiting for it."""
        torch = self._torch
        with torch.no_grad():
            n = len(preprocessed)
            if n == 0:
                raise ValueError("Empty batch")
            pin = self.device.startswith("cuda")
            patch_dim = preprocessed[0][0].shape[1]
            patches = torch.zeros((n, self.seq_len, patch_dim), dtype=self.tdtype, pin_memory=pin)
            coords = torch.zeros((n, self.seq_len, 2), dtype=torch.int64, pin_memory=pin)
            valid = torch.zeros((n, self.seq_len), dtype=torch.bool, pin_memory=pin)
            grids: list[tuple[int, int]] = []
            cu = torch.zeros((n + 1,), dtype=torch.int32, pin_memory=pin)
            total = 0
            for i, (p, c) in enumerate(preprocessed):
                k = p.shape[0]
                patches[i, :k].copy_(torch.from_numpy(np.ascontiguousarray(p)))
                c_contig = np.ascontiguousarray(c)
                coords[i, :k].copy_(torch.from_numpy(c_contig))
                valid[i, :k] = True
                if k > 0:
                    grids.append((int(c_contig[k - 1, 0]) + 1, int(c_contig[k - 1, 1]) + 1))
                else:
                    grids.append((1, 1))
                total += k
                cu[i + 1] = total
            dev: dict[str, Any] = {
                "patches": patches.to(self.device, non_blocking=pin),
                "patch_coord": coords.to(self.device, non_blocking=pin),
                "patch_valid": valid.to(self.device, non_blocking=pin),
                "grids": grids,
                "cu_seqlens": cu.to(self.device, non_blocking=pin),
            }
            return PendingBatch(self._forward(dev), n, (patches, coords, valid, cu))

    def collect(self, pending: PendingBatch) -> np.ndarray:
        """Wait for a submitted batch and return its ``(N, D)`` float32 embeddings."""
        return pending.out.float().cpu().numpy()

    def encode_candidates(
        self,
        roots: Roots,
        candidates: Sequence[Item],
        store_batch: Callable[[list[ImageRecord], np.ndarray], None],
        *,
        batch_size: int,
        workers: int | None = None,
        progress: Callable[[int], object] | None = None,
    ) -> int | None:
        """Fast GIL-free Rust file+BLAKE3+resize prefetcher into a double-buffered pinned ``uint8`` staging ring.

        Returns the number of stored images, or ``None`` if ``picurate_native`` is not installed (letting the caller
        fall back to ``run_pipeline``).
        """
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
        prefetcher = native.SiglipBatchPrefetcher(
            paths,
            seq_len=self.seq_len,
            batch_size=batch_size,
            decode_threads=workers or 0,
            io_threads=1,
            prefetch_batches=3,
        )

        patch_bytes = 16 * 16 * 3
        patches_ring = [
            torch.empty((batch_size, self.seq_len, patch_bytes), dtype=torch.uint8, pin_memory=is_cuda) for _ in range(2)
        ]
        coords_ring = [torch.empty((batch_size, self.seq_len, 2), dtype=torch.int32, pin_memory=is_cuda) for _ in range(2)]
        valid_ring = [torch.empty((batch_size, self.seq_len), dtype=torch.uint8, pin_memory=is_cuda) for _ in range(2)]
        cu_ring = [torch.empty((batch_size + 1,), dtype=torch.int32, pin_memory=is_cuda) for _ in range(2)]

        h2d_stream = torch.cuda.Stream(device=self.device) if is_cuda else None
        h2d_done = [torch.cuda.Event() for _ in range(2)] if is_cuda else None

        stored_total = 0
        in_flight: tuple[list[ImageRecord], Any] | None = None
        fallback_queue: list[tuple[Item, str, float, int, bytes]] = []
        slot = 0

        def drain_in_flight() -> None:
            nonlocal in_flight, stored_total
            if in_flight is None:
                return
            recs, out_tensor = in_flight
            in_flight = None
            vecs = out_tensor.float().cpu().numpy()
            store_batch(recs, vecs)
            stored_total += len(recs)

        try:
            with torch.no_grad():
                while True:
                    if is_cuda and h2d_done is not None:
                        h2d_done[slot].synchronize()
                    fetched = prefetcher.next_into(
                        patches_ring[slot].numpy(),
                        coords_ring[slot].numpy(),
                        valid_ring[slot].numpy(),
                    )
                    if fetched is None:
                        break
                    metas, grids, lengths, failures = fetched

                    for kind, idx, mtime, size, b3, msg in failures:
                        item = candidates[idx]
                        if kind == "io":
                            logger.warning("Skipping %s: %s", paths[idx], msg)
                            if progress is not None:
                                progress(1)
                        else:
                            fallback_queue.append((item, paths[idx], mtime, size, b3))

                    n = len(metas)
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
                        cu_np = cu_ring[slot].numpy()
                        cu_np[0] = 0
                        np.cumsum(lengths, dtype=np.int32, out=cu_np[1 : n + 1])

                        if is_cuda and h2d_stream is not None and h2d_done is not None:
                            with torch.cuda.stream(h2d_stream):
                                dev_p_u8 = patches_ring[slot][:n].to(self.device, non_blocking=True)
                                dev_c = coords_ring[slot][:n].to(self.device, dtype=torch.int64, non_blocking=True)
                                dev_v = valid_ring[slot][:n].to(self.device, dtype=torch.bool, non_blocking=True)
                                dev_cu = cu_ring[slot][: n + 1].to(self.device, non_blocking=True)
                                h2d_done[slot].record(h2d_stream)
                            torch.cuda.current_stream(self.device).wait_event(h2d_done[slot])
                            dev_patches = dev_p_u8.to(self.tdtype).mul_(1.0 / 127.5).sub_(1.0)
                        else:
                            dev_patches = patches_ring[slot][:n].to(self.tdtype).mul_(1.0 / 127.5).sub_(1.0)
                            dev_c = coords_ring[slot][:n].to(torch.int64)
                            dev_v = valid_ring[slot][:n].to(torch.bool)
                            dev_cu = cu_ring[slot][: n + 1].clone()

                        out = self._forward(
                            {
                                "patches": dev_patches,
                                "patch_coord": dev_c,
                                "patch_valid": dev_v,
                                "grids": list(grids),
                                "cu_seqlens": dev_cu,
                            }
                        )
                        # Commit the previous batch to SQLite while the GPU executes `out`.
                        drain_in_flight()
                        in_flight = (records, out)
                        if progress is not None:
                            progress(n)
                        slot ^= 1

                drain_in_flight()
        finally:
            prefetcher.close()

        if fallback_queue:
            fb_records: list[ImageRecord] = []
            fb_imgs: list[PIL.Image.Image] = []
            for item, fpath, mtime, size, b3 in fallback_queue:
                try:
                    with PIL.Image.open(fpath) as img:
                        fmt = img.format or os.path.splitext(item.path)[1].lstrip(".").upper()
                        rgb = canonicalize_pil_rgb(img, background=ALPHA_BG_GREY128)
                        w, h = rgb.size
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Skipping %s: %s", fpath, exc)
                    if progress is not None:
                        progress(1)
                    continue
                fb_records.append(ImageRecord(item.path, mtime, size, w, h, fmt, item.source_id, item.id, b3))
                fb_imgs.append(rgb)
                if len(fb_imgs) >= batch_size:
                    store_batch(fb_records, self.encode_pil_images(fb_imgs))
                    stored_total += len(fb_records)
                    fb_records.clear()
                    fb_imgs.clear()
                if progress is not None:
                    progress(1)
            if fb_imgs:
                store_batch(fb_records, self.encode_pil_images(fb_imgs))
                stored_total += len(fb_records)

        return stored_total

    def encode_images(self, preprocessed: Sequence[Preprocessed]) -> np.ndarray:
        """Encode already-preprocessed images synchronously. Returns an ``(N, D)`` float32 array."""
        return self.collect(self.submit(preprocessed))

    def encode_pil_images(self, images: Sequence[PIL.Image.Image]) -> np.ndarray:
        """Preprocess and encode PIL images in one batch (convenience for small inputs)."""
        if not images:
            return np.empty((0, 0), dtype=np.float32)
        return self.encode_images([self.preprocess(img) for img in images])

    def close(self) -> None:
        """Drop the model and free device memory."""
        torch = self._torch
        del self._forward
        del self.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


_PASSTHROUGH_FORMATS: dict[str, str] = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "BMP": "image/bmp",
}
_PASSTHROUGH_MAX_BYTES = 16 * 1024 * 1024
_MAX_UNCOMPRESSED_BMP_BYTES = 12 * 1024 * 1024
NativePreprocessed = tuple[bytes, str]


def _serialize_rgb_for_daemon(rgb: PIL.Image.Image) -> NativePreprocessed:
    """Serialize an RGB PIL image losslessly for ``picurate-cpu serve``: zero-compression BMP up to ~4 Mpx, and fast
    level-1 PNG above that so 24-64 Mpx conversions stay compact and well under ``--max-body-bytes``."""
    buf = io.BytesIO()
    if rgb.width * rgb.height * 3 <= _MAX_UNCOMPRESSED_BMP_BYTES:
        rgb.save(buf, format="BMP")
        return buf.getvalue(), "image/bmp"
    rgb.save(buf, format="PNG", compress_level=1)
    return buf.getvalue(), "image/png"


class _NativeImagePreprocess:
    """Worker preprocessor for ``picurate-cpu serve``: validates readability in the worker, reuses original compressed
    bytes for supported formats up to 16 MiB (decoded with identical EXIF + grey-128 alpha rules on the daemon), and
    otherwise serializes canonical RGB pixels losslessly."""

    def __call__(self, img: PIL.Image.Image) -> NativePreprocessed:
        fp = getattr(img, "fp", None)
        fmt = (img.format or "").upper()
        raw = fp.getvalue() if isinstance(fp, io.BytesIO) else None
        if raw is not None and fmt in _PASSTHROUGH_FORMATS and len(raw) <= _PASSTHROUGH_MAX_BYTES:
            img.load()
            return raw, _PASSTHROUGH_FORMATS[fmt]
        return _serialize_rgb_for_daemon(canonicalize_pil_rgb(img, background=ALPHA_BG_GREY128))


class NativeImageEncoder:
    """Encodes batches of images through a running ``picurate-cpu serve`` daemon over HTTP or a Unix domain socket.

    Queries ``/v1/models`` on startup to check that full SigLIP2 image weights are loaded with ``patch_budget == seq_len``
    and binds ``self.model_id`` to the daemon's precision-qualified ``bound_database_model_id``
    (``naflexvit_so400m_patch16_siglip.v2_webli:native-fp32@<seq_len>`` or ``...:native-w8a8+<isa>@<seq_len>``),
    preventing silent mixing of PyTorch FP16, native FP32 and native W8A8 embeddings of different ISA tiers in
    ``embeddings.sqlite``.
    """

    def __init__(self, endpoint: str, *, seq_len: int = default_seq_len):
        if seq_len < 1:
            raise ValueError("seq_len must be positive")
        self._serialize_rpc = False
        self._client = NativeDaemonClient(endpoint, on_slow_daemon=self._enable_serial_rpc)
        info = self._client.siglip_info(expected_seq_len=seq_len, require_image=True)
        self.endpoint = info.endpoint
        self.precision = info.precision
        self.encoder_dtype = info.dtype_name
        self.seq_len = info.patch_budget
        self.model_id = info.bound_database_model_id
        self.preprocess = _NativeImagePreprocess()
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="picurate-native-rpc")
        logger.info(
            "Connected to picurate-cpu daemon %s (%s, patch_budget=%d, model_id=%s)",
            self.endpoint,
            self.precision,
            self.seq_len,
            self.model_id,
        )

    def _enable_serial_rpc(self) -> None:
        self._serialize_rpc = True

    def get_preprocessor(self) -> _NativeImagePreprocess:
        return self.preprocess

    def submit(self, preprocessed: Sequence[NativePreprocessed]) -> concurrent.futures.Future[np.ndarray]:
        if not preprocessed:
            raise ValueError("Empty batch")
        batch = list(preprocessed)
        return self._pool.submit(self._client.encode_image_bytes, batch, normalize=False)

    def collect(self, pending: concurrent.futures.Future[np.ndarray]) -> np.ndarray:
        return pending.result()

    def encode_images(self, preprocessed: Sequence[NativePreprocessed]) -> np.ndarray:
        if not preprocessed:
            return np.empty((0, 0), dtype=np.float32)
        return self._client.encode_image_bytes(preprocessed, normalize=False)

    def encode_pil_images(self, images: Sequence[PIL.Image.Image]) -> np.ndarray:
        if not images:
            return np.empty((0, 0), dtype=np.float32)
        return self.encode_images([self.preprocess(img) for img in images])

    def _encode_with_fallback(
        self,
        batch_meta: list[tuple[ImageRecord, str, bytes, str, bool]],
    ) -> tuple[list[ImageRecord], np.ndarray]:
        payload = [(enc_bytes, mime) for _, _, enc_bytes, mime, _ in batch_meta]
        try:
            vecs = self._client.encode_image_bytes(payload, normalize=False)
            return [rec for rec, _, _, _, _ in batch_meta], vecs
        except NativeDaemonError as exc:
            if exc.status not in (400, 413):
                raise
            logger.warning(
                "picurate-cpu daemon rejected batch of %d images (%s); isolating per image",
                len(batch_meta),
                exc,
            )

        out_recs: list[ImageRecord] = []
        out_vecs: list[np.ndarray] = []
        for rec, fpath, enc_bytes, mime, was_passthrough in batch_meta:
            try:
                vec = self._client.encode_image_bytes([(enc_bytes, mime)], normalize=False)
                out_recs.append(rec)
                out_vecs.append(vec[0])
                continue
            except NativeDaemonError as exc:
                if exc.status not in (400, 413):
                    raise
                if not was_passthrough:
                    logger.warning("Skipping %s: %s", fpath, exc)
                    continue
            try:
                with PIL.Image.open(fpath) as img:
                    fb_bytes, fb_mime = _serialize_rgb_for_daemon(canonicalize_pil_rgb(img, background=ALPHA_BG_GREY128))
                vec = self._client.encode_image_bytes([(fb_bytes, fb_mime)], normalize=False)
                out_recs.append(rec)
                out_vecs.append(vec[0])
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping %s: %s", fpath, exc)

        if not out_vecs:
            return [], np.empty((0, 0), dtype=np.float32)
        return out_recs, np.stack(out_vecs, axis=0)

    def encode_candidates(
        self,
        roots: Roots,
        candidates: Sequence[Item],
        store_batch: Callable[[list[ImageRecord], np.ndarray], None],
        *,
        batch_size: int,
        workers: int | None = None,
        progress: Callable[[int], object] | None = None,
    ) -> int:
        """Stream candidate files to ``picurate-cpu serve`` with per-image error isolation so corrupt, exotic or
        oversized files are logged and skipped instead of aborting the whole batch."""
        if not candidates:
            return 0
        stored_total = 0
        max_pixels = self._client.limits.max_image_pixels
        in_flight: tuple[concurrent.futures.Future[tuple[list[ImageRecord], np.ndarray]], int] | None = None

        def drain() -> None:
            nonlocal in_flight, stored_total
            if in_flight is None:
                return
            fut, submitted = in_flight
            in_flight = None
            recs, vecs = fut.result()
            if recs:
                store_batch(recs, vecs)
                stored_total += len(recs)
            if progress is not None:
                progress(submitted)

        batch_meta: list[tuple[ImageRecord, str, bytes, str, bool]] = []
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

            try:
                with PIL.Image.open(io.BytesIO(raw)) as img:
                    fmt = (img.format or os.path.splitext(item.path)[1].lstrip(".")).upper()
                    w, h = exif_oriented_size(img)
                    if w <= 0 or h <= 0 or (max_pixels > 0 and w * h > max_pixels):
                        raise ValueError(f"image dimensions {w}x{h} exceed daemon limit ({max_pixels} pixels)")
                    if fmt in _PASSTHROUGH_FORMATS and len(raw) <= _PASSTHROUGH_MAX_BYTES:
                        enc_bytes, mime, passthrough = raw, _PASSTHROUGH_FORMATS[fmt], True
                    else:
                        rgb = canonicalize_pil_rgb(img, background=ALPHA_BG_GREY128)
                        w, h = rgb.size
                        enc_bytes, mime = _serialize_rgb_for_daemon(rgb)
                        passthrough = False
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping %s: %s", fpath, exc)
                if progress is not None:
                    progress(1)
                continue

            rec = ImageRecord(item.path, st.st_mtime, st.st_size, w, h, fmt, item.source_id, item.id, b3)
            batch_meta.append((rec, fpath, enc_bytes, mime, passthrough))
            eff_cap = min(
                batch_size,
                self._client._effective_sample_cap(per_sample_queue_bytes=self.seq_len * 768),
            )
            if len(batch_meta) >= eff_cap:
                submitted = len(batch_meta)
                fut = self._pool.submit(self._encode_with_fallback, batch_meta)
                batch_meta = []
                drain()
                in_flight = (fut, submitted)
                if self._serialize_rpc:
                    drain()

        if batch_meta:
            submitted = len(batch_meta)
            fut = self._pool.submit(self._encode_with_fallback, batch_meta)
            drain()
            in_flight = (fut, submitted)

        drain()
        return stored_total

    def close(self) -> None:
        # Nobody collects results any more (the run ended, failed or was interrupted). Without the cancel, a request
        # thread would wait for its timeout and retries before the command could exit.
        self._client.cancel()
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._client.close()


RgbPayload = tuple[int, int, bytes]


class _NativeRgbPreprocess:
    """Picklable PIL -> ``(width, height, rgb_bytes)`` adapter for ``calibrate`` / ``run_pipeline`` callers."""

    def __call__(self, img: PIL.Image.Image) -> RgbPayload:
        rgb = canonicalize_pil_rgb(img, background=ALPHA_BG_GREY128)
        return rgb.width, rgb.height, rgb.tobytes()


class NativeLocalImageEncoder:
    """In-process native Rust CPU SigLIP2 encoder backed by ``picurate_native.NativeSiglip2``.

    Uses 2 MiB THP NUMA-local weight replicas (``ram=True``) for batch ``dedupe`` / ``update-db`` runs and instant
    file-backed ``mmap`` (``ram=False``) for interactive ``picurate gui`` Culling queries. Shares the exact database
    ``model_id`` format (``naflexvit_so400m_patch16_siglip.v2_webli:native-fp32@<seq_len>`` or
    ``...:native-w8a8+<isa>@<seq_len>``) with ``picurate-cpu serve``. Nothing here imports PyTorch.
    """

    def __init__(
        self,
        model_dir: str,
        *,
        seq_len: int = default_seq_len,
        ram: bool = True,
        threads: int = 0,
        worker_groups: int = 0,
        isa: str = "auto",
    ):
        if seq_len < 1:
            raise ValueError("seq_len must be positive")
        native = _load_native_module()
        if native is None:
            raise RuntimeError(
                "picurate_native is not installed; install it from native/ with 'maturin develop --release' or use --native-endpoint"
            )
        self._engine = native.NativeSiglip2(
            model_dir,
            seq_len=seq_len,
            ram=ram,
            threads=threads,
            worker_groups=worker_groups,
            isa=isa,
        )
        if not self._engine.image_supported:
            raise ValueError(f"SigLIP2 model directory {model_dir!r} is text-only; image encoding needs full weights")
        self.model_dir = self._engine.model_dir
        self.precision = self._engine.precision
        self.encoder_dtype = self._engine.dtype_name
        self.seq_len = self._engine.seq_len
        self.model_id = self._engine.model_id
        self.preprocess = _NativeRgbPreprocess()
        logger.info(
            "Loaded in-process native SigLIP2 %s (%s, isa=%s, groups=%d, threads=%d, ram=%s, model_id=%s)",
            self.model_dir,
            self.precision,
            self._engine.isa,
            self._engine.num_worker_groups,
            self._engine.num_threads,
            ram,
            self.model_id,
        )

    @property
    def engine(self) -> Any:
        return self._engine

    def get_preprocessor(self) -> _NativeRgbPreprocess:
        return self.preprocess

    def submit(self, preprocessed: Sequence[RgbPayload]) -> np.ndarray:
        if not preprocessed:
            raise ValueError("Empty batch")
        return self._engine.encode_rgb_images(list(preprocessed), normalize=False)

    def collect(self, pending: np.ndarray) -> np.ndarray:
        return pending

    def encode_images(self, preprocessed: Sequence[RgbPayload]) -> np.ndarray:
        if not preprocessed:
            return np.empty((0, 0), dtype=np.float32)
        return self._engine.encode_rgb_images(list(preprocessed), normalize=False)

    def encode_pil_images(self, images: Sequence[PIL.Image.Image]) -> np.ndarray:
        if not images:
            return np.empty((0, 0), dtype=np.float32)
        return self.encode_images([self.preprocess(img) for img in images])

    def encode_texts(self, texts: Sequence[str], *, normalize: bool = False) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        return self._engine.encode_texts(list(texts), normalize=normalize)

    def encode_candidates(
        self,
        roots: Roots,
        candidates: Sequence[Item],
        store_batch: Callable[[list[ImageRecord], np.ndarray], None],
        *,
        batch_size: int,
        workers: int | None = None,
        progress: Callable[[int], object] | None = None,
    ) -> int:
        """Stream candidate files through Rust's sequential file+BLAKE3 reader, parallel AVX2 image preprocessor, and
        NUMA-pinned ``WorkerGroup`` inference replicas, falling back to Pillow only for exotic formats."""
        if not candidates:
            return 0
        paths = [item.file(roots) for item in candidates]
        stored_total = 0
        fallback_queue: list[tuple[Item, str, float, int, bytes]] = []

        streamer = self._engine.stream_files(paths, batch_size=batch_size, io_threads=1)
        try:
            for metas, vecs, failures in streamer:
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
                    store_batch(records, vecs)
                    stored_total += len(records)
                    if progress is not None:
                        progress(len(records))
        finally:
            streamer.close()

        if fallback_queue:
            fb_records: list[ImageRecord] = []
            fb_rgb: list[RgbPayload] = []
            for item, fpath, mtime, size, b3 in fallback_queue:
                try:
                    with PIL.Image.open(fpath) as img:
                        fmt = img.format or os.path.splitext(item.path)[1].lstrip(".").upper()
                        payload = self.preprocess(img)
                        w, h, _ = payload
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Skipping %s: %s", fpath, exc)
                    if progress is not None:
                        progress(1)
                    continue
                fb_records.append(ImageRecord(item.path, mtime, size, w, h, fmt, item.source_id, item.id, b3))
                fb_rgb.append(payload)
                if len(fb_rgb) >= batch_size:
                    store_batch(fb_records, self.encode_images(fb_rgb))
                    stored_total += len(fb_records)
                    fb_records.clear()
                    fb_rgb.clear()
                if progress is not None:
                    progress(1)
            if fb_rgb:
                store_batch(fb_records, self.encode_images(fb_rgb))
                stored_total += len(fb_records)

        return stored_total

    def close(self) -> None:
        pass


ImageEncoder = CLIPImageEncoder | NativeImageEncoder | NativeLocalImageEncoder


def _load_export(path: str, attention: str | None):
    """A ``clip-train export`` file: its ``name``, the patch budget it was trained with (0 if unknown) and the image
    tower with its ``image.*`` weights, on the CPU."""
    import torch
    from safetensors import safe_open

    from ..common.siglip_image import ImageTower

    with safe_open(path, "pt") as export:
        metadata = export.metadata() or {}
        state = {k[len("image.") :]: export.get_tensor(k) for k in export.keys() if k.startswith("image.")}
    name = metadata.get("name")
    if not name or not state:
        raise ValueError(f"{path} is not a clip-train export (no name or no image.* tensors)")
    with torch.device("meta"):
        tower = ImageTower(attention=attention)
    tower.load_state_dict(state, strict=True, assign=True)
    return name, int(metadata.get("seq_len", 0)), tower
