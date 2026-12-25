"""Images on disk: which files count as images, how a directory is listed, how an image is identified, and the
metadata kept per image.

Every database keys an image by its item ID, derived with BLAKE3 from ``(source_id, relative path)``. A dataset
project creates a random ``source_id`` per source folder; a standalone image directory has the all-zero one, so both
go through the same code. The file is ``roots[source_id] / path``.
"""

from __future__ import annotations

import io
import logging
import os
import re
import struct
import sys
import zlib
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import PIL.Image
import PIL.ImageFile
from blake3 import blake3

logger = logging.getLogger(__name__)

# This is a tool for the user's own collection, not a server decoding untrusted uploads: behave like an image viewer.
# Pillow's defaults reject images above ~179 Mpixel ("decompression bomb") and files whose data ends early, both of
# which ordinary viewers display without complaint. These module globals apply to the process that imports this
# module; worker processes re-import it, so they inherit the same settings.
PIL.Image.MAX_IMAGE_PIXELS = None
PIL.ImageFile.LOAD_TRUNCATED_IMAGES = True

# Extensions Pillow knows how to open. Anything else in the image dir (sidecar .txt, .json, ...) is ignored silently.
IMAGE_EXTENSIONS = frozenset(ext for ext, fmt in PIL.Image.registered_extensions().items() if fmt in PIL.Image.OPEN)

# Canonical alpha/tRNS compositing backgrounds:
# - Mid-grey (128, 128, 128) for SigLIP2, EmbeddingGemma 2, pixel_check, and Curate duplicate comparison.
# - White (255, 255, 255) for PixAI Tagger and Dataset Editor.
ALPHA_BG_GREY128 = 128
ALPHA_BG_WHITE255 = 255
DECODE_POLICY_GREY128 = "rgb8-exif-grey128-v1"
DECODE_POLICY_WHITE255 = "rgb8-exif-white255-v1"

_native_import_warned = False


def load_native_module() -> Any | None:
    """Import optional ``picurate_native``. A missing installation returns ``None`` quietly; any other ``ImportError``
    (for example a broken binary or ABI mismatch) logs a warning once and returns ``None``."""
    global _native_import_warned
    try:
        import picurate_native

        return picurate_native
    except ModuleNotFoundError as exc:
        if exc.name == "picurate_native":
            return None
        if not _native_import_warned:
            _native_import_warned = True
            logger.warning("Failed to import picurate_native (%s); falling back to Python/Pillow", exc)
        return None
    except ImportError as exc:
        if not _native_import_warned:
            _native_import_warned = True
            logger.warning("Failed to import picurate_native (%s); falling back to Python/Pillow", exc)
        return None


_EXIF_ORIENTATION_TAG = 0x0112
_INTEGER_16_MODES = frozenset({"I;16", "I;16L", "I;16B", "I;16N", "I"})
_ALPHA_MODES = frozenset({"RGBA", "LA", "PA", "RGBa", "La"})
_SUB8_GRAY_RAWMODES: dict[str, int] = {"L;1": 1, "L;2": 2, "L;4": 4}
_ORIENTATION_TRANSPOSE: dict[int, PIL.Image.Transpose] = {
    2: PIL.Image.Transpose.FLIP_LEFT_RIGHT,
    3: PIL.Image.Transpose.ROTATE_180,
    4: PIL.Image.Transpose.FLIP_TOP_BOTTOM,
    5: PIL.Image.Transpose.TRANSPOSE,
    6: PIL.Image.Transpose.ROTATE_270,
    7: PIL.Image.Transpose.TRANSVERSE,
    8: PIL.Image.Transpose.ROTATE_90,
}
# The transposition that undoes each orientation: the two quarter turns undo each other, the rest undo themselves.
_ORIENTATION_UNDO: dict[int, PIL.Image.Transpose] = {
    **_ORIENTATION_TRANSPOSE,
    6: PIL.Image.Transpose.ROTATE_90,
    8: PIL.Image.Transpose.ROTATE_270,
}
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_EXIF_PREFIX = b"Exif\0\0"


# -- EXIF orientation from the file bytes ---------------------------------------------------------------------------
#
# These scanners are the Python statement of the rules in ``native/src/image/headers.rs``. Both decoders must rotate
# the same files, so the orientation comes from the bytes and not from what Pillow happened to parse: Pillow reads a
# PNG ``eXIf`` chunk behind the image data only while it decodes, skips chunk checksums, and has its own field rules.


def _tiff_ifd0_orientation(tiff: bytes, *, allow_long: bool) -> int | None:
    """Orientation ``1..8`` from IFD0 of a TIFF structure, or ``None`` if ``tiff`` has no readable TIFF header.

    The field counts only with count 1 and type ``SHORT`` (or ``LONG`` with ``allow_long``, for TIFF files). The last
    field that counts decides.
    """
    if len(tiff) < 8:
        return None
    if tiff[:2] == b"II":
        endian = "<"
    elif tiff[:2] == b"MM":
        endian = ">"
    else:
        return None
    magic, ifd0_off = struct.unpack_from(endian + "HI", tiff, 2)
    if magic != 42 or ifd0_off + 2 > len(tiff):
        return None
    (entry_count,) = struct.unpack_from(endian + "H", tiff, ifd0_off)
    orientation = 1
    for idx in range(min(entry_count, 512)):
        off = ifd0_off + 2 + idx * 12
        if off + 12 > len(tiff):
            break
        tag, ftype, count = struct.unpack_from(endian + "HHI", tiff, off)
        if tag != _EXIF_ORIENTATION_TAG or count != 1:
            continue
        if ftype == 3:
            (val,) = struct.unpack_from(endian + "H", tiff, off + 8)
        elif ftype == 4 and allow_long:
            (val,) = struct.unpack_from(endian + "I", tiff, off + 8)
        else:
            continue
        if 1 <= val <= 8:
            orientation = val
    return orientation


def _exif_block_orientation(block: bytes) -> int | None:
    """Orientation of an EXIF block as a container stores it, with or without the ``Exif\\0\\0`` prefix."""
    return _tiff_ifd0_orientation(block[6:] if block.startswith(_EXIF_PREFIX) else block, allow_long=False)


def _jpeg_orientation(raw: bytes) -> int:
    """Only the first ``Exif`` APP1 segment before the scan counts."""
    pos, size = 2, len(raw)
    while pos + 1 < size and raw[pos] == 0xFF:
        while pos < size and raw[pos] == 0xFF:
            pos += 1
        if pos >= size:
            break
        marker = raw[pos]
        pos += 1
        if marker == 0xD9:
            break
        if marker in (0x00, 0x01) or 0xD0 <= marker <= 0xD8:
            continue
        if pos + 2 > size:
            break
        seg_end = pos + int.from_bytes(raw[pos : pos + 2], "big")
        if seg_end < pos + 2 or seg_end > size or marker == 0xDA:
            break
        if marker == 0xE1 and raw[pos + 2 : pos + 8] == _EXIF_PREFIX:
            return _tiff_ifd0_orientation(raw[pos + 8 : seg_end], allow_long=False) or 1
        pos = seg_end
    return 1


def _png_orientation(raw: bytes) -> int:
    """The last ``eXIf`` chunk with a valid checksum counts, wherever it is in the file."""
    orientation, pos, size = 1, len(_PNG_SIGNATURE), len(raw)
    while pos + 8 <= size:
        chunk_type = raw[pos + 4 : pos + 8]
        data_end = pos + 8 + int.from_bytes(raw[pos : pos + 4], "big")
        if data_end + 4 > size:
            break
        if chunk_type == b"eXIf":
            if zlib.crc32(raw[pos + 4 : data_end]) == int.from_bytes(raw[data_end : data_end + 4], "big"):
                orientation = _exif_block_orientation(raw[pos + 8 : data_end]) or 1
        elif chunk_type == b"IEND":
            break
        pos = data_end + 4
    return orientation


def _webp_orientation(raw: bytes) -> int:
    """The first readable ``EXIF`` chunk counts, unless a ``VP8X`` header before the image data clears its EXIF flag."""
    pos, size = 12, len(raw)
    saw_image_header = False
    exif_allowed = True
    while pos + 8 <= size:
        chunk_type = raw[pos : pos + 4]
        chunk_len = int.from_bytes(raw[pos + 4 : pos + 8], "little")
        data_start = pos + 8
        data_end = data_start + chunk_len
        if data_end > size:
            break
        if not saw_image_header:
            if chunk_type == b"VP8X":
                saw_image_header = True
                exif_allowed = bool(chunk_len and raw[data_start] & 0x08)
            elif chunk_type in (b"VP8 ", b"VP8L"):
                saw_image_header = True
        if chunk_type == b"EXIF" and exif_allowed:
            orientation = _exif_block_orientation(raw[data_start:data_end])
            if orientation is not None:
                return orientation
        pos = data_end + (chunk_len & 1)
    return 1


def scan_exif_orientation(raw: bytes) -> int | None:
    """EXIF Orientation ``1..8`` of an encoded JPEG, PNG, WebP or TIFF file; ``None`` for any other container.

    A file of these four formats without a usable orientation field gives 1. XMP and text-chunk profiles never count.
    """
    if raw.startswith((b"II\x2a\x00", b"MM\x00\x2a")):
        return _tiff_ifd0_orientation(raw, allow_long=True) or 1
    if raw.startswith(b"\xff\xd8"):
        return _jpeg_orientation(raw)
    if raw.startswith(_PNG_SIGNATURE):
        return _png_orientation(raw)
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return _webp_orientation(raw)
    return None


def _encoded_bytes(img: PIL.Image.Image) -> bytes | None:
    """The encoded file behind an open image, or ``None`` if the image has no seekable file. The read position of the
    file is left where Pillow needs it."""
    fp = getattr(img, "fp", None)
    if fp is None:
        return None
    if isinstance(fp, io.BytesIO):
        return fp.getvalue()
    try:
        pos = fp.tell()
        fp.seek(0)
        try:
            raw = fp.read()
        finally:
            fp.seek(pos)
    except (AttributeError, OSError, ValueError):
        return None
    return raw if isinstance(raw, bytes) else None


def _orientations(img: PIL.Image.Image, raw: bytes | None) -> tuple[int, int]:
    """``(wanted, applied)``: the canonical orientation of ``img``, and the orientation Pillow itself applies to the
    pixels while it loads the image (TIFF only, by Pillow's own field rules; 1 for every other format)."""
    applied = 1
    pillow_orients = getattr(img, "_tile_size", None) is not None
    if pillow_orients:
        applied = img.getexif().get(_EXIF_ORIENTATION_TAG, 1)
        if applied not in _ORIENTATION_TRANSPOSE:
            applied = 1
    wanted = scan_exif_orientation(raw) if raw is not None else None
    if wanted is None:
        # Not one of the four scanned containers, or no file at hand: no Rust decoder takes part. A TIFF keeps what
        # Pillow applies; any other format uses the EXIF block Pillow extracted, under the same field rule.
        exif_bytes = img.info.get("exif")
        if pillow_orients:
            wanted = applied
        elif isinstance(exif_bytes, bytes):
            wanted = _exif_block_orientation(exif_bytes) or 1
        else:
            wanted = 1
    return wanted, applied


def _reorient(img: PIL.Image.Image, applied: int, wanted: int) -> PIL.Image.Image:
    """A copy of ``img``, whose pixels are in orientation ``applied``, turned to orientation ``wanted``."""
    if applied == wanted:
        return img.copy()
    undo = _ORIENTATION_UNDO.get(applied)
    if undo is not None:
        img = img.transpose(undo)
    method = _ORIENTATION_TRANSPOSE.get(wanted)
    return img.transpose(method) if method is not None else img.copy()


def extract_canonical_orientation(img: PIL.Image.Image) -> int:
    """Canonical EXIF Orientation ``1..8`` of an open image, by the rules of :func:`scan_exif_orientation`."""
    return _orientations(img, _encoded_bytes(img))[0]


def exif_oriented_size(img: PIL.Image.Image) -> tuple[int, int]:
    """Return ``(width, height)`` in EXIF-oriented visual coordinates without decoding the image."""
    # Pillow reports a TIFF in the orientation of its own rules; the stored size is in ``_tile_size``.
    w, h = getattr(img, "_tile_size", None) or img.size
    if extract_canonical_orientation(img) in (5, 6, 7, 8):
        return h, w
    return w, h


def _try_native_decode_rgb(raw: bytes, background: int) -> PIL.Image.Image | None:
    if background == ALPHA_BG_GREY128:
        alpha = "grey128"
    elif background == ALPHA_BG_WHITE255:
        alpha = "white255"
    else:
        return None
    picurate_native = load_native_module()
    if picurate_native is None or not hasattr(picurate_native, "decode_rgb_u8"):
        return None
    try:
        _w, _h, _fmt, arr = picurate_native.decode_rgb_u8(raw, alpha=alpha)
        return PIL.Image.fromarray(arr)
    except Exception:  # noqa: BLE001 - fall back to Pillow for >512 Mpx or truncated streams
        return None


# -- 16-bit colour and alpha samples --------------------------------------------------------------------------------

# ``(v * 255 + 32767) // 65535`` for every 16-bit sample value.
_SCALE_16_TO_8 = ((np.arange(65536, dtype=np.uint32) * 255 + 32767) // 65535).astype(np.uint8)


def _tile_rawmode(tile: Any) -> str | None:
    args = tile.args
    rawmode = args if isinstance(args, str) else args[0] if isinstance(args, tuple) and args else None
    return rawmode if isinstance(rawmode, str) else None


def _read_samples_16(raw: bytes, img: PIL.Image.Image) -> tuple[np.ndarray, str] | None:
    """Full 16-bit samples of a 16-bit RGB, RGBA or grey+alpha image, as ``(array[h, w, channels], layout)``.

    ``layout`` is ``"RGB"``, ``"RGBA"``, ``"RGBa"`` (colour premultiplied by alpha) or ``"LA"``. Returns ``None`` for
    every other image, which Pillow decodes without loss.

    Pillow has no image mode for these samples and keeps one byte of each: the high byte for the raw mode of the
    file, the low byte for the raw mode of the opposite byte order. Two decodes of the file give both halves.
    """
    rawmodes = {_tile_rawmode(tile) for tile in img.tile}
    if len(rawmodes) != 1:
        return None
    base, _, depth = (rawmodes.pop() or "").partition(";")
    if base not in ("RGB", "RGBA", "RGBa", "LA") or depth not in ("16B", "16L", "16N"):
        return None
    big_endian = depth == "16B" or (depth == "16N" and sys.byteorder == "big")

    def decode(rawmode: str) -> np.ndarray:
        with PIL.Image.open(io.BytesIO(raw)) as half:
            half.tile = [
                tile._replace(args=rawmode if isinstance(tile.args, str) else (rawmode, *tile.args[1:])) for tile in half.tile
            ]
            half.load()
            return np.asarray(half).astype(np.uint16)

    try:
        if base == "LA":
            # No raw mode selects the low bytes of grey+alpha samples. Four plain bytes per pixel are the two bytes
            # of the grey sample and the two bytes of the alpha sample.
            pairs = decode("RGBA")
            high, low = (pairs[..., 0::2], pairs[..., 1::2]) if big_endian else (pairs[..., 1::2], pairs[..., 0::2])
        else:
            unpacked = "RGB" if base == "RGB" else "RGBA"
            high = decode(f"{unpacked};16{'B' if big_endian else 'L'}")
            low = decode(f"{unpacked};16{'L' if big_endian else 'B'}")
    except Exception:  # noqa: BLE001 - a Pillow build without these raw modes decodes the high bytes only
        return None
    channels = {"RGB": 3, "RGBA": 4, "RGBa": 4, "LA": 2}[base]
    if high.ndim != 3 or high.shape[2] != channels or low.shape != high.shape:
        return None
    return (high << 8) | low, base


def _samples_16_to_rgb8(samples: np.ndarray, layout: str, key: Any, background: int) -> np.ndarray:
    """8-bit RGB from 16-bit samples: a transparent colour ``key`` is compared at 16 bits, every sample is rounded to
    8 bits, and alpha is composited onto ``background`` in the integer arithmetic of the Rust decoder."""
    rounded = _SCALE_16_TO_8[samples]
    if layout == "RGB":
        if isinstance(key, tuple) and len(key) == 3 and all(isinstance(k, int) and 0 <= k <= 65535 for k in key):
            rounded[(samples == np.array(key, dtype=np.uint16)).all(axis=2)] = background
        return rounded
    # Every product below is at most 255 * 255, so 16 bits hold it.
    colour = rounded[..., :-1].astype(np.uint16)
    alpha = rounded[..., -1:].astype(np.uint16)
    if layout == "RGBa":
        colour = np.minimum(colour * 255 // np.maximum(alpha, 1), 255)
    out = ((colour * alpha + background * (255 - alpha) + 127) // 255).astype(np.uint8)
    return np.repeat(out, 3, axis=2) if out.shape[2] == 1 else out


def canonicalize_pil_rgb(img: PIL.Image.Image, *, background: int) -> PIL.Image.Image:
    """Convert an open PIL image into canonical EXIF-oriented 8-bit ``"RGB"``, matching Rust ``decode_image_with_policy``.

    * Applies EXIF Orientation ``1..8`` from the 4 standard binary EXIF fields (JPEG APP1, PNG ``eXIf``,
      WebP ``EXIF``, TIFF IFD0 ``0x0112``), read from the file bytes (:func:`scan_exif_orientation`).
    * Scales 16-bit samples via ``(v * 255 + 32767) // 65535``, with a 16-bit ``tRNS`` colour key compared at full
      depth before rounding. TIFF and 16-bit PNG files go to ``picurate_native.decode_rgb_u8`` if it is installed
      and accepts the file.
    * Expands alpha channels and ``tRNS`` color-key transparency (including 1/2/4-bit grayscale ``tRNS`` and
      partial-canvas first-frame GIFs) to RGBA and composites onto ``(background, background, background)``.

    The result is the same whether the image was opened from a path, a file object or bytes. An image without a
    file behind it (built in memory, or already loaded and closed) is converted from what Pillow holds.
    """
    return _canonicalize(img, background, _encoded_bytes(img), try_native=True)


def _canonicalize(img: PIL.Image.Image, background: int, raw: bytes | None, *, try_native: bool) -> PIL.Image.Image:
    if not (0 <= background <= 255):
        raise ValueError(f"background must be in 0..255, got {background}")

    fmt = (img.format or "").upper()
    png_obj = getattr(img, "png", None)
    png_rawmode = getattr(png_obj, "im_rawmode", None) if png_obj is not None else None
    deep = fmt == "TIFF" or (fmt == "PNG" and isinstance(png_rawmode, str) and "16" in png_rawmode)
    if deep and raw is not None and try_native:
        native_img = _try_native_decode_rgb(raw, background)
        if native_img is not None:
            return native_img

    raw_transparency = img.info.get("transparency")
    gif_extent = getattr(img, "dispose_extent", None) if fmt == "GIF" else None
    wanted, applied = _orientations(img, raw)
    if deep and raw is not None:
        deep_samples = _read_samples_16(raw, img)
        if deep_samples is not None:
            samples, layout = deep_samples
            rgb8 = _samples_16_to_rgb8(samples, layout, raw_transparency, background)
            return _reorient(PIL.Image.fromarray(rgb8), applied, wanted)

    img.load()
    if gif_extent is None and fmt == "GIF":
        gif_extent = getattr(img, "dispose_extent", None)
    method = _ORIENTATION_TRANSPOSE.get(wanted)
    oriented = _reorient(img, applied, wanted)
    transparency = oriented.info.get("transparency", raw_transparency)

    # Partial-canvas first-frame GIF: pixels outside frame 0's image descriptor were never painted and composite
    # onto the stage background, matching web browsers and Rust `image` crate.
    if fmt == "GIF" and isinstance(gif_extent, tuple) and len(gif_extent) == 4:
        x0, y0, x1, y1 = gif_extent
        if (x0, y0, x1, y1) != (0, 0, img.width, img.height):
            rgba_arr = np.asarray(img.convert("RGBA")).copy()
            mask = np.zeros((img.height, img.width), dtype=bool)
            mask[max(0, y0) : min(img.height, y1), max(0, x0) : min(img.width, x1)] = True
            rgba_arr[~mask, 3] = 0
            rgba_img = PIL.Image.fromarray(rgba_arr)
            if method is not None:
                rgba_img = rgba_img.transpose(method)
            canvas = PIL.Image.new("RGBA", rgba_img.size, (background, background, background, 255))
            return PIL.Image.alpha_composite(canvas, rgba_img).convert("RGB")

    # Scale sub-8-bit grayscale PNG `tRNS` keys to 8-bit: Pillow expands 1/2/4-bit grayscale pixels to `0..255`
    # (`v * 255 // ((1 << bits) - 1)`) while leaving `info["transparency"]` unscaled.
    if oriented.mode == "L" and isinstance(transparency, int) and isinstance(png_rawmode, str):
        bits = _SUB8_GRAY_RAWMODES.get(png_rawmode)
        if bits is not None:
            max_sample = (1 << bits) - 1
            if 0 <= transparency <= max_sample:
                transparency = (transparency * 255) // max_sample
                oriented.info["transparency"] = transparency
            else:
                transparency = None
                oriented.info.pop("transparency", None)

    if oriented.mode == "RGB" and transparency is None:
        return oriented

    if oriented.mode in _INTEGER_16_MODES:
        arr = np.asarray(oriented, dtype=np.int64)
        u8 = ((np.clip(arr, 0, 65535) * 255 + 32767) // 65535).astype(np.uint8)
        if isinstance(transparency, int):
            u8 = np.where(arr == transparency, np.uint8(background), u8)
        rgb_arr = np.repeat(u8[:, :, None], 3, axis=2)
        return PIL.Image.fromarray(rgb_arr)

    if oriented.mode in _ALPHA_MODES or transparency is not None:
        if "transparency" not in oriented.info and transparency is not None:
            oriented.info["transparency"] = transparency
        rgba = oriented.convert("RGBA")
        canvas = PIL.Image.new("RGBA", rgba.size, (background, background, background, 255))
        return PIL.Image.alpha_composite(canvas, rgba).convert("RGB")

    return oriented.convert("RGB")


def load_canonical_rgb(
    source: Any,
    *,
    background: int,
    draft_size: tuple[int, int] | None = None,
) -> PIL.Image.Image:
    """Open ``source`` (path or file-like object) and decode to canonical EXIF-oriented 8-bit ``"RGB"``."""
    raw: bytes | None = None
    if isinstance(source, (str, os.PathLike)):
        with open(source, "rb") as f:
            raw = f.read()
    elif isinstance(source, io.BytesIO):
        raw = source.getvalue()
    tried_native = False
    if raw is not None:
        if draft_size is None:
            native_img = _try_native_decode_rgb(raw, background)
            if native_img is not None:
                return native_img
            tried_native = True
        source = io.BytesIO(raw)

    with PIL.Image.open(source) as img:
        if draft_size is not None:
            raw_w, raw_h = img.size
            out_w, out_h = exif_oriented_size(img)
            req_draft = (draft_size[1], draft_size[0]) if (out_w, out_h) != (raw_w, raw_h) and raw_w != raw_h else draft_size
            img.draft("RGB", req_draft)
        return _canonicalize(img, background, raw if raw is not None else _encoded_bytes(img), try_native=not tried_native)


def is_hidden(name: str) -> bool:
    return name.startswith(".")


def _is_valid_utf8(text: str) -> bool:
    try:
        text.encode("utf-8")
        return True
    except UnicodeEncodeError:
        return False


def _glob_regex(pattern: str) -> str:
    out, i = [], 0
    while i < len(pattern):
        c = pattern[i]
        if pattern.startswith("**", i):
            out.append(".*")
            i += 2
            continue
        if c == "*":
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "[" and (end := pattern.find("]", i + 2)) != -1:
            body = pattern[i + 1 : end]
            out.append("[" + ("^" + body[1:] if body[0] in "!^" else body).replace("\\", "\\\\") + "]")
            i = end + 1
            continue
        else:
            out.append(re.escape(c))
        i += 1
    return "".join(out)


@dataclass(slots=True, frozen=True)
class FilterRule:
    include: bool
    pattern: str
    regex: re.Pattern
    dir_only: bool


class PathFilter:
    """rsync-style include/exclude rules over paths relative to a source folder. The first rule that matches decides;
    a path no rule matches is included. An excluded directory is not descended into.

    * A pattern without ``/`` matches the last path component (``*.tmp``); one with ``/`` or ``**`` matches the whole
      path, or with a leading ``/`` only from the folder's root (``/raw/``).
    * ``*`` matches within a component, ``**`` across them, ``?`` one character, ``[...]`` a class.
    * A trailing ``/`` matches directories only; a trailing ``/***`` matches a directory and everything in it.
    """

    def __init__(self, rules: Iterable[tuple[str, str]] = ()):
        self.rules = [self._compile(sign, pattern) for sign, pattern in rules]

    @staticmethod
    def _compile(sign: str, pattern: str) -> FilterRule:
        if sign not in "+-" or len(sign) != 1 or not pattern:
            raise ValueError(f"Invalid filter rule: {sign} {pattern}")
        body, contents = pattern, False
        if body.endswith("/***"):
            body, contents = body[:-4], True
        dir_only = body.endswith("/") and not contents
        body = body.rstrip("/")
        anchored = body.startswith("/")
        regex = _glob_regex(body.lstrip("/")) + ("(?:/.*)?" if contents else "")
        return FilterRule(sign == "+", pattern, re.compile(("^" if anchored else "(?:^|.*/)") + regex + "$"), dir_only)

    @staticmethod
    def parse(line: str) -> tuple[str, str]:
        """``"- *.tmp"`` -> ``("-", "*.tmp")``, as rsync's ``--filter`` writes rules."""
        sign, _, pattern = line.strip().partition(" ")
        PathFilter._compile(sign, pattern.strip())
        return sign, pattern.strip()

    def __bool__(self) -> bool:
        return bool(self.rules)

    def included(self, relative_path: str, *, is_dir: bool = False) -> bool:
        for rule in self.rules:
            if (is_dir or not rule.dir_only) and rule.regex.match(relative_path):
                return rule.include
        return True


def walk_directory_relative(
    directory: str, *, include_hidden: bool = False, path_filter: PathFilter | None = None
) -> Iterator[str]:
    """Yield file paths relative to ``directory``, depth first.

    Unless ``include_hidden``, hidden files and directories (dot names) are skipped: build output, caches, VCS
    metadata and macOS ``._*`` sidecars live there, rarely pictures anyone meant to include. ``path_filter`` drops
    files and prunes directories it excludes.
    """
    for root, dirs, files in os.walk(directory):
        base = os.path.relpath(root, directory)
        base = "" if base == "." else base + "/"
        kept_dirs: list[str] = []
        for d in dirs:
            if not _is_valid_utf8(d):
                logger.warning("Skipping non-UTF-8 directory inside %s: %r", directory, base + d)
                continue
            if not include_hidden and is_hidden(d):
                continue
            if path_filter and not path_filter.included(base + d, is_dir=True):
                continue
            kept_dirs.append(d)
        dirs[:] = kept_dirs
        for file in files:
            if not _is_valid_utf8(file):
                logger.warning("Skipping non-UTF-8 file inside %s: %r", directory, base + file)
                continue
            if not (include_hidden or not is_hidden(file)):
                continue
            if path_filter and not path_filter.included(base + file):
                continue
            if not os.path.isfile(os.path.join(root, file)):
                continue
            yield base + file


def list_directory_relative(
    directory: str, *, recursive: bool, include_hidden: bool = False, path_filter: PathFilter | None = None
) -> Iterator[str]:
    """The files directly in ``directory``, or with ``recursive`` everything below it (see
    :func:`walk_directory_relative`), as paths relative to it. Hidden ones are skipped unless ``include_hidden``,
    and ones ``path_filter`` excludes always."""
    if recursive:
        yield from walk_directory_relative(directory, include_hidden=include_hidden, path_filter=path_filter)
        return
    for entry in os.scandir(directory):
        if not entry.is_file():
            continue
        if not _is_valid_utf8(entry.name):
            logger.warning("Skipping non-UTF-8 file inside %s: %r", directory, entry.name)
            continue
        if not (include_hidden or not is_hidden(entry.name)):
            continue
        if not path_filter or path_filter.included(entry.name):
            yield entry.name


def is_image_path(relative_path: str) -> bool:
    return os.path.splitext(relative_path)[1].lower() in IMAGE_EXTENSIONS


def standalone_items(directory: str, *, recursive: bool = True, include_hidden: bool = False) -> list[Item]:
    """The images of a standalone directory (see :func:`list_directory_relative`), sorted by path."""
    if os.path.isdir(directory):
        picurate_native = load_native_module()
        if picurate_native is not None and hasattr(picurate_native, "list_image_files"):
            rows = picurate_native.list_image_files(
                directory,
                recursive=recursive,
                include_hidden=include_hidden,
                extensions=list(IMAGE_EXTENSIONS),
            )
            return [Item.standalone(rel) for rel, _size, _mtime_ns in rows]
    rels = list_directory_relative(directory, recursive=recursive, include_hidden=include_hidden)
    return [Item.standalone(rel) for rel in sorted(r for r in rels if is_image_path(r))]


# The source of a standalone image directory; never generated for a project source.
STANDALONE_SOURCE = bytes(32)
ITEM_ID_CONTEXT = "picurate item_id v1"

# Source folder of every source_id an image list refers to.
Roots = Mapping[bytes, str]


def item_id(source_id: bytes, relative_path: str) -> bytes:
    data = source_id + b"\0" + relative_path.encode("utf-8", "surrogateescape")
    return blake3(data, derive_key_context=ITEM_ID_CONTEXT).digest()


def file_digest(path) -> bytes:
    """BLAKE3 of a file's contents, read sequentially (parallel reads would make spinning disks seek)."""
    hasher = blake3()
    with open(path, "rb") as stream:
        while chunk := stream.read(1 << 20):
            hasher.update(chunk)
    return hasher.digest()


def standalone_roots(image_dir: str) -> dict[bytes, str]:
    return {STANDALONE_SOURCE: image_dir}


@dataclass(slots=True, frozen=True)
class Item:
    """One image to process: its ID and where it is (``roots[source_id] / path``)."""

    id: bytes
    source_id: bytes
    path: str

    @classmethod
    def standalone(cls, relative_path: str) -> Item:
        return cls(item_id(STANDALONE_SOURCE, relative_path), STANDALONE_SOURCE, relative_path)

    def file(self, roots: Roots) -> str:
        return os.path.join(roots[self.source_id], self.path)


@dataclass(slots=True, frozen=True)
class ImageRecord:
    """Metadata of one image as observed when it was read (and as the databases store it). Without an explicit
    ``id`` the record is of a standalone directory and the ID is derived from ``source_id`` and ``path``."""

    path: str  # relative to the source folder
    mtime: float
    size: int
    width: int
    height: int
    format: str  # PIL format name: "JPEG", "PNG", "GIF", "WEBP", ...
    source_id: bytes = STANDALONE_SOURCE
    id: bytes = field(default=b"")
    blake3: bytes | None = None  # of the file's contents, when it was read whole

    def __post_init__(self) -> None:
        if not self.id:
            object.__setattr__(self, "id", item_id(self.source_id, self.path))

    @property
    def item(self) -> Item:
        return Item(self.id, self.source_id, self.path)

    def file(self, roots: Roots) -> str:
        return os.path.join(roots[self.source_id], self.path)

    @property
    def pixels(self) -> int:
        return self.width * self.height
