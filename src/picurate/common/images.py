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


def _parse_tiff_orientation_blob(tiff: bytes, *, allow_long: bool = False) -> int:
    if len(tiff) < 8:
        return 1
    if tiff[:4] == b"II\x2a\x00":
        endian = "<"
    elif tiff[:4] == b"MM\x00\x2a":
        endian = ">"
    else:
        return 1
    (ifd0_off,) = struct.unpack_from(endian + "I", tiff, 4)
    if ifd0_off + 2 > len(tiff):
        return 1
    (entry_count,) = struct.unpack_from(endian + "H", tiff, ifd0_off)
    base = ifd0_off + 2
    for idx in range(min(entry_count, 512)):
        off = base + idx * 12
        if off + 12 > len(tiff):
            break
        tag, ftype, count = struct.unpack_from(endian + "HHI", tiff, off)
        if tag == _EXIF_ORIENTATION_TAG:
            if count != 1:
                return 1
            if ftype == 3:
                (val,) = struct.unpack_from(endian + "H", tiff, off + 8)
            elif allow_long and ftype == 4:
                (val,) = struct.unpack_from(endian + "I", tiff, off + 8)
            else:
                return 1
            return val if 1 <= val <= 8 else 1
    return 1


def extract_canonical_orientation(img: PIL.Image.Image) -> int:
    """Return canonical EXIF Orientation ``1..8`` from the 4 standard binary EXIF fields only (`RI-07`).

    Reads ``img.info["exif"]`` (populated by Pillow solely from the first JPEG ``Exif\\0\\0`` APP1 segment,
    the last valid PNG ``eXIf`` chunk, or WebP ``EXIF`` when VP8X allows EXIF) with strict ``SHORT``
    ``count == 1``, never XMP or PNG ``Raw profile type exif`` text chunks. For TIFF, Pillow's
    ``TiffImageFile`` handles IFD0 tag ``0x0112`` directly during ``open`` / ``load``.
    """
    if getattr(img, "_tile_size", None) is not None:
        return 1
    exif_bytes = img.info.get("exif")
    if not isinstance(exif_bytes, bytes):
        return 1
    tiff = exif_bytes[6:] if exif_bytes.startswith(b"Exif\0\0") else exif_bytes
    return _parse_tiff_orientation_blob(tiff, allow_long=False)


def exif_oriented_size(img: PIL.Image.Image) -> tuple[int, int]:
    """Return ``(width, height)`` in EXIF-oriented visual coordinates without consuming ``img.fp``."""
    w, h = img.size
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
    try:
        import picurate_native
    except ImportError:
        return None
    if not hasattr(picurate_native, "decode_rgb_u8"):
        return None
    try:
        _w, _h, _fmt, arr = picurate_native.decode_rgb_u8(raw, alpha=alpha)
        return PIL.Image.fromarray(arr)
    except Exception:  # noqa: BLE001 - fall back to Pillow for >512 Mpx or truncated streams
        return None


def canonicalize_pil_rgb(img: PIL.Image.Image, *, background: int) -> PIL.Image.Image:
    """Convert an open PIL image into canonical EXIF-oriented 8-bit ``"RGB"``, matching Rust ``decode_image_with_policy``.

    * Applies EXIF Orientation ``1..8`` from the 4 standard binary EXIF fields (JPEG APP1, PNG ``eXIf``,
      WebP ``EXIF``, TIFF IFD0 ``0x0112``).
    * Scales 16-bit grayscale modes via ``(v * 255 + 32767) // 65535`` (with 16-bit ``tRNS`` color-key matching
      evaluated at full 16-bit depth before rounding), and delegates multi-channel 16-bit / TIFF ByteIO inputs
      to ``picurate_native.decode_rgb_u8`` when installed.
    * Expands alpha channels and ``tRNS`` color-key transparency (including 1/2/4-bit grayscale ``tRNS`` and
      partial-canvas first-frame GIFs) to RGBA and composites onto ``(background, background, background)``.
    """
    if not (0 <= background <= 255):
        raise ValueError(f"background must be in 0..255, got {background}")

    fp = getattr(img, "fp", None)
    fmt = (img.format or "").upper()
    png_obj = getattr(img, "png", None)
    png_rawmode = getattr(png_obj, "im_rawmode", None) if png_obj is not None else None
    if isinstance(fp, io.BytesIO) and (fmt == "TIFF" or (fmt == "PNG" and isinstance(png_rawmode, str) and "16" in png_rawmode)):
        native_img = _try_native_decode_rgb(fp.getvalue(), background)
        if native_img is not None:
            return native_img

    raw_transparency = img.info.get("transparency")
    gif_extent = getattr(img, "dispose_extent", None) if fmt == "GIF" else None
    orient = extract_canonical_orientation(img)
    img.load()
    if gif_extent is None and fmt == "GIF":
        gif_extent = getattr(img, "dispose_extent", None)
    method = _ORIENTATION_TRANSPOSE.get(orient)
    oriented = img.transpose(method) if method is not None else img.copy()
    transparency = oriented.info.get("transparency", raw_transparency)

    # Partial-canvas first-frame GIF (`RI-11`): pixels outside frame 0's image descriptor were never
    # painted and composite onto the stage background, matching web browsers and Rust `image` crate.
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

    # Scale sub-8-bit grayscale PNG `tRNS` keys to 8-bit (`RI-06`): Pillow expands 1/2/4-bit grayscale
    # pixels to `0..255` (`v * 255 // ((1 << bits) - 1)`) while leaving `info["transparency"]` unscaled.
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
    if draft_size is None and background in (ALPHA_BG_GREY128, ALPHA_BG_WHITE255):
        raw: bytes | None = None
        if isinstance(source, (str, os.PathLike)):
            with open(source, "rb") as f:
                raw = f.read()
        elif isinstance(source, io.BytesIO):
            raw = source.getvalue()
        if raw is not None:
            native_img = _try_native_decode_rgb(raw, background)
            if native_img is not None:
                return native_img
            with PIL.Image.open(io.BytesIO(raw)) as img:
                return canonicalize_pil_rgb(img, background=background)

    with PIL.Image.open(source) as img:
        if draft_size is not None:
            raw_w, raw_h = img.size
            out_w, out_h = exif_oriented_size(img)
            req_draft = (draft_size[1], draft_size[0]) if (out_w, out_h) != (raw_w, raw_h) and raw_w != raw_h else draft_size
            img.draft("RGB", req_draft)
        return canonicalize_pil_rgb(img, background=background)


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
        try:
            import picurate_native
        except ImportError:
            picurate_native = None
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
