from __future__ import annotations

import functools
import io
import os
import struct
import tempfile
import unittest
import warnings
import zlib
from pathlib import Path
from unittest import mock

import numpy as np
import PIL.Image

from picurate.common import images
from picurate.common.images import (
    ALPHA_BG_GREY128,
    ALPHA_BG_WHITE255,
    Item,
    canonicalize_pil_rgb,
    exif_oriented_size,
    load_canonical_rgb,
)
from picurate.common.pipeline import _load_image
from picurate.dedupe import pixel_check as pc
from picurate.dedupe.encoder import _NaFlexPreprocess, _NativeImagePreprocess
from picurate.tagger.model import TaggerPreprocess
from picurate.tagger.tagger import _RemoteTaggerPreprocess

try:
    import picurate_native
except ImportError:
    picurate_native = None

BACKGROUNDS = ((ALPHA_BG_GREY128, "grey128"), (ALPHA_BG_WHITE255, "white255"))
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@functools.cache
def _stale_extension_note() -> str:
    """Text for a failure message if the loaded extension is older than the Rust sources next to these tests.

    A Rust result that differs from the expectation is then most probably a build that predates the sources. The
    extension has no build identifier, so the file times are the only evidence, and the test still fails.
    """
    try:
        module_dir = Path(picurate_native.__file__).parent
        built = max(lib.stat().st_mtime for lib in module_dir.glob("*.so"))
        newest_source = max(src.stat().st_mtime for src in (Path(__file__).parents[1] / "native" / "src").rglob("*.rs"))
    except (OSError, ValueError):
        return ""
    return f" (the picurate_native in {module_dir} is older than native/src: build it again)" if built < newest_source else ""


def _png_chunk(ctype: bytes, data: bytes, *, bad_crc: bool = False) -> bytes:
    crc = zlib.crc32(ctype + data) ^ (0xFFFFFFFF if bad_crc else 0)
    return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)


def _png(width: int, height: int, bit_depth: int, color_type: int, scanlines: bytes, *extra: bytes) -> bytes:
    """A PNG whose chunks between ``IHDR`` and ``IDAT`` are ``extra``. ``scanlines`` has the filter bytes."""
    ihdr = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    return (
        PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + b"".join(extra)
        + _png_chunk(b"IDAT", zlib.compress(scanlines))
        + _png_chunk(b"IEND", b"")
    )


def _rgb8_png(arr: np.ndarray, *, before_idat: bytes = b"", after_idat: bytes = b"") -> bytes:
    scanlines = b"".join(b"\x00" + row.tobytes() for row in arr)
    png = _png(arr.shape[1], arr.shape[0], 8, 2, scanlines, before_idat)
    return png[:-12] + after_idat + png[-12:]


def _bad_idat_crc(png: bytes) -> bytes:
    bad = bytearray(png)
    bad[-13] ^= 0xFF  # last CRC byte of the IDAT chunk, in front of the 12-byte IEND chunk
    return bytes(bad)


def _tiff_structure(fields: list[tuple[int, int, list[int]]], strip: bytes = b"", *, big_endian: bool = False) -> bytes:
    """A TIFF header and IFD0 from ``(tag, type, values)`` fields, followed by ``strip``. A field with tag 273
    (StripOffsets) gets the offset of ``strip``."""
    e = ">" if big_endian else "<"
    data_off = 8 + 2 + 12 * len(fields) + 4
    packed = [(tag, typ, len(vals), struct.pack(e + {1: "B", 3: "H", 4: "I"}[typ] * len(vals), *vals)) for tag, typ, vals in fields]
    strip_off = data_off + sum(len(value) + (len(value) & 1) for *_, value in packed if len(value) > 4)
    ifd = struct.pack(e + "H", len(fields))
    overflow = b""
    for tag, typ, count, value in packed:
        if tag == 273:
            value = struct.pack(e + "I", strip_off)
        if len(value) > 4:
            ifd += struct.pack(e + "HHII", tag, typ, count, data_off + len(overflow))
            overflow += value + b"\0" * (len(value) & 1)
        else:
            ifd += struct.pack(e + "HHI", tag, typ, count) + value.ljust(4, b"\0")
    return (b"MM\x00\x2a" if big_endian else b"II\x2a\x00") + struct.pack(e + "I", 8) + ifd + bytes(4) + overflow + strip


def _exif(orient: int, *, big_endian: bool = False, field: tuple[int, int] = (3, 1)) -> bytes:
    """An EXIF block whose orientation field has type and count ``field``, with the ``Exif\\0\\0`` prefix."""
    return b"Exif\0\0" + _tiff_structure([(0x0112, field[0], [orient] * field[1])], big_endian=big_endian)


def _tiff(
    width: int,
    height: int,
    bits: int,
    samples: int,
    strip: bytes,
    *,
    big_endian: bool = False,
    compression: int = 1,
    photometric: int = 2,
    orientation: tuple[int, list[int]] | None = None,
    extra_samples: int | None = None,
    describe_samples: bool = True,
) -> bytes:
    """A single-strip TIFF. ``orientation`` is ``(type, values)`` of tag 274."""
    fields = [(256, 3, [width]), (257, 3, [height])]
    if describe_samples:
        fields.append((258, 3, [bits] * samples))
    fields += [(259, 3, [compression]), (262, 3, [photometric]), (273, 4, [0])]
    if orientation is not None:
        fields.append((274, *orientation))
    if describe_samples:
        fields.append((277, 3, [samples]))
    fields += [(278, 3, [height]), (279, 4, [len(strip)])]
    if extra_samples is not None:
        fields.append((338, 3, [extra_samples]))
    return _tiff_structure(fields, strip, big_endian=big_endian)


def _riff_chunks(webp: bytes) -> list[tuple[bytes, bytes]]:
    chunks, pos = [], 12
    while pos + 8 <= len(webp):
        size = struct.unpack_from("<I", webp, pos + 4)[0]
        chunks.append((webp[pos : pos + 4], webp[pos + 8 : pos + 8 + size]))
        pos += 8 + size + (size & 1)
    return chunks


def _webp(chunks: list[tuple[bytes, bytes]]) -> bytes:
    body = b"".join(cid + struct.pack("<I", len(data)) + data + b"\0" * (len(data) & 1) for cid, data in chunks)
    return b"RIFF" + struct.pack("<I", len(body) + 4) + b"WEBP" + body


def _lossless_webp(arr: np.ndarray, **save_args) -> bytes:
    buf = io.BytesIO()
    PIL.Image.fromarray(arr).save(buf, format="WEBP", lossless=True, **save_args)
    return buf.getvalue()


def _jpeg(arr: np.ndarray, **save_args) -> bytes:
    buf = io.BytesIO()
    PIL.Image.fromarray(arr).save(buf, format="JPEG", quality=100, subsampling=0, **save_args)
    return buf.getvalue()


def _inverse_exif_transform(arr: np.ndarray, orient: int) -> np.ndarray:
    """Produce the stored raster array that decodes back to ``arr`` when EXIF Orientation ``orient`` is applied."""
    if orient == 1:
        return arr.copy()
    if orient == 2:
        return arr[:, ::-1, :].copy()
    if orient == 3:
        return arr[::-1, ::-1, :].copy()
    if orient == 4:
        return arr[::-1, :, :].copy()
    if orient == 5:
        return np.transpose(arr, (1, 0, 2)).copy()
    if orient == 6:
        # Applying Orientation 6 rotates 90 CW; inverse is 90 CCW (np.rot90 k=1).
        return np.rot90(arr, k=1).copy()
    if orient == 7:
        return np.transpose(arr, (1, 0, 2))[::-1, ::-1, :].copy()
    if orient == 8:
        # Applying Orientation 8 rotates 90 CCW; inverse is 90 CW (np.rot90 k=3).
        return np.rot90(arr, k=3).copy()
    raise ValueError(orient)


def _asymmetric_pattern(w: int = 24, h: int = 16) -> np.ndarray:
    """Asymmetric RGB8 pattern where every pixel has distinct spatial coordinates."""
    y, x = np.mgrid[0:h, 0:w]
    r = (x * 9 + y * 3 + 17).astype(np.uint8)
    g = (x * 5 + y * 11 + 43).astype(np.uint8)
    b = ((x ^ y) * 7 + 90).astype(np.uint8)
    return np.stack([r, g, b], axis=2)


def _quadrants() -> np.ndarray:
    """24x16 picture of four flat 12x8 quadrants: a JPEG without chroma subsampling keeps it within a few levels."""
    quad = np.zeros((16, 24, 3), dtype=np.uint8)
    quad[:8, :12] = [220, 30, 30]
    quad[:8, 12:] = [30, 210, 40]
    quad[8:, :12] = [30, 60, 220]
    quad[8:, 12:] = [230, 210, 30]
    return quad


# The decode policy, written out independently of both decoders.
def _round16(v: int) -> int:
    return (v * 255 + 32767) // 65535


def _blend(colour: int, alpha: int, bg: int) -> int:
    return (colour * alpha + bg * (255 - alpha) + 127) // 255


def _unpremultiply(colour: int, alpha: int) -> int:
    return min(255, colour * 255 // alpha) if alpha else 0


def _round16_array(samples: np.ndarray) -> np.ndarray:
    return ((samples.astype(np.uint32) * 255 + 32767) // 65535).astype(np.uint8)


def _row(*pixels) -> np.ndarray:
    """One image row from RGB tuples or grey levels."""
    return np.array([[p if isinstance(p, tuple) else (p, p, p) for p in pixels]], dtype=np.uint8)


class CanonicalDecodeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name

    def assert_decodes_to(self, blob: bytes, expected: np.ndarray, *, background: int = ALPHA_BG_GREY128, tolerance: int = 0):
        """Every decoder and every entry point gives ``expected`` for ``blob``.

        The Pillow reference code runs with the native decoder switched off: that is what a host without the
        extension computes, and what every file the Rust decoder refuses gets. It is compared with the expectation
        and not with the Rust result, so a shared mistake cannot hide.
        """

        def check(label: str, got) -> None:
            got = np.asarray(got)
            self.assertEqual(got.shape, expected.shape, label)
            if tolerance:
                self.assertLessEqual(int(np.abs(got.astype(np.int16) - expected.astype(np.int16)).max()), tolerance, label)
            else:
                np.testing.assert_array_equal(got, expected, err_msg=label)

        path = os.path.join(self.tmp, "image")
        with open(path, "wb") as f:
            f.write(blob)
        with mock.patch.object(images, "_try_native_decode_rgb", return_value=None):
            check("Pillow path, from bytes", load_canonical_rgb(io.BytesIO(blob), background=background))
            with PIL.Image.open(path) as img:
                self.assertEqual(exif_oriented_size(img), expected.shape[1::-1], "header size, Pillow path")
                check("Pillow path, image opened by path", canonicalize_pil_rgb(img, background=background))
        check("from bytes", load_canonical_rgb(io.BytesIO(blob), background=background))
        check("from path", load_canonical_rgb(path, background=background))
        with PIL.Image.open(path) as img:
            check("image opened by path", canonicalize_pil_rgb(img, background=background))
        with PIL.Image.open(io.BytesIO(blob)) as img:
            self.assertEqual(exif_oriented_size(img), expected.shape[1::-1], "header size")
            check("image opened from bytes", canonicalize_pil_rgb(img, background=background))
        if picurate_native is not None:
            alpha = dict(BACKGROUNDS)[background]
            rust = f"Rust{_stale_extension_note()}"
            try:
                width, height, _fmt, arr = picurate_native.decode_rgb_u8(blob, alpha=alpha)
            except Exception as error:  # noqa: BLE001 - whatever the error type, the file has an expected result
                self.fail(f"{rust}: {error}")
            self.assertEqual((width, height), expected.shape[1::-1], f"{rust} size")
            check(rust, arr)

    def test_exif_orientations_1_to_8_across_png_webp_tiff_and_jpeg(self):
        target = _asymmetric_pattern(24, 16)
        for orient in range(1, 9):
            stored = _inverse_exif_transform(target, orient)
            blobs = {
                "PNG": _rgb8_png(stored, before_idat=_png_chunk(b"eXIf", _exif(orient)[6:])),
                "PNG big-endian": _rgb8_png(stored, before_idat=_png_chunk(b"eXIf", _exif(orient, big_endian=True)[6:])),
                "WEBP": _lossless_webp(stored, exif=_exif(orient)),
                "TIFF": _tiff(*stored.shape[1::-1], 8, 3, stored.tobytes(), orientation=(3, [orient])),
                "TIFF big-endian": _tiff(*stored.shape[1::-1], 8, 3, stored.tobytes(), orientation=(3, [orient]), big_endian=True),
            }
            for name, blob in blobs.items():
                with self.subTest(format=name, orientation=orient):
                    self.assert_decodes_to(blob, target)
            with self.subTest(format="JPEG", orientation=orient):
                stored_quadrants = _inverse_exif_transform(_quadrants(), orient)
                self.assert_decodes_to(_jpeg(stored_quadrants, exif=_exif(orient)), _quadrants(), tolerance=3)

    def test_orientation_comes_from_the_same_exif_source_in_both_decoders(self):
        target = _asymmetric_pattern(24, 16)
        stored = _inverse_exif_transform(target, 6)  # what a decoder shows if it does not apply orientation 6
        upside_down = _inverse_exif_transform(target, 3)
        exif6, exif3 = _exif(6)[6:], _exif(3)[6:]
        size = stored.shape[1::-1]

        vp8l = _riff_chunks(_lossless_webp(stored))
        self.assertEqual([cid for cid, _ in vp8l], [b"VP8L"])
        vp8x = _riff_chunks(_lossless_webp(stored, exif=_exif(6)))
        self.assertEqual([cid for cid, _ in vp8x], [b"VP8X", b"VP8L", b"EXIF"])
        unflagged = [(b"VP8X", bytes([vp8x[0][1][0] & ~0x08]) + vp8x[0][1][1:]), *vp8x[1:]]

        jpeg3 = _jpeg(_inverse_exif_transform(_quadrants(), 3), exif=_exif(3))
        app1 = jpeg3.index(b"\xff\xe1")
        self.assertEqual(jpeg3[app1 + 4 : app1 + 10], b"Exif\0\0")
        first_app1_end = app1 + 2 + struct.unpack_from(">H", jpeg3, app1 + 2)[0]
        second_app1 = b"\xff\xe1" + struct.pack(">H", 2 + len(_exif(6))) + _exif(6)
        xmp_app1 = b'http://ns.adobe.com/xap/1.0/\0<x:xmpmeta><rdf:Description tiff:Orientation="6"/></x:xmpmeta>'
        jpeg_xmp_first = jpeg3[:2] + b"\xff\xe1" + struct.pack(">H", 2 + len(xmp_app1)) + xmp_app1 + jpeg3[2:]

        cases: dict[str, tuple[bytes, np.ndarray]] = {
            # PNG: the last eXIf chunk with a valid checksum counts, also behind the image data.
            "png eXIf after IDAT": (_rgb8_png(stored, after_idat=_png_chunk(b"eXIf", exif6)), target),
            "png eXIf data with Exif prefix": (_rgb8_png(stored, before_idat=_png_chunk(b"eXIf", _exif(6))), target),
            "png eXIf with a bad checksum": (_rgb8_png(stored, before_idat=_png_chunk(b"eXIf", exif6, bad_crc=True)), stored),
            "png two eXIf chunks": (
                _rgb8_png(upside_down, before_idat=_png_chunk(b"eXIf", exif6), after_idat=_png_chunk(b"eXIf", exif3)),
                target,
            ),
            "png valid eXIf then one with a bad checksum": (
                _rgb8_png(stored, before_idat=_png_chunk(b"eXIf", exif6) + _png_chunk(b"eXIf", exif3, bad_crc=True)),
                target,
            ),
            "png XMP text chunk": (
                _rgb8_png(
                    stored,
                    before_idat=_png_chunk(
                        b"tEXt", b'XML:com.adobe.xmp\x00<x:xmpmeta><rdf:Description tiff:Orientation="6"/></x:xmpmeta>'
                    ),
                ),
                stored,
            ),
            # The orientation field counts only as one SHORT.
            "png LONG field": (_rgb8_png(stored, before_idat=_png_chunk(b"eXIf", _exif(6, field=(4, 1))[6:])), stored),
            "png BYTE field": (_rgb8_png(stored, before_idat=_png_chunk(b"eXIf", _exif(6, field=(1, 1))[6:])), stored),
            "png SHORT field with count 2": (
                _rgb8_png(stored, before_idat=_png_chunk(b"eXIf", _exif(6, field=(3, 2))[6:])),
                stored,
            ),
            # WebP: the first readable EXIF chunk counts, unless the VP8X header says the file has none.
            "webp EXIF chunk without VP8X": (_webp([*vp8l, (b"EXIF", exif6)]), target),
            "webp unreadable EXIF chunk first": (_webp([*vp8x[:2], (b"EXIF", b"garbage!"), vp8x[2]]), target),
            "webp two EXIF chunks": (_webp([*vp8x, (b"EXIF", exif3)]), target),
            "webp EXIF flag cleared": (_webp(unflagged), stored),
            # TIFF: IFD0 tag 274 as one SHORT or one LONG.
            "tiff LONG field": (_tiff(*size, 8, 3, stored.tobytes(), orientation=(4, [6])), target),
            "tiff BYTE field": (_tiff(*size, 8, 3, stored.tobytes(), orientation=(1, [6])), stored),
            "tiff SHORT field with count 2": (_tiff(*size, 8, 3, stored.tobytes(), orientation=(3, [6, 6])), stored),
        }
        for name, (blob, expected) in cases.items():
            # Pillow warns about the orientation field with count 2 each time it opens that file.
            with self.subTest(name), warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                self.assert_decodes_to(blob, expected)

        # JPEG: only the first Exif APP1 segment counts; an XMP APP1 segment in front of it does not.
        jpeg_cases = {
            "jpeg second Exif APP1": jpeg3[:first_app1_end] + second_app1 + jpeg3[first_app1_end:],
            "jpeg XMP APP1 first": jpeg_xmp_first,
            "jpeg LONG field": _jpeg(_quadrants(), exif=_exif(6, field=(4, 1))),
            "jpeg SHORT field with count 2": _jpeg(_quadrants(), exif=_exif(6, field=(3, 2))),
        }
        for name, blob in jpeg_cases.items():
            with self.subTest(name):
                self.assert_decodes_to(blob, _quadrants(), tolerance=3)

    def test_16bit_grayscale_rounding_and_trns_including_bad_crc(self):
        samples = [0, 128, 129, 255, 257, 511, 0x1234, 0x1235, 32767, 32768, 65406, 65535]
        scan = b"\x00" + struct.pack(f">{len(samples)}H", *samples)
        valid_png = _png(len(samples), 1, 16, 0, scan, _png_chunk(b"tRNS", struct.pack(">H", 0x1234)))
        for bg, _ in BACKGROUNDS:
            expected = _row(*(bg if v == 0x1234 else _round16(v) for v in samples))
            for blob in (valid_png, _bad_idat_crc(valid_png)):
                self.assert_decodes_to(blob, expected, background=bg)

    def test_8bit_alpha_and_trns_modes_composite_onto_the_stage_background(self):
        rgba = np.array([[[250, 10, 20, 0], [10, 240, 30, 0], [200, 100, 50, 85], [40, 120, 220, 255]]], dtype=np.uint8)
        rgba_buf = io.BytesIO()
        PIL.Image.fromarray(rgba).save(rgba_buf, format="PNG")

        rgb_key = _png(
            2, 1, 8, 2, b"\x00" + bytes([10, 20, 30, 100, 150, 200]), _png_chunk(b"tRNS", struct.pack(">HHH", 10, 20, 30))
        )
        grey_key = _png(2, 1, 8, 0, b"\x00" + bytes([42, 200]), _png_chunk(b"tRNS", struct.pack(">H", 42)))

        palette = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (200, 200, 50)]
        palette_alpha = [0, 85, 170, 255]
        p_img = PIL.Image.fromarray(np.array([[0, 1, 2, 3]], dtype=np.uint8), mode="P")
        p_img.putpalette([c for colour in palette for c in colour] + [0] * (252 * 3))
        p_buf = io.BytesIO()
        p_img.save(p_buf, format="PNG", transparency=bytes(palette_alpha))

        for bg, _ in BACKGROUNDS:
            blended = tuple(_blend(c, 85, bg) for c in (200, 100, 50))
            self.assert_decodes_to(rgba_buf.getvalue(), _row(bg, bg, blended, (40, 120, 220)), background=bg)
            self.assert_decodes_to(rgb_key, _row(bg, (100, 150, 200)), background=bg)
            self.assert_decodes_to(grey_key, _row(bg, 200), background=bg)
            palette_row = _row(*(tuple(_blend(c, a, bg) for c in colour) for colour, a in zip(palette, palette_alpha)))
            self.assert_decodes_to(p_buf.getvalue(), palette_row, background=bg)

    def test_stage_backgrounds_and_pipeline_exif_dimensions(self):
        # 24x16 RGBA image saved with EXIF Orientation 6 -> visual 16x24
        rgba = np.zeros((16, 24, 4), dtype=np.uint8)
        rgba[:, :, :3] = _asymmetric_pattern(24, 16)
        rgba[:4, :4] = [12, 34, 56, 0]  # transparent corner with non-neutral hidden RGB

        with tempfile.TemporaryDirectory() as tmp:
            unoriented_path = os.path.join(tmp, "unoriented.png")
            oriented_path = os.path.join(tmp, "oriented6.png")
            PIL.Image.fromarray(rgba).save(unoriented_path, format="PNG")

            # Rotate pixels 90 CCW and tag with EXIF Orientation 6 (90 CW) so visual image matches `rgba`!
            rot_ccw = np.rot90(rgba, k=1)
            PIL.Image.fromarray(rot_ccw).save(oriented_path, format="PNG", exif=_exif(6))

            # 1) pixel_check sees identical oriented pixels (peak == 0.0, status == SAME, never ASPECT).
            self.assertEqual(pc.compare_files(unoriented_path, oriented_path).peak, 0.0)
            verdicts = pc.check_pairs([(unoriented_path, oriented_path)], workers=1)
            self.assertEqual(verdicts[0].status, pc.SAME)
            self.assertEqual(verdicts[0].peak, 0.0)

            # 2) pipeline._load_image records visual (24, 16) on oriented_path for every preprocessor.
            item = Item.standalone("oriented6.png")
            _, res_siglip = _load_image(_NaFlexPreprocess(64, np.dtype(np.float32)), oriented_path, item)
            self.assertNotIsInstance(res_siglip, Exception)
            rec_siglip, (patches, _) = res_siglip
            self.assertEqual((rec_siglip.width, rec_siglip.height), (24, 16))
            # Top-left patch pixel (0, 0) had alpha=0 -> mid-grey 128 -> normalized (128/255 - 0.5)/0.5.
            expected_grey_norm = (128.0 / 255.0 - 0.5) / 0.5
            self.assertAlmostEqual(float(patches[0, 0]), expected_grey_norm, places=4)

            _, res_daemon = _load_image(_NativeImagePreprocess(), oriented_path, item)
            self.assertNotIsInstance(res_daemon, Exception)
            rec_daemon, (raw_bytes, mime) = res_daemon
            self.assertEqual((rec_daemon.width, rec_daemon.height), (24, 16))
            self.assertEqual(mime, "image/png")
            self.assertGreater(len(raw_bytes), 0)

            _, res_remote_tag = _load_image(_RemoteTaggerPreprocess(), oriented_path, item)
            self.assertNotIsInstance(res_remote_tag, Exception)
            rec_remote_tag, (_, tag_mime) = res_remote_tag
            self.assertEqual((rec_remote_tag.width, rec_remote_tag.height), (24, 16))
            self.assertEqual(tag_mime, "image/png")

            # 3) TaggerPreprocess composites alpha=0 onto white 255 -> letterboxed interior hits +1.0, not grey 0.0.
            sq = np.zeros((32, 32, 4), dtype=np.uint8)  # square -> zero letterbox padding
            sq[:, :] = [7, 8, 9, 0]
            with PIL.Image.open(io.BytesIO()) if False else PIL.Image.fromarray(sq) as sq_im:
                tag_arr = TaggerPreprocess(32, np.dtype(np.float32))(sq_im)
            self.assertAlmostEqual(float(tag_arr.min()), 1.0, places=5)
            self.assertAlmostEqual(float(tag_arr.max()), 1.0, places=5)

            # 4) Dataset Editor render.load_image composites onto white (255, 255, 255).
            from picurate.dataset_editor.render import load_image as editor_load_image

            ed_img = editor_load_image(oriented_path)
            self.assertEqual(ed_img.size, (24, 16))
            self.assertEqual(ed_img.getpixel((0, 0)), (255, 255, 255))
            # While pixel_check.load_rgb composites onto mid-grey (128, 128, 128).
            pc_img = pc.load_rgb(oriented_path)
            self.assertEqual(pc_img.size, (24, 16))
            self.assertEqual(pc_img.getpixel((0, 0)), (128, 128, 128))

    def test_16bit_colour_and_alpha_png_samples_round_and_keep_the_16bit_key(self):
        # Low bytes above 0x7F round up: a decoder that keeps only the high byte is one level low on them.
        key = (0x1234, 0x5678, 0x9ABC)
        rgb = [key, (0x1235, 0x5678, 0x9ABC), (0x00FF, 0x01FF, 0xFE80), (65535, 32768, 257)]
        rgb16 = _png(len(rgb), 1, 16, 2, b"\x00" + struct.pack(f">{3 * len(rgb)}H", *sum(rgb, ())))
        rgb16_key = _png(
            len(rgb),
            1,
            16,
            2,
            b"\x00" + struct.pack(f">{3 * len(rgb)}H", *sum(rgb, ())),
            _png_chunk(b"tRNS", struct.pack(">3H", *key)),
        )
        rgba = [
            (50000, 10000, 5000, 0),
            (60000, 30000, 15000, 21845),
            (0x00FF, 0x01FF, 0xFE80, 0x7FFF),
            (10000, 40000, 65535, 65535),
        ]
        rgba16 = _png(len(rgba), 1, 16, 6, b"\x00" + struct.pack(f">{4 * len(rgba)}H", *sum(rgba, ())))
        grey_alpha = [(45000, 0), (50000, 32768), (0x01FF, 0x80FF), (20000, 65535)]
        la16 = _png(len(grey_alpha), 1, 16, 4, b"\x00" + struct.pack(f">{2 * len(grey_alpha)}H", *sum(grey_alpha, ())))

        for bg, _ in BACKGROUNDS:
            rounded = [tuple(_round16(v) for v in px) for px in rgb]
            expected = {
                rgb16: _row(*rounded),
                # The second pixel is not the key, although it has the same high bytes and rounds to the same colour.
                rgb16_key: _row(bg, *rounded[1:]),
                rgba16: _row(*(tuple(_blend(_round16(c), _round16(px[3]), bg) for c in px[:3]) for px in rgba)),
                la16: _row(*(_blend(_round16(grey), _round16(a), bg) for grey, a in grey_alpha)),
            }
            for blob, want in expected.items():
                self.assert_decodes_to(blob, want, background=bg)
                self.assert_decodes_to(_bad_idat_crc(blob), want, background=bg)

        # Orientation applies to these samples as to any other image.
        target = np.arange(2 * 3 * 3, dtype=np.uint16).reshape(2, 3, 3) * 3001 + 255
        stored = _inverse_exif_transform(target, 6)
        scanlines = b"".join(b"\x00" + row.astype(">u2").tobytes() for row in stored)
        oriented = _png(stored.shape[1], stored.shape[0], 16, 2, scanlines, _png_chunk(b"eXIf", _exif(6)[6:]))
        self.assert_decodes_to(oriented, _round16_array(target))

    def test_16bit_tiff_samples_round_in_every_byte_order_and_compression(self):
        rgb = np.array(
            [[(0x00FF, 0x01FF, 0xFE80), (65535, 32768, 257)], [(0x1234, 0x56F8, 0x9ABC), (0, 0x7FFF, 0x8000)]], dtype=np.uint16
        )
        rgb_expected = _round16_array(rgb)
        rgba = np.array(
            [[(60000, 30000, 15000, 21845), (0x00FF, 0x01FF, 0xFE80, 0x7FFF), (5, 6, 7, 0), (10000, 40000, 65535, 65535)]],
            dtype=np.uint16,
        )
        premultiplied = np.array([[(20000, 10000, 5000, 32896), (0, 0, 0, 0), (40000, 20000, 10000, 65535)]], dtype=np.uint16)

        for big_endian in (False, True):
            order = ">u2" if big_endian else "<u2"
            raw_strip = rgb.astype(order).tobytes()
            with self.subTest("RGB", big_endian=big_endian):
                self.assert_decodes_to(_tiff(2, 2, 16, 3, raw_strip, big_endian=big_endian), rgb_expected)
            with self.subTest("RGB, deflate", big_endian=big_endian):
                deflated = _tiff(2, 2, 16, 3, zlib.compress(raw_strip), big_endian=big_endian, compression=8)
                self.assert_decodes_to(deflated, rgb_expected)
            with self.subTest("RGB, orientation 6", big_endian=big_endian):
                stored = _inverse_exif_transform(rgb, 6)
                turned = _tiff(
                    *stored.shape[1::-1], 16, 3, stored.astype(order).tobytes(), big_endian=big_endian, orientation=(3, [6])
                )
                self.assert_decodes_to(turned, rgb_expected)
            with self.subTest("RGB, orientation field that only Pillow applies", big_endian=big_endian):
                ignored = _tiff(2, 2, 16, 3, raw_strip, big_endian=big_endian, orientation=(3, [6, 6]))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)  # Pillow reports the count of the field
                    self.assert_decodes_to(ignored, rgb_expected)
            for bg, _ in BACKGROUNDS:
                with self.subTest("RGBA", big_endian=big_endian, background=bg):
                    straight = _tiff(4, 1, 16, 4, rgba.astype(order).tobytes(), big_endian=big_endian, extra_samples=2)
                    want = _row(*(tuple(_blend(_round16(int(c)), _round16(int(px[3])), bg) for c in px[:3]) for px in rgba[0]))
                    self.assert_decodes_to(straight, want, background=bg)
                with self.subTest("RGBA, premultiplied", big_endian=big_endian, background=bg):
                    associated = _tiff(3, 1, 16, 4, premultiplied.astype(order).tobytes(), big_endian=big_endian, extra_samples=1)
                    want = _row(
                        *(
                            tuple(
                                _blend(_unpremultiply(_round16(int(c)), _round16(int(px[3]))), _round16(int(px[3])), bg)
                                for c in px[:3]
                            )
                            for px in premultiplied[0]
                        )
                    )
                    self.assert_decodes_to(associated, want, background=bg)

    def test_path_and_bytes_entry_points_hand_the_same_file_to_the_native_decoder(self):
        samples = (0x00FF, 0x01FF, 0xFE80)
        blobs = {
            "16-bit PNG": _png(1, 1, 16, 2, b"\x00" + struct.pack(">3H", *samples)),
            "TIFF": _tiff(1, 1, 16, 3, struct.pack("<3H", *samples)),
        }
        for name, blob in blobs.items():
            path = os.path.join(self.tmp, "deep")
            with open(path, "wb") as f:
                f.write(blob)
            with open(path, "rb") as stream:
                for source in (path, io.BytesIO(blob), stream):
                    sentinel = PIL.Image.new("RGB", (1, 1))
                    with mock.patch.object(images, "_try_native_decode_rgb", return_value=sentinel) as native:
                        with PIL.Image.open(source) as img:
                            self.assertIs(canonicalize_pil_rgb(img, background=ALPHA_BG_GREY128), sentinel, name)
                    native.assert_called_once_with(blob, ALPHA_BG_GREY128)

    def test_sub_8bit_grey_trns_keys_are_scaled_with_the_samples(self):
        four_bit = _png(4, 1, 4, 0, b"\x00" + bytes([(0 << 4) | 5, (10 << 4) | 15]), _png_chunk(b"tRNS", struct.pack(">H", 10)))
        two_bit = _png(4, 1, 2, 0, b"\x00" + bytes([(0 << 6) | (1 << 4) | (2 << 2) | 3]), _png_chunk(b"tRNS", struct.pack(">H", 2)))
        one_bit = _png(2, 1, 1, 0, b"\x00" + bytes([(0 << 7) | (1 << 6)]), _png_chunk(b"tRNS", struct.pack(">H", 1)))
        for bg, _ in BACKGROUNDS:
            for blob, want in ((four_bit, _row(0, 85, bg, 255)), (two_bit, _row(0, 85, bg, 255)), (one_bit, _row(0, bg))):
                self.assert_decodes_to(blob, want, background=bg)
                self.assert_decodes_to(_bad_idat_crc(blob), want, background=bg)

    def test_partial_canvas_gif_associated_alpha_tiff_and_truncated_jpeg(self):
        # 1) Partial-canvas first-frame GIF: 8x6 logical screen, frame 0 at (2, 1) size 4x3 solid red
        gbuf = io.BytesIO()
        PIL.Image.new("P", (4, 3), 0).save(gbuf, format="GIF", palette=bytes([255, 0, 0, 0, 255, 0] + [0] * (254 * 3)))
        gif_mut = bytearray(gbuf.getvalue())
        # Patch logical screen width/height to 8x6 and first image descriptor left/top to (2, 1)
        gif_mut[6:10] = struct.pack("<HH", 8, 6)
        img_sep = gif_mut.index(b"\x2c", 13)
        gif_mut[img_sep + 1 : img_sep + 5] = struct.pack("<HH", 2, 1)
        for bg, _ in BACKGROUNDS:
            canvas = np.full((6, 8, 3), bg, dtype=np.uint8)  # outside the frame nothing was painted
            canvas[1:4, 2:6] = (255, 0, 0)
            self.assert_decodes_to(bytes(gif_mut), canvas, background=bg)

        # 2) TIFF ExtraSamples=1 associated (premultiplied) RGBA
        premultiplied = [(100, 50, 25, 128), (0, 0, 0, 0), (200, 100, 50, 255)]
        assoc_tiff = _tiff(3, 1, 8, 4, bytes(sum(premultiplied, ())), orientation=(3, [1]), extra_samples=1)
        for bg, _ in BACKGROUNDS:
            want = _row(*(tuple(_blend(_unpremultiply(c, px[3]), px[3], bg) for c in px[:3]) for px in premultiplied))
            self.assert_decodes_to(assoc_tiff, want, background=bg)

        # 3) Truncated JPEG missing trailing EOI marker (`FF D9`):
        # Rust rejects missing-EOI streams so Python pipelines cleanly fall back to Pillow (`LOAD_TRUNCATED_IMAGES`).
        jbuf = io.BytesIO()
        PIL.Image.fromarray(_asymmetric_pattern(16, 16)).save(jbuf, format="JPEG", quality=92)
        full_jpeg = jbuf.getvalue()
        self.assertTrue(full_jpeg.endswith(b"\xff\xd9"))
        no_eoi_jpeg = full_jpeg[:-2]
        if picurate_native is not None:
            with self.assertRaises(ValueError):
                picurate_native.decode_rgb_u8(no_eoi_jpeg, alpha="grey128")
        py_j = np.asarray(load_canonical_rgb(io.BytesIO(no_eoi_jpeg), background=ALPHA_BG_GREY128))
        self.assertEqual(py_j.shape, (16, 16, 3))
        with mock.patch.object(images, "_try_native_decode_rgb", return_value=None):
            full_py = np.asarray(load_canonical_rgb(io.BytesIO(full_jpeg), background=ALPHA_BG_GREY128))
        np.testing.assert_array_equal(py_j, full_py)

    def test_valid_files_with_a_high_compression_ratio_decode_in_both_decoders(self):
        # A bilevel TIFF that leaves BitsPerSample and SamplesPerPixel at their defaults of 1.
        bits = np.zeros((8, 16), dtype=np.uint8)
        bits[2:5, 3:11] = 1
        bilevel = _tiff(16, 8, 1, 1, np.packbits(bits, axis=1).tobytes(), photometric=1, describe_samples=False)
        self.assert_decodes_to(bilevel, np.repeat((bits * 255)[:, :, None], 3, axis=2))

        # A first GIF frame that does not span the logical screen: the decoder needs the canvas and the frame.
        gbuf = io.BytesIO()
        PIL.Image.new("P", (2000, 1500), 1).save(gbuf, format="GIF", palette=bytes([255, 0, 0, 0, 255, 0] + [0] * (254 * 3)))
        gif = bytearray(gbuf.getvalue())
        gif[6:8] = struct.pack("<H", 2001)
        canvas = np.full((1500, 2001, 3), ALPHA_BG_GREY128, dtype=np.uint8)
        canvas[:, :2000] = (0, 255, 0)
        self.assert_decodes_to(bytes(gif), canvas)

    def test_fifo_skipped_and_leading_dot_stem_parity(self):
        from picurate.common.images import list_directory_relative, standalone_items

        with tempfile.TemporaryDirectory() as tmp:
            PIL.Image.new("RGB", (4, 4)).save(os.path.join(tmp, ".hidden.png"))
            PIL.Image.new("RGB", (4, 4)).save(os.path.join(tmp, "normal.png"))
            fifo_path = os.path.join(tmp, "pipe.png")
            os.mkfifo(fifo_path)

            self.assertEqual(sorted(list_directory_relative(tmp, recursive=True, include_hidden=False)), ["normal.png"])
            self.assertEqual(sorted(list_directory_relative(tmp, recursive=False, include_hidden=False)), ["normal.png"])
            self.assertEqual(
                sorted(list_directory_relative(tmp, recursive=True, include_hidden=True)),
                [".hidden.png", "normal.png"],
            )
            self.assertEqual([it.path for it in standalone_items(tmp, include_hidden=False)], ["normal.png"])
            self.assertEqual([it.path for it in standalone_items(tmp, include_hidden=True)], [".hidden.png", "normal.png"])
            if picurate_native is not None:
                self.assertEqual(
                    [
                        p
                        for p, _, _ in picurate_native.list_image_files(
                            tmp, recursive=True, include_hidden=True, extensions=[".png"]
                        )
                    ],
                    [".hidden.png", "normal.png"],
                )


if __name__ == "__main__":
    unittest.main()
