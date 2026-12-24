from __future__ import annotations

import io
import os
import struct
import tempfile
import unittest
import zlib

import numpy as np
import PIL.Image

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


def _png_chunk(ctype: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)


def _make_exif_bytes(orient: int, *, big_endian: bool = False) -> bytes:
    endian = ">" if big_endian else "<"
    hdr = b"MM\x00\x2a" if big_endian else b"II\x2a\x00"
    val_bytes = struct.pack(endian + "HH", orient, 0)
    ifd = struct.pack(endian + "H", 1) + struct.pack(endian + "HHI", 0x0112, 3, 1) + val_bytes + struct.pack(endian + "I", 0)
    return b"Exif\0\0" + hdr + struct.pack(endian + "I", 8) + ifd


def _make_manual_rgb_tiff(arr: np.ndarray, orient: int) -> bytes:
    h, w, c = arr.shape
    assert c == 3 and arr.dtype == np.uint8
    pixels = np.ascontiguousarray(arr).tobytes()
    n_entries = 10
    ifd_size = 2 + n_entries * 12 + 4
    bps_off = 8 + ifd_size
    data_off = bps_off + 6
    entries = [
        (256, 3, 1, w),
        (257, 3, 1, h),
        (258, 3, 3, bps_off),
        (259, 3, 1, 1),
        (262, 3, 1, 2),
        (273, 4, 1, data_off),
        (274, 3, 1, orient),
        (277, 3, 1, 3),
        (278, 3, 1, h),
        (279, 4, 1, len(pixels)),
    ]
    buf = bytearray(b"II\x2a\x00" + struct.pack("<I", 8) + struct.pack("<H", n_entries))
    for tag, typ, cnt, val in entries:
        if typ == 3 and cnt == 1:
            buf += struct.pack("<HHIHH", tag, typ, cnt, val, 0)
        else:
            buf += struct.pack("<HHII", tag, typ, cnt, val)
    buf += struct.pack("<I", 0) + struct.pack("<HHH", 8, 8, 8) + pixels
    return bytes(buf)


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


class CanonicalDecodeTests(unittest.TestCase):
    def test_exif_orientations_1_to_8_across_png_webp_tiff_and_jpeg(self):
        target = _asymmetric_pattern(24, 16)
        for orient in range(1, 9):
            stored = _inverse_exif_transform(target, orient)
            stored_img = PIL.Image.fromarray(stored)

            for fmt, big_endian in (("PNG", False), ("PNG", True), ("WEBP", False), ("TIFF", False)):
                if fmt == "TIFF":
                    raw = _make_manual_rgb_tiff(stored, orient)
                else:
                    buf = io.BytesIO()
                    kwargs = {"lossless": True} if fmt == "WEBP" else {}
                    stored_img.save(buf, format=fmt, exif=_make_exif_bytes(orient, big_endian=big_endian), **kwargs)
                    raw = buf.getvalue()

                with PIL.Image.open(io.BytesIO(raw)) as im:
                    self.assertEqual(exif_oriented_size(im), (24, 16), (fmt, orient))
                py_rgb = load_canonical_rgb(io.BytesIO(raw), background=ALPHA_BG_GREY128)
                self.assertEqual(py_rgb.size, (24, 16), (fmt, orient))
                np.testing.assert_array_equal(np.asarray(py_rgb), target)

                if picurate_native is not None:
                    rw, rh, rfmt, rarr = picurate_native.decode_rgb_u8(raw, alpha="grey128")
                    self.assertEqual((rw, rh, rfmt), (24, 16, fmt))
                    np.testing.assert_array_equal(rarr, target)

            # JPEG (8x8 uniform color quadrants so 4:4:4 subsampling preserves exact orientation alignment).
            quad = np.zeros((16, 24, 3), dtype=np.uint8)
            quad[:8, :12] = [220, 30, 30]
            quad[:8, 12:] = [30, 210, 40]
            quad[8:, :12] = [30, 60, 220]
            quad[8:, 12:] = [230, 210, 30]
            jbuf = io.BytesIO()
            PIL.Image.fromarray(_inverse_exif_transform(quad, orient)).save(
                jbuf, format="JPEG", quality=100, subsampling=0, exif=_make_exif_bytes(orient)
            )
            jraw = jbuf.getvalue()
            py_j = load_canonical_rgb(io.BytesIO(jraw), background=ALPHA_BG_GREY128)
            self.assertEqual(py_j.size, (24, 16))
            self.assertLessEqual(int(np.max(np.abs(np.asarray(py_j, dtype=np.int16) - quad.astype(np.int16)))), 3)
            if picurate_native is not None:
                rw, rh, rfmt, rarr = picurate_native.decode_rgb_u8(jraw, alpha="grey128")
                self.assertEqual((rw, rh, rfmt), (24, 16, "JPEG"))
                np.testing.assert_array_equal(rarr, np.asarray(py_j))

    def test_16bit_grayscale_rounding_and_trns_parity_including_bad_crc(self):
        samples = [0, 128, 129, 257, 0x1234, 0x1235, 32767, 32768, 65406, 65535]
        ihdr = struct.pack(">IIBBBBB", len(samples), 1, 16, 0, 0, 0, 0)
        trns = struct.pack(">H", 0x1234)
        scan = b"\x00" + struct.pack(f">{len(samples)}H", *samples)
        valid_png = (
            b"\x89PNG\r\n\x1a\n"
            + _png_chunk(b"IHDR", ihdr)
            + _png_chunk(b"tRNS", trns)
            + _png_chunk(b"IDAT", zlib.compress(scan))
            + _png_chunk(b"IEND", b"")
        )
        bad_crc_png = bytearray(valid_png)
        bad_crc_png[-13] ^= 0xFF
        bad_crc_bytes = bytes(bad_crc_png)

        for bg, name in ((ALPHA_BG_GREY128, "grey128"), (ALPHA_BG_WHITE255, "white255")):
            expected_row = [bg if v == 0x1234 else (v * 255 + 32767) // 65535 for v in samples]
            expected = np.repeat(np.array([expected_row], dtype=np.uint8)[:, :, None], 3, axis=2)

            for blob in (valid_png, bad_crc_bytes):
                py_arr = np.asarray(load_canonical_rgb(io.BytesIO(blob), background=bg))
                np.testing.assert_array_equal(py_arr, expected)
                if picurate_native is not None:
                    rw, rh, rfmt, rarr = picurate_native.decode_rgb_u8(blob, alpha=name)
                    self.assertEqual((rw, rh, rfmt), (len(samples), 1, "PNG"))
                    np.testing.assert_array_equal(rarr, expected)

    def test_alpha_and_trns_modes_composite_identically_in_python_and_rust(self):
        # 1) RGBA with hidden garbage colors under alpha=0 and semi-transparent alpha
        rgba = np.array(
            [
                [[250, 10, 20, 0], [10, 240, 30, 0], [200, 100, 50, 85], [40, 120, 220, 255]],
            ],
            dtype=np.uint8,
        )
        rgba_buf = io.BytesIO()
        PIL.Image.fromarray(rgba).save(rgba_buf, format="PNG")
        rgba_png = rgba_buf.getvalue()

        # 2) 8-bit RGB + tRNS=(10, 20, 30)
        ihdr_rgb = struct.pack(">IIBBBBB", 2, 1, 8, 2, 0, 0, 0)
        trns_rgb = struct.pack(">HHH", 10, 20, 30)
        scan_rgb = b"\x00" + bytes([10, 20, 30, 100, 150, 200])
        rgb_trns_png = (
            b"\x89PNG\r\n\x1a\n"
            + _png_chunk(b"IHDR", ihdr_rgb)
            + _png_chunk(b"tRNS", trns_rgb)
            + _png_chunk(b"IDAT", zlib.compress(scan_rgb))
            + _png_chunk(b"IEND", b"")
        )

        # 3) 8-bit L + tRNS=42
        ihdr_l = struct.pack(">IIBBBBB", 2, 1, 8, 0, 0, 0, 0)
        trns_l = struct.pack(">H", 42)
        scan_l = b"\x00" + bytes([42, 200])
        l_trns_png = (
            b"\x89PNG\r\n\x1a\n"
            + _png_chunk(b"IHDR", ihdr_l)
            + _png_chunk(b"tRNS", trns_l)
            + _png_chunk(b"IDAT", zlib.compress(scan_l))
            + _png_chunk(b"IEND", b"")
        )

        # 4) 8-bit Indexed Palette P + multi-entry semi-transparent tRNS
        p_img = PIL.Image.fromarray(np.array([[0, 1, 2, 3]], dtype=np.uint8), mode="P")
        p_img.putpalette([255, 0, 0, 0, 255, 0, 0, 0, 255, 200, 200, 50] + [0] * (252 * 3))
        p_buf = io.BytesIO()
        p_img.save(p_buf, format="PNG", transparency=bytes([0, 85, 170, 255]))
        p_trns_png = p_buf.getvalue()

        for blob in (rgba_png, rgb_trns_png, l_trns_png, p_trns_png):
            for bg, name in ((ALPHA_BG_GREY128, "grey128"), (ALPHA_BG_WHITE255, "white255")):
                py_arr = np.asarray(load_canonical_rgb(io.BytesIO(blob), background=bg))
                self.assertEqual(tuple(py_arr[0, 0]), (bg, bg, bg))
                if picurate_native is not None:
                    _, _, _, rarr = picurate_native.decode_rgb_u8(blob, alpha=name)
                    np.testing.assert_array_equal(rarr, py_arr)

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
            PIL.Image.fromarray(rot_ccw).save(oriented_path, format="PNG", exif=_make_exif_bytes(6))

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

    def test_16bit_rgb_rgba_la_and_sub8_trns_parity(self):
        # 1) 16-bit RGB + tRNS=(0x1234, 0x5678, 0x9ABC)
        ihdr_rgb16 = struct.pack(">IIBBBBB", 2, 1, 16, 2, 0, 0, 0)
        trns_rgb16 = struct.pack(">HHH", 0x1234, 0x5678, 0x9ABC)
        scan_rgb16 = b"\x00" + struct.pack(">6H", 0x1234, 0x5678, 0x9ABC, 65535, 32768, 257)
        rgb16_png = (
            b"\x89PNG\r\n\x1a\n"
            + _png_chunk(b"IHDR", ihdr_rgb16)
            + _png_chunk(b"tRNS", trns_rgb16)
            + _png_chunk(b"IDAT", zlib.compress(scan_rgb16))
            + _png_chunk(b"IEND", b"")
        )

        # 2) 16-bit RGBA (color_type=6) with transparent, semi-transparent, and opaque pixels
        ihdr_rgba16 = struct.pack(">IIBBBBB", 3, 1, 16, 6, 0, 0, 0)
        scan_rgba16 = b"\x00" + struct.pack(
            ">12H",
            50000,
            10000,
            5000,
            0,
            60000,
            30000,
            15000,
            21845,
            10000,
            40000,
            65535,
            65535,
        )
        rgba16_png = (
            b"\x89PNG\r\n\x1a\n"
            + _png_chunk(b"IHDR", ihdr_rgba16)
            + _png_chunk(b"IDAT", zlib.compress(scan_rgba16))
            + _png_chunk(b"IEND", b"")
        )

        # 3) 16-bit LA (color_type=4)
        ihdr_la16 = struct.pack(">IIBBBBB", 3, 1, 16, 4, 0, 0, 0)
        scan_la16 = b"\x00" + struct.pack(">6H", 45000, 0, 50000, 32768, 20000, 65535)
        la16_png = (
            b"\x89PNG\r\n\x1a\n"
            + _png_chunk(b"IHDR", ihdr_la16)
            + _png_chunk(b"IDAT", zlib.compress(scan_la16))
            + _png_chunk(b"IEND", b"")
        )

        # 4) Sub-8-bit grayscale (1-bit, 2-bit, 4-bit) with raw unscaled tRNS sample keys (`RI-06`)
        sub8_blobs: list[bytes] = []
        # 4-bit grayscale: samples [0, 5, 10, 15], tRNS key = 10 (raw 4-bit value, NOT 0xAA)
        ihdr_g4 = struct.pack(">IIBBBBB", 4, 1, 4, 0, 0, 0, 0)
        scan_g4 = b"\x00" + bytes([(0 << 4) | 5, (10 << 4) | 15])
        sub8_blobs.append(
            b"\x89PNG\r\n\x1a\n"
            + _png_chunk(b"IHDR", ihdr_g4)
            + _png_chunk(b"tRNS", struct.pack(">H", 10))
            + _png_chunk(b"IDAT", zlib.compress(scan_g4))
            + _png_chunk(b"IEND", b"")
        )
        # 2-bit grayscale: samples [0, 1, 2, 3], tRNS key = 2
        ihdr_g2 = struct.pack(">IIBBBBB", 4, 1, 2, 0, 0, 0, 0)
        scan_g2 = b"\x00" + bytes([(0 << 6) | (1 << 4) | (2 << 2) | 3])
        sub8_blobs.append(
            b"\x89PNG\r\n\x1a\n"
            + _png_chunk(b"IHDR", ihdr_g2)
            + _png_chunk(b"tRNS", struct.pack(">H", 2))
            + _png_chunk(b"IDAT", zlib.compress(scan_g2))
            + _png_chunk(b"IEND", b"")
        )
        # 1-bit grayscale: samples [0, 1], tRNS key = 1
        ihdr_g1 = struct.pack(">IIBBBBB", 2, 1, 1, 0, 0, 0, 0)
        scan_g1 = b"\x00" + bytes([(0 << 7) | (1 << 6)])
        sub8_blobs.append(
            b"\x89PNG\r\n\x1a\n"
            + _png_chunk(b"IHDR", ihdr_g1)
            + _png_chunk(b"tRNS", struct.pack(">H", 1))
            + _png_chunk(b"IDAT", zlib.compress(scan_g1))
            + _png_chunk(b"IEND", b"")
        )

        all_pngs: list[bytes] = []
        for base_png in [rgb16_png, rgba16_png, la16_png, *sub8_blobs]:
            all_pngs.append(base_png)
            bad = bytearray(base_png)
            bad[-13] ^= 0xFF  # corrupt IDAT CRC to exercise lenient fallback (`RI-05`, `RI-06`)
            all_pngs.append(bytes(bad))

        for blob in all_pngs:
            for bg, name in ((ALPHA_BG_GREY128, "grey128"), (ALPHA_BG_WHITE255, "white255")):
                py_arr = np.asarray(load_canonical_rgb(io.BytesIO(blob), background=bg))
                if picurate_native is not None:
                    _, _, rfmt, rarr = picurate_native.decode_rgb_u8(blob, alpha=name)
                    self.assertEqual(rfmt, "PNG")
                    np.testing.assert_array_equal(rarr, py_arr)

        # Verify sub-8-bit tRNS actually became the background color on the keyed pixel
        g4_grey = np.asarray(load_canonical_rgb(io.BytesIO(sub8_blobs[0]), background=ALPHA_BG_GREY128))
        self.assertEqual(tuple(g4_grey[0, 2]), (128, 128, 128))
        g4_white = np.asarray(load_canonical_rgb(io.BytesIO(sub8_blobs[0]), background=ALPHA_BG_WHITE255))
        self.assertEqual(tuple(g4_white[0, 2]), (255, 255, 255))

    def test_exif_source_filtering_and_webp_unflagged_exif_chunk(self):
        # 1) PNG without eXIf chunk carrying XMP / Raw profile type exif text chunks must NOT rotate (`RI-07`)
        arr = _asymmetric_pattern(24, 16)
        buf = io.BytesIO()
        PIL.Image.fromarray(arr).save(buf, format="PNG")
        plain_png = buf.getvalue()
        xmp_chunk = _png_chunk(
            b"tEXt",
            b'XML:com.adobe.xmp\x00<x:xmpmeta><rdf:Description tiff:Orientation="6"/></x:xmpmeta>',
        )
        png_with_xmp = plain_png[:-12] + xmp_chunk + plain_png[-12:]
        py_xmp = load_canonical_rgb(io.BytesIO(png_with_xmp), background=ALPHA_BG_GREY128)
        self.assertEqual(py_xmp.size, (24, 16))
        np.testing.assert_array_equal(np.asarray(py_xmp), arr)
        if picurate_native is not None:
            rw, rh, _, rarr = picurate_native.decode_rgb_u8(png_with_xmp, alpha="grey128")
            self.assertEqual((rw, rh), (24, 16))
            np.testing.assert_array_equal(rarr, arr)

        # 2) WebP with EXIF chunk when VP8X flag bit 0x08 is cleared: both Pillow and Rust ignore EXIF (`RI-07`)
        stored = _inverse_exif_transform(arr, 6)
        wbuf = io.BytesIO()
        PIL.Image.fromarray(stored).save(wbuf, format="WEBP", lossless=True, exif=_make_exif_bytes(6))
        webp_raw = bytearray(wbuf.getvalue())
        self.assertEqual(webp_raw[12:16], b"VP8X")
        webp_raw[20] &= ~0x08  # clear EXIF flag bit while keeping EXIF chunk
        webp_bytes = bytes(webp_raw)
        py_w = load_canonical_rgb(io.BytesIO(webp_bytes), background=ALPHA_BG_GREY128)
        self.assertEqual(py_w.size, (16, 24))
        np.testing.assert_array_equal(np.asarray(py_w), stored)
        if picurate_native is not None:
            rw, rh, _, rarr = picurate_native.decode_rgb_u8(webp_bytes, alpha="grey128")
            self.assertEqual((rw, rh), (16, 24))
            np.testing.assert_array_equal(rarr, np.asarray(py_w))

    def test_partial_canvas_gif_associated_alpha_tiff_and_truncated_jpeg(self):
        # 1) Partial-canvas first-frame GIF: 8x6 logical screen, frame 0 at (2, 1) size 4x3 solid red (`RI-11`)
        gbuf = io.BytesIO()
        PIL.Image.new("P", (4, 3), 0).save(gbuf, format="GIF", palette=bytes([255, 0, 0, 0, 255, 0] + [0] * (254 * 3)))
        gif_mut = bytearray(gbuf.getvalue())
        # Patch logical screen width/height to 8x6 and first image descriptor left/top to (2, 1)
        gif_mut[6:10] = struct.pack("<HH", 8, 6)
        img_sep = gif_mut.index(b"\x2c", 13)
        gif_mut[img_sep + 1 : img_sep + 5] = struct.pack("<HH", 2, 1)
        gif_bytes = bytes(gif_mut)
        for bg, name in ((ALPHA_BG_GREY128, "grey128"), (ALPHA_BG_WHITE255, "white255")):
            py_gif = np.asarray(load_canonical_rgb(io.BytesIO(gif_bytes), background=bg))
            self.assertEqual(py_gif.shape, (6, 8, 3))
            self.assertEqual(tuple(py_gif[0, 0]), (bg, bg, bg))  # outside partial frame -> transparent canvas
            self.assertEqual(tuple(py_gif[2, 3]), (255, 0, 0))  # inside partial frame -> red
            if picurate_native is not None:
                rw, rh, rfmt, rarr = picurate_native.decode_rgb_u8(gif_bytes, alpha=name)
                self.assertEqual((rw, rh, rfmt), (8, 6, "GIF"))
                np.testing.assert_array_equal(rarr, py_gif)

        # 2) TIFF ExtraSamples=1 associated (premultiplied) RGBA (`RI-11`)
        # Pixels: (100, 50, 25, 128) premultiplied, (0, 0, 0, 0) transparent, (200, 100, 50, 255) opaque
        assoc_pixels = bytes([100, 50, 25, 128, 0, 0, 0, 0, 200, 100, 50, 255])
        n_entries = 11
        ifd_size = 2 + n_entries * 12 + 4
        bps_off = 8 + ifd_size
        data_off = bps_off + 8
        entries = [
            (256, 3, 1, 3),  # width
            (257, 3, 1, 1),  # height
            (258, 3, 4, bps_off),  # BitsPerSample = 8,8,8,8
            (259, 3, 1, 1),  # Compression = None
            (262, 3, 1, 2),  # Photometric = RGB
            (273, 4, 1, data_off),  # StripOffsets
            (274, 3, 1, 1),  # Orientation = 1
            (277, 3, 1, 4),  # SamplesPerPixel = 4
            (278, 3, 1, 1),  # RowsPerStrip = 1
            (279, 4, 1, len(assoc_pixels)),  # StripByteCounts
            (338, 3, 1, 1),  # ExtraSamples = 1 (associated / premultiplied alpha)
        ]
        tbuf = bytearray(b"II\x2a\x00" + struct.pack("<I", 8) + struct.pack("<H", n_entries))
        for tag, typ, cnt, val in entries:
            if typ == 3 and cnt == 1:
                tbuf += struct.pack("<HHIHH", tag, typ, cnt, val, 0)
            else:
                tbuf += struct.pack("<HHII", tag, typ, cnt, val)
        tbuf += struct.pack("<I", 0) + struct.pack("<HHHH", 8, 8, 8, 8) + assoc_pixels
        assoc_tiff = bytes(tbuf)
        for bg, name in ((ALPHA_BG_GREY128, "grey128"), (ALPHA_BG_WHITE255, "white255")):
            py_tiff = np.asarray(load_canonical_rgb(io.BytesIO(assoc_tiff), background=bg))
            self.assertEqual(tuple(py_tiff[0, 1]), (bg, bg, bg))
            self.assertEqual(tuple(py_tiff[0, 2]), (200, 100, 50))
            if picurate_native is not None:
                _, _, rfmt, rarr = picurate_native.decode_rgb_u8(assoc_tiff, alpha=name)
                self.assertEqual(rfmt, "TIFF")
                np.testing.assert_array_equal(rarr, py_tiff)

        # 3) Truncated JPEG missing trailing EOI marker (`FF D9`) (`RI-12`):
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
        full_py = np.asarray(load_canonical_rgb(io.BytesIO(full_jpeg), background=ALPHA_BG_GREY128))
        np.testing.assert_array_equal(py_j, full_py)

    def test_fifo_skipped_and_leading_dot_stem_parity(self):
        from picurate.common.images import list_directory_relative, standalone_items

        with tempfile.TemporaryDirectory() as tmp:
            PIL.Image.new("RGB", (4, 4)).save(os.path.join(tmp, ".hidden.png"))
            PIL.Image.new("RGB", (4, 4)).save(os.path.join(tmp, "normal.png"))
            fifo_path = os.path.join(tmp, "pipe.png")
            os.mkfifo(fifo_path)

            self.assertEqual(sorted(list_directory_relative(tmp, recursive=True, include_hidden=False)), ["normal.png"])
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
