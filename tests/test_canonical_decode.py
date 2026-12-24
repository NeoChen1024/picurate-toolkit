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


if __name__ == "__main__":
    unittest.main()
