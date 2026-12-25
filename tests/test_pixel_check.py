import io
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import PIL.Image
import PIL.ImageDraw

from picurate.common import images
from picurate.dedupe import pixel_check as pc

try:
    import picurate_native
except ImportError:
    picurate_native = None


def picture(w=640, h=480, seed=0) -> PIL.Image.Image:
    """Smooth shading with dark line art on top: enough texture for JPEG ringing, like an illustration."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.stack([128 + 80 * np.sin(x / (40 + 10 * c) + c) * np.cos(y / (55 + 7 * c)) for c in range(3)], axis=2)
    img = PIL.Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB")
    draw = PIL.ImageDraw.Draw(img)
    for _ in range(25):
        x0, y0, x1, y1 = rng.integers(0, w), rng.integers(0, h), rng.integers(0, w), rng.integers(0, h)
        draw.line((int(x0), int(y0), int(x1), int(y1)), fill=(20, 20, 30), width=int(rng.integers(1, 4)))
    return img


def jpeg(img: PIL.Image.Image, q: int) -> PIL.Image.Image:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=q)
    buf.seek(0)
    return PIL.Image.open(buf).convert("RGB")


def flat_pair(box: tuple[int, int, int, int], delta: int, side: int = 128) -> tuple[PIL.Image.Image, PIL.Image.Image]:
    """A flat grey picture and a copy with ``delta`` added inside ``box`` (x0, x1, y0, y1)."""
    a = np.full((side, side, 3), 100, dtype=np.uint8)
    b = a.copy()
    x0, x1, y0, y1 = box
    b[y0:y1, x0:x1] += delta
    return PIL.Image.fromarray(a), PIL.Image.fromarray(b)


# name: (box, delta, verdict, peak, sum of the difference over the 128x128 picture). The blur keeps a flat region
# flat and keeps the sum, so the values follow from the geometry: the peak is the delta wherever a 16x16 window fits
# inside the box, and the mean is delta * area / 16384. Each pair of cases is on the two sides of one limit and
# passes every other limit; the two dots are too small for a window, so their peak is the blurred sum over 256.
LIMIT_CASES: dict[str, tuple[tuple[int, int, int, int], int, str, float, int]] = {
    "mean at 3": ((0, 128, 0, 128), 3, pc.SAME, 3.0, 3 * 16384),
    "mean above 3": ((0, 128, 0, 128), 4, pc.DIFFERENT, 4.0, 4 * 16384),
    "peak at 12": ((0, 28, 0, 128), 12, pc.SAME, 12.0, 12 * 28 * 128),
    "peak above 12": ((0, 28, 0, 128), 13, pc.DIFFERENT, 13.0, 13 * 28 * 128),
    "peak within 20 times the mean": ((0, 40, 0, 40), 10, pc.SAME, 10.0, 10 * 40 * 40),
    "peak above 20 times the mean": ((0, 24, 0, 24), 10, pc.DIFFERENT, 10.0, 10 * 24 * 24),
    "dot with a peak below 0.5": ((63, 65, 63, 65), 30, pc.SAME, 108 / 256, 108),
    "dot with a peak above 0.5": ((63, 65, 63, 65), 32, pc.DIFFERENT, 132 / 256, 132),
}


class LimitTests(unittest.TestCase):
    """The verdict limits, on pictures whose peak and mean are known without running either implementation."""

    def test_reference_verdicts_change_exactly_at_each_limit(self):
        for name, (box, delta, status, peak, total) in LIMIT_CASES.items():
            v = pc.compare_images(*flat_pair(box, delta))
            self.assertEqual((v.status, v.peak), (status, peak), name)
            self.assertAlmostEqual(v.mean, total / 16384, places=6, msg=name)

    def test_reference_refuses_an_aspect_ratio_beyond_one_percent(self):
        flat = PIL.Image.new("RGB", (400, 200), (100, 100, 100))
        within = pc.compare_images(flat, flat.resize((400, 201)))  # 0.5 % apart
        self.assertEqual((within.status, within.peak), (pc.SAME, 0.0))
        beyond = pc.compare_images(flat, flat.resize((400, 203)))  # 1.5 % apart: nothing else differs
        self.assertEqual((beyond.status, beyond.peak), (pc.ASPECT, None))

    @unittest.skipIf(picurate_native is None, "picurate_native is not installed")
    def test_native_verdicts_match_the_reference_and_the_expected_values(self):
        base = picture()
        edited = base.copy()
        PIL.ImageDraw.Draw(edited).text((500, 440), "@artist", fill=(255, 255, 255), font_size=14)
        flat = PIL.Image.new("RGB", (400, 200), (100, 100, 100))
        pictures = {name: flat_pair(box, delta) for name, (box, delta, *_) in LIMIT_CASES.items()}
        pictures["aspect within 1 %"] = (flat, flat.resize((400, 201)))
        pictures["aspect beyond 1 %"] = (flat, flat.resize((400, 203)))
        pictures["local edit"] = (base, edited)
        pictures["half size"] = (base, jpeg(base.resize((320, 240), PIL.Image.Resampling.LANCZOS), 85))
        for q in (95, 80, 60, 40, 20, 5):
            pictures[f"jpeg quality {q}"] = (base, jpeg(base, q))

        with tempfile.TemporaryDirectory() as tmp:
            pairs = []
            for k, (a, b) in enumerate(pictures.values()):
                pairs.append((os.path.join(tmp, f"{k}a.png"), os.path.join(tmp, f"{k}b.png")))
                a.save(pairs[-1][0])
                b.save(pairs[-1][1])
            native = picurate_native.check_pixel_pairs(pairs, workers=1, buffer_bytes=64 << 20, progress=None)
            # The reference decodes with Pillow here, so the two sides share no code.
            with mock.patch.object(images, "_try_native_decode_rgb", return_value=None):
                reference = [pc.compare_files(a, b) for a, b in pairs]

        statuses = set()
        for name, (status, peak, mean, _message), ref in zip(pictures, native, reference):
            statuses.add(status)
            self.assertEqual((status, peak), (ref.status, ref.peak), name)
            if ref.mean is not None:
                self.assertAlmostEqual(mean, ref.mean, places=4, msg=name)
            if name in LIMIT_CASES:
                self.assertEqual((status, peak), LIMIT_CASES[name][2:4], name)
        self.assertEqual(statuses, {pc.SAME, pc.DIFFERENT, pc.ASPECT})


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.img = picture()

    def test_compression_only_passes(self):
        for q in (90, 75, 60):
            v = pc.compare_images(self.img, jpeg(self.img, q))
            self.assertTrue(v.same, (q, v))
        half = jpeg(self.img.resize((320, 240), PIL.Image.Resampling.LANCZOS), 85)
        self.assertTrue(pc.compare_images(self.img, half).same)
        identical = pc.compare_images(self.img, self.img.copy())
        self.assertEqual((identical.status, identical.peak, identical.mean), (pc.SAME, 0.0, 0.0))

    def test_local_edit_fails(self):
        edited = self.img.copy()
        PIL.ImageDraw.Draw(edited).text((500, 440), "@artist", fill=(255, 255, 255), font_size=14)
        v = pc.compare_images(self.img, jpeg(edited, 90))
        self.assertEqual(v.status, pc.DIFFERENT, v)

    def test_local_edit_on_a_lossless_copy_fails_by_the_peak_ratio(self):
        # The case a peak threshold alone misses: everything identical except one small mark.
        edited = self.img.copy()
        PIL.ImageDraw.Draw(edited).rectangle((300, 200, 302, 202), fill=(250, 250, 250))  # a 3x3 px mark
        v = pc.compare_images(self.img, edited)
        self.assertLessEqual(v.peak, pc.MAX_PEAK)
        self.assertEqual(v.status, pc.DIFFERENT, v)

    def test_global_colour_change_fails(self):
        arr = np.asarray(self.img, dtype=np.int16) + np.array([8, 0, -8], dtype=np.int16)
        tinted = PIL.Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
        self.assertEqual(pc.compare_images(self.img, jpeg(tinted, 90)).status, pc.DIFFERENT)

    def test_transparency_is_composited(self):
        rgba = self.img.convert("RGBA")
        rgba.putalpha(PIL.Image.new("L", rgba.size, 255))
        arr = np.asarray(rgba).copy()
        arr[:50, :50, 3] = 0  # transparent corner
        hidden_a, hidden_b = arr.copy(), arr.copy()
        hidden_a[:50, :50, :3] = 0
        hidden_b[:50, :50, :3] = 255  # different colours under full transparency
        with tempfile.TemporaryDirectory() as tmp:
            pa, pb = os.path.join(tmp, "a.png"), os.path.join(tmp, "b.png")
            PIL.Image.fromarray(hidden_a, "RGBA").save(pa)
            PIL.Image.fromarray(hidden_b, "RGBA").save(pb)
            self.assertEqual(pc.compare_files(pa, pb).peak, 0.0)


class CheckPairsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = picture()
        other = picture(seed=1)
        self.paths = {}
        for name, img in [("a", base), ("b", jpeg(base, 80)), ("c", jpeg(base, 70)), ("x", other), ("y", jpeg(other, 85))]:
            path = os.path.join(self.tmp.name, f"{name}.png")
            img.save(path)
            self.paths[name] = path

    def tearDown(self):
        self.tmp.cleanup()

    def pairs(self, *names):
        return [(self.paths[a], self.paths[b]) for a, b in names]

    def test_results_in_order_and_each_image_decoded_once(self):
        calls = []
        real = pc.load_rgb

        def counting(path):
            calls.append(os.path.basename(path))
            return real(path)

        with mock.patch.object(pc, "load_rgb", counting):
            verdicts = pc.check_pairs(self.pairs(("a", "b"), ("x", "y"), ("b", "c"), ("a", "c"), ("a", "x")), workers=1)
        self.assertEqual([v.status for v in verdicts], [pc.SAME, pc.SAME, pc.SAME, pc.SAME, pc.DIFFERENT])
        self.assertEqual(sorted(calls), ["a.png", "b.png", "c.png", "x.png", "y.png"])

    def test_parallel_matches_serial(self):
        pairs = self.pairs(("a", "b"), ("x", "y"), ("a", "x"))
        self.assertEqual(pc.check_pairs(pairs, workers=2), pc.check_pairs(pairs, workers=1))
