"""Shared fixed inputs and manifest helpers for the native CPU engine golden tools."""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import random
from pathlib import Path

import numpy as np
import PIL.Image

EMBEDDINGGEMMA2_REPO = "google/embeddinggemma-2"
EMBEDDINGGEMMA2_REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"
SIGLIP2_REPO = "google/siglip2-so400m-patch16-naflex"
SIGLIP2_REVISION = "cc24074f717b612951c2dead130904ab9b65a81e"
PIXAI_TAGGER_REPO = "pixai-labs/pixai-tagger-v1.0"
PIXAI_TAGGER_REVISION = "9fe10addf9326e292da8a85a98ea74cd91b41771"

IMAGE_SPECS = {
    "landscape_320x240": {"width": 320, "height": 240, "seed": 1},
    "portrait_180x320": {"width": 180, "height": 320, "seed": 2},
}

AUDIO_SPECS = {
    "chirp_2s": {"samples": 32000, "sample_rate": 16000, "seed": 1},
    "chord_1s": {"samples": 16010, "sample_rate": 16000, "seed": 2},
}

EG2_QUERY_TEXT = "What causes the northern lights?"
EG2_DOCUMENT_TEXT = "The northern lights are caused by charged particles from the sun."
EG2_ZH_TEXT = "程式碼 def foo(x): return x + 1"
EG2_LONG_TEXT = "The northern lights are caused by charged particles from the sun. " * 42 + "The northern lights are caused by"
# >1,050 tokens with non-multiple-of-32 tail so both the 512-token sliding window and partial 32-key PV blocks are exercised.
EG2_SLIDING_WINDOW_TEXT = (
    " ".join(
        f"Section {i}: geomagnetic substorms accelerate magnetospheric electrons into high-latitude oxygen and nitrogen bands."
        for i in range(68)
    )
    + " Final tail check."
)

SIGLIP2_TEXTS = [
    "a photo of a cat",
    "Hello, 世界! 長髮 藍眼睛",
    "long_hair blue_eyes",
    "word " * 80,
]


def mixed_corpus(count: int = 10000, seed: int = 20261222) -> list[str]:
    """Deterministic mixed-language/code/emoji strings for tokenizer parity checks."""
    rng = random.Random(seed)
    fragments = [
        "a photo of a cat",
        "The quick brown fox jumps over the lazy dog.",
        "Hello, 世界! 長髮 藍眼睛",
        "這是一個關於臺灣夜景與美食的測試句子。",
        "日本語のテストです。カタカナとひらがな。",
        "한국어 테스트 문장입니다.",
        "Emoji: 🐱🚀✨👨‍👩‍👧‍👦",
        "def foo(x):\n    return x + 1",
        "for (let i = 0; i < n; i++) { sum += i; }",
        "SELECT * FROM images WHERE tag = 'cat' AND score > 0.5;",
        "MiXeD CaSe TeXt 12345",
        "URL: https://example.com/a_b?x=1&y=2",
        "combining e\u0301 vs \u00e9",
        "Σίσυφος",
        "İstanbul",
        "zero-shot classification / retrieval",
        "a" * 220,
        "   ",
        "",
        "unknown_symbol_🐊_987",
    ]
    texts = []
    for _ in range(count):
        pieces = [rng.choice(fragments) for _ in range(rng.randint(1, 3))]
        texts.append(" ".join(pieces))
    return texts


def make_image(name: str) -> PIL.Image.Image:
    """Build one deterministic synthetic RGB image from `IMAGE_SPECS` (no RNG dependency)."""
    spec = IMAGE_SPECS[name]
    width, height, seed = spec["width"], spec["height"], spec["seed"]
    yy, xx = np.mgrid[0:height, 0:width].astype(np.int64)
    r = (xx * 255 // max(width - 1, 1) + seed * 17) % 256
    g = (yy * 255 // max(height - 1, 1) + seed * 29) % 256
    b = (((xx // 16 + yy // 16) % 2) * 200 + 20 + seed * 11) % 256
    texture = ((xx * 7 + yy * 11 + seed * 13) % 23 - 11) * 4
    arr = np.stack([r, g, b], axis=-1).astype(np.int64) + texture[..., None]
    return PIL.Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def make_audio(name: str) -> np.ndarray:
    """Build one deterministic synthetic 16 kHz mono float32 waveform in [-0.85, 0.85]."""
    spec = AUDIO_SPECS[name]
    n = int(spec["samples"])
    sr = float(spec["sample_rate"])
    seed = int(spec["seed"])
    t = np.arange(n, dtype=np.float64) / sr
    if seed == 1:
        # Multi-harmonic FM chirp + amplitude envelope across speech/acoustic formants (160..3400 Hz).
        phase = 2.0 * np.pi * (180.0 * t + 650.0 * (t**2) + 12.0 * np.sin(2.0 * np.pi * 3.5 * t))
        env = 0.35 + 0.45 * np.sin(np.pi * np.clip(t / max(t[-1], 1e-6), 0.0, 1.0)) ** 2
        sig = env * (0.60 * np.sin(phase) + 0.25 * np.sin(2.3 * phase + 0.4) + 0.15 * np.cos(4.1 * phase - 0.7))
    else:
        # Multi-tone chord with transient pulse envelope (16,010 samples exercises pad_to_multiple_of=128).
        env = np.exp(-1.8 * ((t - 0.35) ** 2) / 0.18) * 0.55 + 0.25 * (1.0 - 0.4 * t)
        sig = env * (
            0.45 * np.sin(2.0 * np.pi * 261.63 * t)
            + 0.30 * np.sin(2.0 * np.pi * 329.63 * t + 0.3)
            + 0.25 * np.sin(2.0 * np.pi * 1174.66 * t + 1.1)
        )
    return np.clip(sig, -0.85, 0.85).astype(np.float32)


def write_wav_f32(path: Path, samples: np.ndarray, sample_rate: int = 16000) -> None:
    """Write a 32-bit IEEE float mono WAV file without third-party dependencies (bit-exact f32 payload)."""
    import struct

    pcm = np.ascontiguousarray(samples, dtype="<f4").reshape(-1)
    data_bytes = pcm.tobytes()
    byte_rate = sample_rate * 4
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(data_bytes),
        b"WAVE",
        b"fmt ",
        16,
        3,  # WAVE_FORMAT_IEEE_FLOAT
        1,  # mono
        sample_rate,
        byte_rate,
        4,  # block_align
        32,  # bits_per_sample
        b"data",
        len(data_bytes),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + data_bytes)


def package_versions() -> dict[str, str | None]:
    """Versions of the reference stack that generated a golden file."""
    names = ["torch", "torchvision", "transformers", "sentence-transformers", "tokenizers", "huggingface-hub"]
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def host_info() -> dict:
    """CPU model, ISA flags and Python platform, for benchmark records."""
    model = None
    flags: list[str] = []
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as stream:
            for line in stream:
                if line.startswith("model name") and model is None:
                    model = line.split(":", 1)[1].strip()
                elif line.startswith("flags") and not flags:
                    flags = line.split(":", 1)[1].split()
                elif model is not None and flags:
                    break
    except OSError:
        pass
    wanted = ("avx2", "fma", "avx512f", "avx512_vnni", "avx_vnni", "amx_int8", "avx512_bf16")
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_model": model,
        "isa_flags": [flag for flag in wanted if flag in flags],
    }


def array_info(array: np.ndarray) -> dict:
    """Shape, dtype and content digest used to compare regenerated golden files."""
    contiguous = np.ascontiguousarray(array)
    return {
        "shape": list(contiguous.shape),
        "dtype": str(contiguous.dtype),
        "sha256": hashlib.sha256(contiguous.tobytes()).hexdigest(),
    }


def save_sample(path: Path, arrays: dict[str, np.ndarray]) -> dict[str, dict]:
    """Write one sample `.npz` and return its per-array manifest entries."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)  # pyright: ignore[reportArgumentType]
    return {name: array_info(value) for name, value in arrays.items()}


def resolve_golden_file(golden_root: Path, relative: str) -> Path:
    """Locate a golden `.npz` relative to `golden_root` or its parent directory."""
    for base in (golden_root, golden_root.parent):
        candidate = base / relative
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"golden file {relative!r} not found under {golden_root} or its parent")


def read_raw_f32(path: Path, shape: list[int] | tuple[int, ...]) -> np.ndarray:
    expected = int(np.prod(shape))
    values = np.fromfile(path, dtype="<f4")
    if values.size != expected:
        raise AssertionError(f"{path}: expected {expected} f32 values for shape {shape}, got {values.size}")
    return values.reshape(shape)


def read_raw_i64(path: Path, shape: list[int] | tuple[int, ...]) -> np.ndarray:
    expected = int(np.prod(shape))
    values = np.fromfile(path, dtype="<i8")
    if values.size != expected:
        raise AssertionError(f"{path}: expected {expected} i64 values for shape {shape}, got {values.size}")
    return values.reshape(shape)


def read_raw_i32(path: Path, shape: list[int] | tuple[int, ...]) -> np.ndarray:
    expected = int(np.prod(shape))
    values = np.fromfile(path, dtype="<i4")
    if values.size != expected:
        raise AssertionError(f"{path}: expected {expected} i32 values for shape {shape}, got {values.size}")
    return values.reshape(shape)


def read_raw_u8(path: Path, shape: list[int] | tuple[int, ...] | None = None) -> np.ndarray:
    values = np.fromfile(path, dtype=np.uint8)
    if shape is not None:
        expected = int(np.prod(shape))
        if values.size != expected:
            raise AssertionError(f"{path}: expected {expected} u8 values for shape {shape}, got {values.size}")
        return values.reshape(shape)
    return values


def compare_tensor(got: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    if got.shape != reference.shape:
        raise AssertionError(f"shape {got.shape} != golden {reference.shape}")
    diff = np.abs(got.astype(np.float64) - reference.astype(np.float64))
    max_abs = float(diff.max()) if diff.size else 0.0
    scale = float(np.abs(reference.astype(np.float64)).max()) if reference.size else 0.0
    return max_abs, max_abs / max(scale, 1e-12)


def free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
