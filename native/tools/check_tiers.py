"""Verify that every ISA tier of the host gives the same bits, and compare them with stored golden samples.

The engine promises that a result does not depend on the ISA tier (`avx2`, `avx-vnni`, `avx512f`, `avx512`). A database
binding relies on this promise: it names the precision and no tier. This tool encodes a fixed set of texts, synthetic
images and synthetic audio with `picurate-cpu encode` on each tier that the CPU supports and compares the raw outputs
bit for bit.

The tool also keeps one golden sample for each model directory: the raw output of every case. A later run on any
host must give the same bits, so the tool finds a numeric change of the engine. A golden sample belongs to one file
of weights (the name holds the SHA-256 of `model.safetensors`). `--update` writes the samples after the tiers agree.

One host does not have all tiers. Run the tool on an AVX-512 VNNI host and on an AVX-VNNI host, with the same
golden directory, to cover the four tiers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from _common import (
    EG2_DOCUMENT_TEXT,
    EG2_LONG_TEXT,
    EG2_QUERY_TEXT,
    EG2_SLIDING_WINDOW_TEXT,
    EG2_ZH_TEXT,
    SIGLIP2_TEXTS,
    host_info,
    make_image,
    write_wav_f32,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = (
    "embeddinggemma2",
    "embeddinggemma2-int8",
    "siglip2",
    "siglip2-int8",
    "pixai-tagger",
    "pixai-tagger-int8",
)
# Lengths around one 32-key attention block and one 16-key panel, an empty text and a text of one character.
EXTRA_TEXTS = ["", "a", "a photo of " + "very " * 9 + "old tree", "token " * 31, "token " * 33, "x" * 300]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", type=Path, default=ROOT / "target" / "release" / "picurate-cpu")
    parser.add_argument(
        "--model-dir",
        type=Path,
        action="append",
        default=None,
        help="Packed model directory; repeat for more. Default: every directory of native/models that exists.",
    )
    parser.add_argument("--golden-dir", type=Path, default=ROOT / "golden" / "tiers")
    parser.add_argument("--tiers", default=None, help="Comma-separated --isa values. Default: every tier of this CPU.")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--update", action="store_true", help="Write the golden samples from this run.")
    return parser.parse_args()


def host_tiers() -> list[str]:
    """The `--isa` values that this CPU can run."""
    flags = set(host_info()["isa_flags"])
    tiers = ["avx2"]
    if "avx_vnni" in flags:
        tiers.append("avx-vnni")
    if "avx512f" in flags:
        tiers.append("avx512f")
    if "avx512_vnni" in flags:
        tiers.append("avx512")
    return tiers


def _images(temp: Path) -> list[Path]:
    """Lossless PNG files: two full synthetic pictures and two crops with sizes that are no multiple of a patch."""
    landscape = make_image("landscape_320x240")
    portrait = make_image("portrait_180x320")
    pictures = {
        "landscape": landscape,
        "portrait": portrait,
        "crop_97x61": landscape.crop((11, 7, 108, 68)),
        "crop_16x16": portrait.crop((40, 40, 56, 56)),
    }
    paths = []
    for name, picture in pictures.items():
        path = temp / f"{name}.png"
        picture.save(path)
        paths.append(path)
    return paths


def _audios(temp: Path) -> list[Path]:
    """Two waveforms from integer arithmetic only, so every host writes the same samples.

    The lengths are 2 s and 16,010 samples; the second one ends inside a frame.
    """
    paths = []
    for name, count in (("saw_2s", 32000), ("saw_16010", 16010)):
        index = np.arange(count, dtype=np.int64)
        saw = (index * 7919) % 1024 - 512
        level = (index // 640) % 16 + 1
        path = temp / f"{name}.wav"
        write_wav_f32(path, (saw * level).astype(np.float32) / 16384.0)
        paths.append(path)
    return paths


def _cases(kind: str, images: list[Path], audios: list[Path], has_audio: bool) -> dict[str, list[Any]]:
    """Case name -> `encode` records, for the model kind of `config.json`."""
    image_paths = [str(p) for p in images]
    if kind in ("siglip2", "siglip2_text"):
        cases: dict[str, list[Any]] = {"text": SIGLIP2_TEXTS + EXTRA_TEXTS}
        if kind == "siglip2":
            cases["image_256"] = [{"images": [p], "seq_len": 256} for p in image_paths]
            cases["image_1024"] = [{"images": [p], "seq_len": 1024} for p in image_paths[:2]]
        return cases
    if kind in ("embeddinggemma2", "embeddinggemma2_text"):
        texts = [EG2_QUERY_TEXT, EG2_DOCUMENT_TEXT, EG2_ZH_TEXT, EG2_LONG_TEXT, EG2_SLIDING_WINDOW_TEXT]
        cases = {"text": texts + EXTRA_TEXTS}
        if kind == "embeddinggemma2":
            cases["image"] = [{"images": [p]} for p in image_paths]
            cases["text_and_image"] = [{"text": f"<|image|> {EG2_QUERY_TEXT}", "images": [image_paths[0]]}]
            if has_audio:
                cases["audio"] = [{"audios": [str(p)]} for p in audios]
        return cases
    if kind == "pixai_tagger":
        return {"image": [{"images": [p]} for p in image_paths]}
    raise ValueError(f"unknown model kind {kind!r}")


def _encode(binary: Path, model_dir: Path, records: list[Any], isa: str, threads: int, temp: Path, label: str) -> bytes:
    record_file = temp / f"{label}.json"
    output = temp / f"{label}.f32"
    record_file.write_text(json.dumps(records), encoding="utf-8")
    command = [str(binary), "encode", "--model-dir", str(model_dir), "--isa", isa, "--threads", str(threads)]
    command += ["--input-file", str(record_file), "--output", str(output)]
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(f"command failed ({result.returncode}): {' '.join(command)}\n{result.stderr.strip()}")
    return output.read_bytes()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def _difference(a: bytes, b: bytes) -> str:
    if len(a) != len(b):
        return f"{len(a)} bytes against {len(b)} bytes"
    x, y = np.frombuffer(a, dtype="<f4"), np.frombuffer(b, dtype="<f4")
    differing = int((x.view(np.uint32) != y.view(np.uint32)).sum())
    return f"{differing} of {x.size} values differ, largest difference {float(np.abs(x - y).max()):.3e}"


def main() -> int:
    args = _parse_args()
    tiers = args.tiers.split(",") if args.tiers else host_tiers()
    model_dirs = args.model_dir or [ROOT / "models" / name for name in DEFAULT_MODELS if (ROOT / "models" / name).is_dir()]
    if not model_dirs:
        print("FAIL  no model directory: pass --model-dir")
        return 1
    failures = 0

    def check(condition: bool, message: str) -> None:
        nonlocal failures
        print(f"{'PASS' if condition else 'FAIL'}  {message}")
        failures += not condition

    print(f"tiers of this host: {', '.join(tiers)}")
    if len(tiers) == 1:
        print("NOTE  one tier only: the tiers are not compared here, only the golden samples")
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        images = _images(temp)
        audios = _audios(temp)
        for model_dir in model_dirs:
            config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
            kind, precision = config["model"], config["precision"]
            weights = _file_sha256(model_dir / "model.safetensors")
            name = f"{kind}-{precision}-{weights[:16]}"
            golden_dir = args.golden_dir / name
            manifest_path = golden_dir / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
            if manifest is None and not args.update:
                print(f"NOTE  {name}: no golden sample in {golden_dir}; run with --update to write it")
            new_manifest: dict[str, Any] = {"model": kind, "precision": precision, "weights_sha256": weights, "cases": {}}
            new_outputs: dict[str, bytes] = {}
            failures_before = failures
            has_audio = "audio" in config.get("config", {})
            for case, records in _cases(kind, images, audios, has_audio).items():
                try:
                    outputs = {
                        isa: _encode(args.binary, model_dir, records, isa, args.threads, temp, f"{name}.{case}.{isa}")
                        for isa in tiers
                    }
                except RuntimeError as error:
                    check(False, f"{name} {case}: {error}")
                    continue
                first = outputs[tiers[0]]
                for isa in tiers[1:]:
                    same = outputs[isa] == first
                    detail = "" if same else f": {_difference(first, outputs[isa])}"
                    check(same, f"{name} {case}: {isa} gives the bits of {tiers[0]}{detail}")
                digest = hashlib.sha256(first).hexdigest()
                new_manifest["cases"][case] = {"records": len(records), "values": len(first) // 4, "sha256": digest}
                if manifest is not None and not args.update:
                    stored = manifest["cases"].get(case)
                    if stored is None:
                        check(False, f"{name} {case}: the golden sample has no such case; run with --update")
                        continue
                    same = stored["sha256"] == digest
                    detail = ""
                    if not same and (golden_dir / f"{case}.f32").exists():
                        detail = f": {_difference((golden_dir / f'{case}.f32').read_bytes(), first)}"
                    check(same, f"{name} {case}: {tiers[0]} gives the bits of the golden sample{detail}")
                new_outputs[case] = first
            if args.update and failures == failures_before:
                golden_dir.mkdir(parents=True, exist_ok=True)
                for case, output in new_outputs.items():
                    (golden_dir / f"{case}.f32").write_bytes(output)
                manifest_path.write_text(json.dumps(new_manifest, indent=1) + "\n", encoding="utf-8")
                print(f"WROTE {manifest_path}")
            elif args.update:
                print(f"NOTE  {name}: the tiers disagree, no golden sample written")
    if failures:
        print(f"TIER CHECK FAILED: {failures} failure(s)")
        return 1
    print("TIER CHECK PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
