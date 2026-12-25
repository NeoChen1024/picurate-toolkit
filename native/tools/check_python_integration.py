#!/usr/bin/env python3
"""End-to-end Phase 4 verification: picurate dedupe & picurate gui Culling with picurate-cpu serve.

Validates on real photographs:
1. `picurate dedupe run` over Unix domain socket (`--native-endpoint unix://...`):
   - skips corrupt files per-item without failing the batch;
   - writes unnormalized float16 vectors to `embeddings.sqlite` bound to
     `naflexvit_so400m_patch16_siglip.v2_webli:native-w8a8+<isa>@1024`;
   - auto-decides JPEG compression-only duplicate pairs and holds edited pairs in `pending`.
2. Strict 3-way `ModelMismatchError` database isolation across:
   - `naflexvit_so400m_patch16_siglip.v2_webli@1024` (PyTorch)
   - `naflexvit_so400m_patch16_siglip.v2_webli:native-fp32@1024` (Rust FP32)
   - `naflexvit_so400m_patch16_siglip.v2_webli:native-w8a8+<isa>@1024` (Rust W8A8, one ISA tier)
   and clean rebinding under `--force-update`.
3. `picurate dedupe calibrate` and `picurate dedupe encode-test` through `--native-endpoint`.
4. `picurate gui` Culling (`CullingTab.text_available()` and `QueryEncoders` text & external
   image cosine scoring + mismatch refusal).
"""

from __future__ import annotations

import argparse
import io
import os
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from click.testing import CliRunner
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
NATIVE_DIR = REPO_ROOT / "native"


def _load_real_photos(image_dir: Path | None, count: int = 6) -> list[tuple[bytes, str]]:
    """Return `count` real photograph byte payloads (with captions when from Flickr30k parquet)."""
    if image_dir is not None:
        exts = {".jpg", ".jpeg", ".png", ".webp"}
        files: list[Path] = []
        for root, dirs, names in os.walk(image_dir):
            dirs.sort()
            for name in sorted(names):
                p = Path(root) / name
                if p.suffix.lower() in exts and p.is_file():
                    files.append(p)
                    if len(files) >= count:
                        break
            if len(files) >= count:
                break
        if len(files) < count:
            raise RuntimeError(f"need at least {count} images in {image_dir}, found {len(files)}")
        return [(p.read_bytes(), p.stem) for p in files]

    try:
        import pyarrow.parquet as pq
        from huggingface_hub import snapshot_download

        snap = Path(
            snapshot_download(
                "nlphuji/flickr30k",
                revision="cd91f9a00273ce2e1584511cba8c10b917c488a3",
                repo_type="dataset",
                allow_patterns=["TEST/test/*.parquet"],
                local_files_only=True,
            )
        )
        shards = sorted((snap / "TEST" / "test").glob("*.parquet"))
    except Exception:
        shards = []
    if shards:
        import pyarrow.parquet as pq

        table = pq.read_table(shards[0], columns=["image", "caption"])
        imgs = table["image"].to_pylist()
        caps = table["caption"].to_pylist()
        out: list[tuple[bytes, str]] = []
        for idx in range(min(count, len(imgs))):
            raw = imgs[idx]["bytes"]
            cap_list = caps[idx]
            cap = cap_list[0] if isinstance(cap_list, list) and cap_list else "a photograph"
            out.append((raw, str(cap)))
        if len(out) >= count:
            return out

    raise RuntimeError("No cached Flickr30k parquet shard found and --image-dir was not provided")


def _start_daemon(binary: Path, gemma_dir: Path, siglip_dir: Path, sock_path: Path, isa: str) -> subprocess.Popen[str]:
    from picurate.common.native_client import NativeDaemonClient

    proc = subprocess.Popen(
        [
            str(binary),
            "serve",
            "--embeddinggemma-dir",
            str(gemma_dir),
            "--siglip2-dir",
            str(siglip_dir),
            "--port",
            "0",
            "--unix-socket",
            str(sock_path),
            "--threads",
            "4",
            "--worker-groups",
            "1",
            "--decode-threads",
            "2",
            "--request-timeout-ms",
            "120000",
            "--isa",
            isa,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    client = NativeDaemonClient(f"unix://{sock_path}", timeout=5.0)
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate()
            raise RuntimeError(f"daemon failed to start:\nstdout={out}\nstderr={err}")
        try:
            client.list_models()
            client.close()
            return proc
        except Exception:
            time.sleep(0.05)
    proc.kill()
    raise RuntimeError(f"daemon at {sock_path} did not become ready")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=NATIVE_DIR / "target" / "release" / "picurate-cpu")
    parser.add_argument("--gemma-dir", type=Path, default=NATIVE_DIR / "models" / "embeddinggemma2-int8")
    parser.add_argument("--siglip-w8a8-dir", type=Path, default=NATIVE_DIR / "models" / "siglip2-int8")
    parser.add_argument("--siglip-fp32-dir", type=Path, default=NATIVE_DIR / "models" / "siglip2")
    parser.add_argument("--image-dir", type=Path, default=None)
    parser.add_argument("--isa", default="auto")
    args = parser.parse_args()

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from picurate.curate.culling import CullingTab, QueryEncoders
    from picurate.curate.scores import EmbeddingIndex
    from picurate.dedupe.cli import cli as dedupe_cli
    from picurate.dedupe.db_store import EmbeddingDB, ModelMismatchError
    from picurate.dedupe.review import ReviewDB
    from picurate.project.project import EMBEDDINGS, REVIEW, Project

    failures = 0

    def check(cond: bool, msg: str) -> None:
        nonlocal failures
        status = "PASS" if cond else "FAIL"
        print(f"  [{status}] {msg}")
        if not cond:
            failures += 1

    photos = _load_real_photos(args.image_dir, count=6)

    with tempfile.TemporaryDirectory(prefix="picurate-py-int-") as tmp_str:
        tmp = Path(tmp_str)
        src_dir = tmp / "library"
        ext_dir = tmp / "external"
        proj_dir = tmp / "project"
        src_dir.mkdir()
        ext_dir.mkdir()

        captions: list[str] = []
        for idx, (raw, cap) in enumerate(photos):
            captions.append(cap)
            with Image.open(io.BytesIO(raw)) as im:
                rgb = im.convert("RGB")
                rgb.save(src_dir / f"photo_{idx:02d}.png", format="PNG")
                if idx == 0:
                    # Compression-only duplicate of photo_00
                    rgb.save(src_dir / "photo_00_dup.jpg", format="JPEG", quality=92)
                    # External copy for CullingTab QueryEncoders.encode_image test
                    rgb.save(ext_dir / "external_query.png", format="PNG")
                elif idx == 1:
                    # Visible edit on photo_01 (must be caught by pixel-check and kept pending)
                    edited = rgb.copy()
                    draw = ImageDraw.Draw(edited)
                    w, h = edited.size
                    draw.rectangle((w - 110, h - 46, w - 8, h - 8), fill=(240, 30, 30))
                    edited.save(src_dir / "photo_01_edit.png", format="PNG")

        # Unreadable corrupt image file (must be warned & skipped without aborting batch)
        (src_dir / "corrupt.jpg").write_bytes(b"\xff\xd8\xff\xe0truncated-corrupt-jpeg")

        project = Project(str(proj_dir), create=True)
        project.import_images([str(src_dir)])
        project.close()

        w8a8_sock = tmp / "w8a8.sock"
        fp32_sock = tmp / "fp32.sock"
        w8a8_ep = f"unix://{w8a8_sock}"
        fp32_ep = f"unix://{fp32_sock}"

        print("1. Starting W8A8 picurate-cpu daemon over Unix domain socket...")
        srv_w8a8 = _start_daemon(args.binary, args.gemma_dir, args.siglip_w8a8_dir, w8a8_sock, args.isa)
        srv_fp32: subprocess.Popen[str] | None = None
        try:
            runner = CliRunner()
            res = runner.invoke(
                dedupe_cli,
                [
                    "run",
                    str(proj_dir),
                    "--native-endpoint",
                    w8a8_ep,
                    "-c",
                    "cpu",
                    "-b",
                    "3",
                    "-j",
                    "2",
                    "--threshold",
                    "0.1",
                    "--review-threshold",
                    "3.0",
                ],
            )
            check(res.exit_code == 0, f"picurate dedupe run exited 0 ({res.output.strip()[:120]})")

            emb_path = proj_dir / EMBEDDINGS
            with sqlite3.connect(emb_path) as conn:
                meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
                rows = conn.execute("SELECT path, width, height, format, embedding FROM embeddings ORDER BY path").fetchall()

            # The tier comes from /health, not from /v1/models, so that the expected ID is independent of the binding.
            from picurate.common.native_client import NativeDaemonClient

            daemon_isa = NativeDaemonClient(w8a8_ep, timeout=5.0)._request_json("GET", "/health")["isa"]
            expected_w8a8_id = f"naflexvit_so400m_patch16_siglip.v2_webli:native-w8a8+{daemon_isa}@1024"
            check(
                meta.get("model_id") == expected_w8a8_id and meta.get("dim") == "1152" and len(rows) == 8,
                f"embeddings.sqlite bound to {meta.get('model_id')!r} with {len(rows)} valid rows (corrupt.jpg skipped)",
            )

            by_path = {r[0]: np.frombuffer(r[4], dtype=np.float16).astype(np.float32) for r in rows}
            norm0 = float(np.linalg.norm(by_path["photo_00.png"]))
            dist_dup = float(np.linalg.norm(by_path["photo_00.png"] - by_path["photo_00_dup.jpg"]))
            dist_other = float(np.linalg.norm(by_path["photo_00.png"] - by_path["photo_02.png"]))
            check(
                8.0 < norm0 < 25.0 and dist_dup < 3.0 and dist_other > 5.0 and dist_dup < dist_other * 0.5,
                f"Stored vectors are unnormalized (norm={norm0:.2f}, dup_L2={dist_dup:.4f}, other_L2={dist_other:.2f})",
            )

            with ReviewDB(str(proj_dir / REVIEW)) as rev:
                decided = rev.groups("decided")
                pending = rev.groups("pending")
                check(
                    len(decided) == 1 and decided[0].pixel == "same" and len(pending) == 1 and pending[0].pixel == "different",
                    f"review.sqlite auto-decided compression pair (decided={len(decided)}) and held edited pair (pending={len(pending)})",
                )

            print("2. Testing calibrate and encode-test subcommands via --native-endpoint...")
            res_cal = runner.invoke(
                dedupe_cli,
                [
                    "calibrate",
                    str(proj_dir),
                    "--native-endpoint",
                    w8a8_ep,
                    "--skip-update",
                    "-c",
                    "cpu",
                    "-s",
                    "5",
                    "--variants",
                    "jpeg90,half",
                    "-b",
                    "4",
                    "-j",
                    "2",
                ],
            )
            check(
                res_cal.exit_code == 0 and "jpeg90" in res_cal.output and "nearest-other" in res_cal.output,
                "picurate dedupe calibrate synthesized & scored variants against native W8A8 DB",
            )

            res_et = runner.invoke(
                dedupe_cli,
                [
                    "encode-test",
                    "--native-endpoint",
                    w8a8_ep,
                    "-c",
                    "cpu",
                    str(src_dir / "photo_00.png"),
                    str(src_dir / "photo_00_dup.jpg"),
                    str(src_dir / "photo_02.png"),
                ],
            )
            check(
                res_et.exit_code == 0 and "Feature matrix shape: (3, 1152)" in res_et.output,
                "picurate dedupe encode-test printed (3, 1152) Euclidean distance matrix",
            )

            print("3. Testing CullingTab & QueryEncoders (offscreen Qt) + 3-way ModelMismatchError binding...")
            from PySide6.QtWidgets import QApplication

            _app = QApplication.instance() or QApplication(sys.argv[:1])
            proj_ro = Project(str(proj_dir))
            try:
                items = list(proj_ro.items)
                emb_index = EmbeddingIndex.load(emb_path, items)
                tab = CullingTab(proj_ro, native_endpoint=w8a8_ep)
                tab.index = emb_index
                check(tab.text_available(), f"CullingTab.text_available() is True for {emb_index.model_id}")

                q_enc = QueryEncoders(emb_index.model_id, native_endpoint=w8a8_ep)
                try:
                    q_txt = q_enc.encode_text(captions[0])
                    txt_scores = emb_index.cosine(q_txt[None])[:, 0]
                    valid_scores = txt_scores[~np.isnan(txt_scores)]
                    check(
                        q_txt.shape == (1152,) and float(np.linalg.norm(q_txt)) > 5.0 and len(valid_scores) == 8,
                        f"QueryEncoders.encode_text scored 8 items (top cosine={float(np.nanmax(txt_scores)):.3f})",
                    )

                    q_img = q_enc.encode_image(str(ext_dir / "external_query.png"))
                    img_scores = emb_index.cosine(q_img[None])[:, 0]
                    check(
                        float(np.nanmax(img_scores)) > 0.9999,
                        f"QueryEncoders.encode_image matched photo_00 with cosine={float(np.nanmax(img_scores)):.6f}",
                    )
                finally:
                    q_enc.close()
                tab.shutdown()
            finally:
                proj_ro.close()

            # Refusal 1: QueryEncoders without --native-endpoint on a :native-w8a8 DB
            no_ep_rejected = False
            try:
                QueryEncoders(expected_w8a8_id).encode_image(str(ext_dir / "external_query.png"))
            except ModelMismatchError:
                no_ep_rejected = True
            check(no_ep_rejected, "QueryEncoders without --native-endpoint refuses external image on native DB")

            # Refusal 2: PyTorch model_id vs :native-w8a8 DB
            pytorch_rejected = False
            with EmbeddingDB(str(emb_path)) as store:
                try:
                    store.ensure_model("naflexvit_so400m_patch16_siglip.v2_webli@1024", reset_on_mismatch=False)
                except ModelMismatchError:
                    pytorch_rejected = True
            check(pytorch_rejected, "EmbeddingDB refuses mixing PyTorch model_id into :native-w8a8 DB")

            # Refusal 3: FP32 daemon vs :native-w8a8 DB (and rebind with --force-update)
            if args.siglip_fp32_dir.is_dir():
                if srv_w8a8 is not None and srv_w8a8.poll() is None:
                    srv_w8a8.send_signal(signal.SIGTERM)
                    srv_w8a8.wait(timeout=10)
                    srv_w8a8 = None
                srv_fp32 = _start_daemon(args.binary, args.gemma_dir, args.siglip_fp32_dir, fp32_sock, args.isa)
                res_mismatch = runner.invoke(
                    dedupe_cli,
                    ["update-db", str(proj_dir), "--native-endpoint", fp32_ep, "-c", "cpu", "-b", "4", "-j", "2"],
                )
                check(
                    res_mismatch.exit_code != 0 and "native-fp32@1024" in res_mismatch.output,
                    "picurate dedupe update-db refuses :native-fp32 daemon against :native-w8a8 DB without --force-update",
                )

                fp32_q_rejected = False
                q_fp32 = QueryEncoders(expected_w8a8_id, native_endpoint=fp32_ep)
                try:
                    q_fp32.encode_image(str(ext_dir / "external_query.png"))
                except ModelMismatchError:
                    fp32_q_rejected = True
                finally:
                    q_fp32.close()
                check(fp32_q_rejected, "QueryEncoders refuses :native-fp32 daemon against :native-w8a8 DB")

                res_rebind = runner.invoke(
                    dedupe_cli,
                    [
                        "update-db",
                        str(proj_dir),
                        "--native-endpoint",
                        fp32_ep,
                        "--force-update",
                        "-c",
                        "cpu",
                        "-b",
                        "4",
                        "-j",
                        "2",
                    ],
                )
                with EmbeddingDB(str(emb_path)) as store:
                    rebound_id = store.model_id
                    rebound_len = len(store)
                check(
                    res_rebind.exit_code == 0
                    and rebound_id == "naflexvit_so400m_patch16_siglip.v2_webli:native-fp32@1024"
                    and rebound_len == 8,
                    f"--force-update cleanly rebound embeddings.sqlite to {rebound_id!r} ({rebound_len} rows)",
                )
                if res_rebind.exit_code != 0:
                    print(f"  rebind output:\n{res_rebind.output}", file=sys.stderr)
        finally:
            for proc in (srv_w8a8, srv_fp32):
                if proc is not None and proc.poll() is None:
                    proc.send_signal(signal.SIGTERM)
                    proc.wait(timeout=10)

    if failures:
        print(f"\nFAILED: {failures} check(s) failed", file=sys.stderr)
        return 1
    print("\nALL PHASE 4 PYTHON INTEGRATION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
