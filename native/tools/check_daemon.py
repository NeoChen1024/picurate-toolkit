#!/usr/bin/env python3
"""Verify Phase 3 production server daemon contracts for picurate-cpu.

Checks:
1. `normalize: false` + `encoding_format: "base64"` bitwise parity against CLI `encode`
   for SigLIP2 (text & image) and EmbeddingGemma 2 (text full/MRL & image), confirming
   Stage-1 immediate u8 downscale matches CLI preprocessing bit-for-bit.
2. `/v1/models` `precision` and `bound_database_model_id` fields alongside legacy
   `database_model_id`.
3. > 6 MiB image payload under the 256 MiB body limit and Prometheus `/metrics`
   accounting (`picurate_cpu_images_downscaled_total`, zero leaked bytes/permits).
4. Unix Domain Socket (`--unix-socket ... --port 0`) serving, `$NOTIFY_SOCKET`
   `READY=1` / `STOPPING=1`, `--max-image-pixels` (`HTTP 413`), `--max-samples-per-request`
   (`HTTP 400`), bounded queue `HTTP 429` + `Retry-After: 1`, `--request-timeout-ms`
   (`HTTP 504`), client disconnect cancellation (`status="cancelled"`), and clean
   `SIGTERM` drain + UDS file cleanup.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import http.client
import io
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from _common import make_audio, write_wav_f32
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
NATIVE_DIR = REPO_ROOT / "native"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, socket_path: str, timeout: float = 30.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self._socket_path = socket_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        self.sock = sock


def _request(
    endpoint: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout: float = 30.0,
) -> tuple[int, dict[str, str], bytes]:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"

    if endpoint.startswith("unix://"):
        conn: http.client.HTTPConnection = _UnixHTTPConnection(endpoint[len("unix://") :], timeout=timeout)
    else:
        host_port = endpoint.removeprefix("http://")
        host, _, port_str = host_port.partition(":")
        conn = http.client.HTTPConnection(host, int(port_str), timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, raw
    finally:
        conn.close()


def _request_json(
    endpoint: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout: float = 30.0,
) -> tuple[int, dict[str, str], Any]:
    status, headers, raw = _request(endpoint, method, path, payload, timeout=timeout)
    return status, headers, json.loads(raw.decode("utf-8"))


def _parse_prometheus(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) == 2:
            out[parts[0]] = float(parts[1])
    return out


def _make_test_image(width: int, height: int, fmt: str = "PNG", seed: int = 7) -> bytes:
    rng = np.random.default_rng(seed)
    ys = np.linspace(0, 255, height, dtype=np.float32)[:, None]
    xs = np.linspace(0, 255, width, dtype=np.float32)[None, :]
    r = np.clip(ys + rng.integers(-12, 13, size=(height, width)), 0, 255).astype(np.uint8)
    g = np.clip(xs + rng.integers(-12, 13, size=(height, width)), 0, 255).astype(np.uint8)
    b = np.clip(0.5 * (xs + ys) + rng.integers(-12, 13, size=(height, width)), 0, 255).astype(np.uint8)
    arr = np.stack([r, g, b], axis=-1)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format=fmt)
    return buf.getvalue()


def _data_url(raw: bytes, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def _decode_b64_embeddings(body: dict[str, Any], dim: int) -> np.ndarray:
    if "data" not in body:
        raise RuntimeError(f"unexpected response without 'data': {body}")
    rows = []
    for item in sorted(body["data"], key=lambda d: d["index"]):
        raw = base64.b64decode(item["embedding"])
        vec = np.frombuffer(raw, dtype="<f4").copy()
        assert vec.shape == (dim,), f"expected ({dim},), got {vec.shape}"
        rows.append(vec)
    return np.stack(rows, axis=0)


def _cli_encode(
    binary: Path,
    model_dir: Path,
    records: list[Any],
    tmp: Path,
    tag: str,
    *,
    isa: str,
    normalize: bool = False,
) -> np.ndarray:
    in_path = tmp / f"{tag}_in.json"
    out_path = tmp / f"{tag}_out.f32"
    in_path.write_text(json.dumps(records), encoding="utf-8")
    cmd = [
        str(binary),
        "encode",
        "--model-dir",
        str(model_dir),
        "--input-file",
        str(in_path),
        "--output",
        str(out_path),
        "--isa",
        isa,
        "--threads",
        "4",
    ]
    if normalize:
        cmd.append("--normalize")
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return np.fromfile(out_path, dtype="<f4")


def _wait_ready(proc: subprocess.Popen[str], endpoint: str, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate()
            raise RuntimeError(f"server exited early ({proc.returncode}):\nstdout={out}\nstderr={err}")
        try:
            st, _, _ = _request(endpoint, "GET", "/readyz", timeout=1.0)
            if st == 200:
                return
        except Exception:
            pass
        time.sleep(0.05)
    raise RuntimeError(f"server at {endpoint} did not become ready within {timeout}s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=NATIVE_DIR / "target" / "release" / "picurate-cpu")
    parser.add_argument("--gemma-dir", type=Path, default=NATIVE_DIR / "models" / "embeddinggemma2-int8")
    parser.add_argument("--siglip-dir", type=Path, default=NATIVE_DIR / "models" / "siglip2-int8")
    parser.add_argument("--isa", default="auto")
    args = parser.parse_args()

    failures = 0

    def check(cond: bool, msg: str) -> None:
        nonlocal failures
        status = "PASS" if cond else "FAIL"
        print(f"  [{status}] {msg}")
        if not cond:
            failures += 1

    if not args.binary.is_file():
        print(f"ERROR: missing binary {args.binary}", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="picurate-daemon-check-") as tmp_str:
        tmp = Path(tmp_str)
        img_land_bytes = _make_test_image(640, 420, "PNG", seed=11)
        img_port_bytes = _make_test_image(360, 580, "PNG", seed=22)
        img_land_path = tmp / "land.png"
        img_port_path = tmp / "port.png"
        img_land_path.write_bytes(img_land_bytes)
        img_port_path.write_bytes(img_port_bytes)
        chirp_wav_path = tmp / "chirp_2s.wav"
        write_wav_f32(chirp_wav_path, make_audio("chirp_2s"))
        chirp_wav_bytes = chirp_wav_path.read_bytes()
        short_wav_path = tmp / "short_0p5s.wav"
        write_wav_f32(short_wav_path, make_audio("chirp_2s")[:8000])
        short_wav_bytes = short_wav_path.read_bytes()

        # > 6.7 MiB raw uncompressed BMP (~9.0 MiB base64 JSON payload > legacy 2 MiB limit)
        large_bmp_bytes = _make_test_image(1600, 1400, "BMP", seed=33)
        assert len(large_bmp_bytes) > 6 * 1024 * 1024

        print("1. Testing TCP daemon: /v1/models, unnormalized parity, Stage-1 downscale, >6 MiB payload...")
        port = _free_port()
        tcp_ep = f"http://127.0.0.1:{port}"
        srv = subprocess.Popen(
            [
                str(args.binary),
                "serve",
                "--embeddinggemma-dir",
                str(args.gemma_dir),
                "--siglip2-dir",
                str(args.siglip_dir),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--threads",
                "4",
                "--worker-groups",
                "2",
                "--decode-threads",
                "2",
                "--isa",
                args.isa,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            _wait_ready(srv, tcp_ep)
            st, _, health = _request_json(tcp_ep, "GET", "/health")
            check(
                st == 200 and health.get("worker_groups") == 2 and health.get("decode_threads") == 2,
                f"/health reports worker_groups={health.get('worker_groups')}, decode_threads={health.get('decode_threads')}",
            )

            st, _, models_body = _request_json(tcp_ep, "GET", "/v1/models")
            by_id = {m["id"]: m for m in models_body["data"]}
            sig_m = by_id["siglip2-so400m-patch16-naflex"]
            gem_m = by_id["embeddinggemma-2"]
            sig_prec = sig_m.get("precision")
            gem_prec = gem_m.get("precision")
            check(
                st == 200
                and sig_m.get("database_model_id") == "naflexvit_so400m_patch16_siglip.v2_webli"
                and sig_m.get("bound_database_model_id") == f"naflexvit_so400m_patch16_siglip.v2_webli:native-{sig_prec}@1024"
                and gem_m.get("bound_database_model_id") == f"embeddinggemma-2:native-{gem_prec}"
                and gem_m.get("audio_supported") is True
                and sig_m.get("audio_supported") is False,
                f"/v1/models reports precision ({sig_prec}), bound_database_model_id, and audio_supported",
            )

            # 1a. SigLIP2 unnormalized text parity
            sig_texts = ["a sleepy orange cat", "a lighthouse in a storm"]
            cli_sig_txt = _cli_encode(args.binary, args.siglip_dir, sig_texts, tmp, "sig_txt", isa=args.isa).reshape(2, 1152)
            st, _, body = _request_json(
                tcp_ep,
                "POST",
                "/v1/embeddings",
                {
                    "model": "siglip2-so400m-patch16-naflex",
                    "input": sig_texts,
                    "normalize": False,
                    "encoding_format": "base64",
                },
            )
            srv_sig_txt = _decode_b64_embeddings(body, 1152)
            check(
                st == 200
                and srv_sig_txt.tobytes() == cli_sig_txt.tobytes()
                and abs(float(np.linalg.norm(srv_sig_txt[0])) - 1.0) > 0.5,
                f"SigLIP2 text normalize=False matches CLI bit-for-bit (norm={float(np.linalg.norm(srv_sig_txt[0])):.4f})",
            )

            # 1b. SigLIP2 unnormalized image parity (Stage-1 immediate u8 downscale vs CLI)
            cli_sig_img = _cli_encode(
                args.binary,
                args.siglip_dir,
                [{"images": [str(img_land_path), str(img_port_path)], "seq_len": 1024}],
                tmp,
                "sig_img",
                isa=args.isa,
            ).reshape(2, 1152)
            st, _, body = _request_json(
                tcp_ep,
                "POST",
                "/v1/embeddings",
                {
                    "model": "siglip2-so400m-patch16-naflex",
                    "input": [
                        [{"type": "image_url", "image_url": _data_url(img_land_bytes, "image/png")}],
                        [{"type": "image_url", "image_url": _data_url(img_port_bytes, "image/png")}],
                    ],
                    "normalize": False,
                    "encoding_format": "base64",
                },
            )
            srv_sig_img = _decode_b64_embeddings(body, 1152)
            check(
                st == 200 and srv_sig_img.tobytes() == cli_sig_img.tobytes(),
                f"SigLIP2 image Stage-1 downscale + normalize=False matches CLI bit-for-bit (norm={float(np.linalg.norm(srv_sig_img[0])):.4f})",
            )

            # 1c. EmbeddingGemma 2 unnormalized text + MRL dimensions=256 + image max_soft_tokens=70
            gem_texts = ["king", "queen"]
            cli_gem_txt = _cli_encode(args.binary, args.gemma_dir, gem_texts, tmp, "gem_txt", isa=args.isa).reshape(2, 768)
            st, _, body_256 = _request_json(
                tcp_ep,
                "POST",
                "/v1/embeddings",
                {
                    "model": "embeddinggemma-2",
                    "input": gem_texts,
                    "dimensions": 256,
                    "normalize": False,
                    "encoding_format": "base64",
                },
            )
            srv_gem_256 = _decode_b64_embeddings(body_256, 256)
            check(
                st == 200 and srv_gem_256.tobytes() == np.ascontiguousarray(cli_gem_txt[:, :256]).tobytes(),
                "EmbeddingGemma 2 MRL dimensions=256 normalize=False slices raw prefix bit-for-bit",
            )

            cli_gem_img = _cli_encode(
                args.binary,
                args.gemma_dir,
                [{"images": [str(img_land_path)], "max_soft_tokens": 70}],
                tmp,
                "gem_img",
                isa=args.isa,
            ).reshape(1, 768)
            st, _, body_gimg = _request_json(
                tcp_ep,
                "POST",
                "/v1/embeddings",
                {
                    "model": "embeddinggemma-2",
                    "input": [{"type": "image_url", "image_url": _data_url(img_land_bytes, "image/png")}],
                    "max_soft_tokens": 70,
                    "normalize": False,
                    "encoding_format": "base64",
                },
            )
            srv_gem_img = _decode_b64_embeddings(body_gimg, 768)
            check(
                st == 200 and srv_gem_img.tobytes() == cli_gem_img.tobytes(),
                "EmbeddingGemma 2 image Stage-1 downscale + normalize=False matches CLI bit-for-bit",
            )

            # 1c-audio. EmbeddingGemma 2 audio Stage-1 decode + Log-Mel + normalize=False vs CLI
            cli_gem_aud = _cli_encode(
                args.binary,
                args.gemma_dir,
                [{"audios": [str(chirp_wav_path)]}],
                tmp,
                "gem_aud",
                isa=args.isa,
            ).reshape(1, 768)
            st, _, body_gaud = _request_json(
                tcp_ep,
                "POST",
                "/v1/embeddings",
                {
                    "model": "embeddinggemma-2",
                    "input": [
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": base64.b64encode(chirp_wav_bytes).decode("ascii"),
                                "format": "wav",
                            },
                        }
                    ],
                    "normalize": False,
                    "encoding_format": "base64",
                },
            )
            srv_gem_aud = _decode_b64_embeddings(body_gaud, 768)
            check(
                st == 200 and srv_gem_aud.tobytes() == cli_gem_aud.tobytes(),
                "EmbeddingGemma 2 audio Stage-1 Log-Mel + normalize=False matches CLI bit-for-bit",
            )

            # 1d. > 6.7 MiB BMP (~9 MiB JSON body) under 256 MiB body limit
            st, _, body_big = _request_json(
                tcp_ep,
                "POST",
                "/v1/embeddings",
                {
                    "model": "siglip2-so400m-patch16-naflex",
                    "input": [{"type": "image_url", "image_url": _data_url(large_bmp_bytes, "image/bmp")}],
                    "normalize": False,
                    "encoding_format": "base64",
                },
            )
            big_vec = _decode_b64_embeddings(body_big, 1152)
            st_m, _, raw_metrics = _request(tcp_ep, "GET", "/metrics")
            prom = _parse_prometheus(raw_metrics.decode("utf-8"))
            check(
                st == 200
                and st_m == 200
                and bool(np.all(np.isfinite(big_vec)))
                and prom.get("picurate_cpu_images_downscaled_total", 0) == 4.0
                and prom.get("picurate_cpu_audios_preprocessed_total", 0) == 1.0
                and prom.get("picurate_cpu_decode_buffer_bytes", -1) == 0.0
                and prom.get("picurate_cpu_queued_bytes", -1) == 0.0
                and prom.get("picurate_cpu_ingress_bytes", -1) == 0.0,
                f">6.7 MiB BMP succeeded; /metrics downscaled_total=4, audios_preprocessed_total=1, decode/queued/ingress_bytes=0",
            )

            # 1e. Multi-sub-batch split & concurrent interleave bitwise parity (`SS-07`)
            # - 13 EmbeddingGemma 2 texts (> max_batch_size=8 -> 2 sub-batches)
            # - 5 SigLIP2 images (> heavy_media_chunk_cap=2 -> 3 sub-batches)
            # - 1 EmbeddingGemma 2 multimodal sample with 4 images (> chunk_cap=2 -> LargeGemmaSampleState stepper)
            split_texts = [f"document passage number {i} about image curation and deduplication" for i in range(13)]
            solo_text_rows = []
            for t_item in split_texts:
                st_s, hdr_s, body_s = _request_json(
                    tcp_ep,
                    "POST",
                    "/v1/embeddings",
                    {
                        "model": "embeddinggemma-2",
                        "input": [t_item],
                        "normalize": False,
                        "encoding_format": "base64",
                    },
                )
                assert st_s == 200
                solo_text_rows.append(_decode_b64_embeddings(body_s, 768)[0])
            solo_texts_mat = np.stack(solo_text_rows, axis=0)

            five_imgs = [_make_test_image(240 + i * 16, 200 + i * 12, "PNG", seed=100 + i) for i in range(5)]
            solo_img_rows = []
            for raw_im in five_imgs:
                st_s, _, body_s = _request_json(
                    tcp_ep,
                    "POST",
                    "/v1/embeddings",
                    {
                        "model": "siglip2-so400m-patch16-naflex",
                        "input": [[{"type": "image_url", "image_url": _data_url(raw_im, "image/png")}]],
                        "normalize": False,
                        "encoding_format": "base64",
                    },
                )
                assert st_s == 200
                solo_img_rows.append(_decode_b64_embeddings(body_s, 1152)[0])
            solo_imgs_mat = np.stack(solo_img_rows, axis=0)

            stepper_parts = [{"type": "text", "text": "compare four frames:"}] + [
                {"type": "image_url", "image_url": _data_url(raw_im, "image/png")} for raw_im in five_imgs[:4]
            ]
            # CLI reference for 4-image multimodal sample (runs unsplit in CLI vs stepper on server)
            stepper_img_paths = []
            for idx_im, raw_im in enumerate(five_imgs[:4]):
                p = tmp / f"step_{idx_im}.png"
                p.write_bytes(raw_im)
                stepper_img_paths.append(str(p))
            cli_stepper = _cli_encode(
                args.binary,
                args.gemma_dir,
                [
                    {
                        "text": "compare four frames:<|image|><|image|><|image|><|image|>",
                        "images": stepper_img_paths,
                        "max_soft_tokens": 70,
                    }
                ],
                tmp,
                "gem_stepper",
                isa=args.isa,
            ).reshape(1, 768)

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                f_txt = pool.submit(
                    _request_json,
                    tcp_ep,
                    "POST",
                    "/v1/embeddings",
                    {
                        "model": "embeddinggemma-2",
                        "input": split_texts,
                        "normalize": False,
                        "encoding_format": "base64",
                    },
                )
                f_img = pool.submit(
                    _request_json,
                    tcp_ep,
                    "POST",
                    "/v1/embeddings",
                    {
                        "model": "siglip2-so400m-patch16-naflex",
                        "input": [[{"type": "image_url", "image_url": _data_url(im, "image/png")}] for im in five_imgs],
                        "normalize": False,
                        "encoding_format": "base64",
                    },
                )
                f_step = pool.submit(
                    _request_json,
                    tcp_ep,
                    "POST",
                    "/v1/embeddings",
                    {
                        "model": "embeddinggemma-2",
                        "input": [stepper_parts],
                        "max_soft_tokens": 70,
                        "normalize": False,
                        "encoding_format": "base64",
                    },
                )
                st_t, hdr_t, body_t = f_txt.result()
                st_i, _, body_i = f_img.result()
                st_st, _, body_st = f_step.result()

            split_txt_mat = _decode_b64_embeddings(body_t, 768)
            split_img_mat = _decode_b64_embeddings(body_i, 1152)
            stepper_mat = _decode_b64_embeddings(body_st, 768)
            check(
                st_t == 200
                and st_i == 200
                and st_st == 200
                and split_txt_mat.tobytes() == solo_texts_mat.tobytes()
                and split_img_mat.tobytes() == solo_imgs_mat.tobytes()
                and np.allclose(stepper_mat, cli_stepper, atol=1e-5)
                and "decode;dur=" in hdr_t.get("server-timing", ""),
                "Multi-sub-batch text (13), image (5), and 4-image stepper outputs match solo/CLI under concurrency",
            )

            # 1f. Stage-0 per-frame ingress accounting (`SH-01`) & mid-upload disconnect (`SH-07`)
            st_m0, _, raw_m0 = _request(tcp_ep, "GET", "/metrics")
            prom0 = _parse_prometheus(raw_m0.decode("utf-8"))
            bad_before = prom0.get('picurate_cpu_requests_total{status="bad_request"}', 0.0)
            canc_before = prom0.get('picurate_cpu_requests_total{status="cancelled"}', 0.0)

            stallers = []
            try:
                for _ in range(6):
                    s = socket.create_connection(("127.0.0.1", port), timeout=5.0)
                    s.sendall(
                        b"POST /v1/embeddings HTTP/1.1\r\n"
                        b"Host: localhost\r\n"
                        b"Content-Type: application/json\r\n"
                        b"Content-Length: 209715200\r\n\r\n{"
                    )
                    stallers.append(s)
                t0 = time.monotonic()
                st_fast, _, _ = _request_json(
                    tcp_ep,
                    "POST",
                    "/v1/embeddings",
                    {"model": "embeddinggemma-2", "input": ["hello while 6 stallers hold headers"]},
                    timeout=5.0,
                )
                fast_dt = time.monotonic() - t0
            finally:
                for s in stallers:
                    s.close()
            time.sleep(0.1)
            _, _, raw_m1 = _request(tcp_ep, "GET", "/metrics")
            prom1 = _parse_prometheus(raw_m1.decode("utf-8"))
            bad_after = prom1.get('picurate_cpu_requests_total{status="bad_request"}', 0.0)
            canc_after = prom1.get('picurate_cpu_requests_total{status="cancelled"}', 0.0)
            check(
                st_fast == 200 and fast_dt < 3.0 and bad_after == bad_before and (canc_after - canc_before) == 6.0,
                f"6 stalled 200 MiB header uploads did not block fast query ({fast_dt:.2f}s) and closed as 499 cancelled (+{canc_after - canc_before:.0f}, bad_request +0)",
            )
        finally:
            srv.send_signal(signal.SIGTERM)
            srv.wait(timeout=10)

        print("2. Testing UDS-only daemon, SD_NOTIFY, 413/400/429/504, disconnect cancel, and SIGTERM drain...")
        uds_path = tmp / "picurate.sock"
        notify_path = tmp / "sd_notify.sock"
        notify_sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        notify_sock.bind(str(notify_path))
        notify_sock.settimeout(30.0)

        env = os.environ.copy()
        env["NOTIFY_SOCKET"] = str(notify_path)

        uds_ep = f"unix://{uds_path}"
        srv_uds = subprocess.Popen(
            [
                str(args.binary),
                "serve",
                "--embeddinggemma-dir",
                str(args.gemma_dir),
                "--siglip2-dir",
                str(args.siglip_dir),
                "--port",
                "0",
                "--unix-socket",
                str(uds_path),
                "--threads",
                "4",
                "--worker-groups",
                "1",
                "--decode-threads",
                "2",
                "--max-image-pixels",
                "500000",
                "--max-audio-seconds",
                "1.0",
                "--max-samples-per-request",
                "4",
                "--max-queue-depth",
                "1",
                "--queue-wait-ms",
                "0",
                "--request-timeout-ms",
                "30000",
                "--drain-timeout-ms",
                "5000",
                "--isa",
                args.isa,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        try:
            ready_datagram = notify_sock.recv(256).decode("utf-8", errors="replace")
            check("READY=1" in ready_datagram, f"SD_NOTIFY delivered {ready_datagram.strip()!r} on startup")
            _wait_ready(srv_uds, uds_ep)

            # 2a. --max-image-pixels -> 413
            oversize_png = _make_test_image(1000, 800, "PNG", seed=44)  # 800,000 > 500,000
            st, _, err_body = _request_json(
                uds_ep,
                "POST",
                "/v1/embeddings",
                {
                    "model": "siglip2-so400m-patch16-naflex",
                    "input": [{"type": "image_url", "image_url": _data_url(oversize_png, "image/png")}],
                },
            )
            check(
                st == 413 and err_body.get("error", {}).get("code") == "payload_too_large",
                f"--max-image-pixels enforced over UDS with HTTP {st} (code={err_body.get('error', {}).get('code')})",
            )

            # 2a-audio. --max-audio-seconds 1.0 -> 2.0s audio rejected with 413, 0.5s audio accepted with 200
            st_a413, _, err_a413 = _request_json(
                uds_ep,
                "POST",
                "/v1/embeddings",
                {
                    "model": "embeddinggemma-2",
                    "input": [{"type": "audio_url", "audio_url": _data_url(chirp_wav_bytes, "audio/wav")}],
                },
            )
            st_a200, _, _ = _request_json(
                uds_ep,
                "POST",
                "/v1/embeddings",
                {
                    "model": "embeddinggemma-2",
                    "input": [{"type": "audio_url", "audio_url": _data_url(short_wav_bytes, "audio/wav")}],
                    "normalize": False,
                },
            )
            check(
                st_a413 == 413 and err_a413.get("error", {}).get("code") == "payload_too_large" and st_a200 == 200,
                f"--max-audio-seconds=1.0 enforced over UDS (2.0s -> HTTP {st_a413}, 0.5s -> HTTP {st_a200})",
            )

            # 2b. --max-samples-per-request -> 400
            st, _, _ = _request_json(
                uds_ep,
                "POST",
                "/v1/embeddings",
                {"model": "siglip2-so400m-patch16-naflex", "input": ["a", "b", "c", "d", "e"]},
            )
            check(st == 400, f"--max-samples-per-request=4 rejected 5-sample batch with HTTP {st}")

            # 2c. --max-queue-depth 1 --queue-wait-ms 0 -> HTTP 429 + Retry-After: 1
            small_png = _make_test_image(512, 512, "PNG", seed=55)  # 262,144 <= 500,000
            heavy_payload = {
                "model": "siglip2-so400m-patch16-naflex",
                "input": [[{"type": "image_url", "image_url": _data_url(small_png, "image/png")}]],
                "normalize": False,
                "encoding_format": "base64",
            }
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futs = [pool.submit(_request_json, uds_ep, "POST", "/v1/embeddings", heavy_payload) for _ in range(4)]
                results = [f.result() for f in futs]
            statuses = [r[0] for r in results]
            overloaded_resps = [r for r in results if r[0] == 429]
            check(
                200 in statuses
                and len(overloaded_resps) >= 1
                and overloaded_resps[0][1].get("retry-after") == "1"
                and overloaded_resps[0][2].get("error", {}).get("code") == "queue_full",
                f"Bounded queue returned 429 + Retry-After: 1 under burst (statuses={statuses})",
            )

            # Recovery check after burst
            st_r, _, _ = _request(uds_ep, "GET", "/readyz")
            st_ok, _, _ = _request_json(
                uds_ep,
                "POST",
                "/v1/embeddings",
                {"model": "siglip2-so400m-patch16-naflex", "input": ["recovered"], "normalize": False},
            )
            check(st_r == 200 and st_ok == 200, "Queue permits recovered cleanly after 429 burst (/readyz=200)")

            # 2d. Clean SIGTERM shutdown + SD_NOTIFY STOPPING=1 + UDS socket unlink
            srv_uds.send_signal(signal.SIGTERM)
            stopping_datagram = notify_sock.recv(256).decode("utf-8", errors="replace")
            rc = srv_uds.wait(timeout=10)
            check(
                "STOPPING=1" in stopping_datagram and rc == 0 and not uds_path.exists(),
                f"SIGTERM sent STOPPING=1, exited cleanly (rc={rc}), and removed UDS file",
            )
        finally:
            notify_sock.close()
            if srv_uds.poll() is None:
                srv_uds.kill()
                srv_uds.wait()

        print("3. Testing --request-timeout-ms (HTTP 504) and client disconnect cancellation...")
        timeout_uds = tmp / "timeout.sock"
        timeout_ep = f"unix://{timeout_uds}"
        srv_to = subprocess.Popen(
            [
                str(args.binary),
                "serve",
                "--embeddinggemma-dir",
                str(args.gemma_dir),
                "--siglip2-dir",
                str(args.siglip_dir),
                "--port",
                "0",
                "--unix-socket",
                str(timeout_uds),
                "--threads",
                "1",
                "--worker-groups",
                "1",
                "--decode-threads",
                "1",
                "--max-queue-depth",
                "8",
                "--request-timeout-ms",
                "15",
                "--isa",
                args.isa,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            _wait_ready(srv_to, timeout_ep)
            four_imgs = {
                "model": "siglip2-so400m-patch16-naflex",
                "input": [[{"type": "image_url", "image_url": _data_url(img_land_bytes, "image/png")}] for _ in range(4)],
                "normalize": False,
                "encoding_format": "base64",
            }
            st_504, _, err_504 = _request_json(timeout_ep, "POST", "/v1/embeddings", four_imgs)
            check(
                st_504 == 504 and err_504.get("error", {}).get("code") == "request_timeout",
                f"--request-timeout-ms=15 returned HTTP {st_504} (code={err_504.get('error', {}).get('code')})",
            )
        finally:
            srv_to.send_signal(signal.SIGTERM)
            srv_to.wait(timeout=10)

        # Client disconnect cancellation test
        cancel_uds = tmp / "cancel.sock"
        cancel_ep = f"unix://{cancel_uds}"
        srv_cancel = subprocess.Popen(
            [
                str(args.binary),
                "serve",
                "--embeddinggemma-dir",
                str(args.gemma_dir),
                "--siglip2-dir",
                str(args.siglip_dir),
                "--port",
                "0",
                "--unix-socket",
                str(cancel_uds),
                "--threads",
                "1",
                "--worker-groups",
                "1",
                "--decode-threads",
                "2",
                "--max-queue-depth",
                "8",
                "--request-timeout-ms",
                "30000",
                "--isa",
                args.isa,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            _wait_ready(srv_cancel, cancel_ep)
            blocker_payload = {
                "model": "siglip2-so400m-patch16-naflex",
                "input": [[{"type": "image_url", "image_url": _data_url(img_land_bytes, "image/png")}]],
                "normalize": False,
                "encoding_format": "base64",
            }
            raw_cancel_body = json.dumps(
                {
                    "model": "siglip2-so400m-patch16-naflex",
                    "input": [[{"type": "image_url", "image_url": _data_url(img_port_bytes, "image/png")}]],
                    "normalize": False,
                    "encoding_format": "base64",
                }
            ).encode("utf-8")

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                blocker_fut = pool.submit(_request_json, cancel_ep, "POST", "/v1/embeddings", blocker_payload)
                time.sleep(0.15)  # let blocker occupy the single worker group
                raw_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                raw_sock.connect(str(cancel_uds))
                req_head = (
                    f"POST /v1/embeddings HTTP/1.1\r\n"
                    f"Host: localhost\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(raw_cancel_body)}\r\n\r\n"
                ).encode("ascii")
                raw_sock.sendall(req_head + raw_cancel_body)
                time.sleep(0.08)  # allow decode+enqueue while blocker is still running
                raw_sock.close()  # disconnect client before worker dequeues it
                st_blk, _, _ = blocker_fut.result()

            time.sleep(0.1)
            _, _, raw_m = _request(cancel_ep, "GET", "/metrics")
            prom_c = _parse_prometheus(raw_m.decode("utf-8"))
            cancelled = prom_c.get('picurate_cpu_requests_total{status="cancelled"}', 0.0)
            q_depth = prom_c.get("picurate_cpu_queue_depth", -1.0)
            check(
                st_blk == 200 and cancelled >= 1.0 and q_depth == 0.0,
                f"Disconnected queued client skipped before compute (cancelled={cancelled:.0f}, queue_depth={q_depth:.0f})",
            )
        finally:
            srv_cancel.send_signal(signal.SIGTERM)
            srv_cancel.wait(timeout=10)

    if failures:
        print(f"\nFAILED: {failures} check(s) failed", file=sys.stderr)
        return 1
    print("\nALL PHASE 3 DAEMON CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
