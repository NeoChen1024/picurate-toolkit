"""HTTP and Unix-domain-socket client for the ``picurate-cpu serve`` daemon.

Talks to ``/v1/models`` and ``/v1/embeddings`` over stdlib ``http.client`` (keeping one persistent HTTP/1.1 connection
per thread), sends binary embeddings in ``encoding_format="base64"`` (little-endian float32) with ``normalize=False`` by
default so stored vectors match the unnormalized Euclidean geometry ``picurate-dedupe`` and ``picurate-curate`` expect,
and backs off on ``HTTP 429`` when the daemon's bounded queue is full. Nothing here imports Qt or PyTorch.
"""

from __future__ import annotations

import base64
import http.client
import json
import logging
import os
import socket
import threading
import time
import urllib.parse
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np

logger = logging.getLogger(__name__)
_T = TypeVar("_T")

SIGLIP_API_MODEL = "siglip2-so400m-patch16-naflex"
GEMMA_API_MODEL = "embeddinggemma-2"
TAGGER_API_MODEL = "pixai-tagger-v1.0"
SIGLIP_IMAGE_TOWER = "naflexvit_so400m_patch16_siglip.v2_webli"
DEFAULT_SIGLIP_SEQ_LEN = 1024
NATIVE_TAG = ":native-"
ENV_NATIVE_ENDPOINT = "PICURATE_NATIVE_ENDPOINT"
ENV_NATIVE_MODEL_DIR = "PICURATE_NATIVE_MODEL_DIR"
ENV_NATIVE_ISA = "PICURATE_NATIVE_ISA"
NATIVE_ISA_CHOICES = ("auto", "avx2", "avx-vnni", "avx512")


def base_tower_name(model_id: str) -> str:
    """Strip ``@<seq_len>`` and any ``:native-<precision>`` tag from a database ``model_id``."""
    head = model_id.partition("@")[0]
    return head.partition(NATIVE_TAG)[0]


def is_native_model_id(model_id: str) -> bool:
    """Whether ``model_id`` names a database bound to the native ``picurate-cpu`` backend."""
    return NATIVE_TAG in model_id.partition("@")[0]


class NativeDaemonError(RuntimeError):
    """An HTTP, transport or protocol error returned by ``picurate-cpu serve``."""

    def __init__(self, message: str, *, status: int | None = None, code: str | None = None):
        super().__init__(message)
        self.status = status
        self.code = code


@dataclass(frozen=True, slots=True)
class ParsedEndpoint:
    kind: str  # "unix", "http", "https"
    host: str
    port: int
    base_path: str
    socket_path: str | None
    display: str


def parse_endpoint(raw: str) -> ParsedEndpoint:
    """Accept ``http://host:port[/prefix]``, ``unix:///path/to.sock``, or a bare socket path ``/path/to.sock``."""
    text = raw.strip()
    if not text:
        raise ValueError("Empty native daemon endpoint")
    if text.startswith("unix:"):
        parsed = urllib.parse.urlparse(text)
        sock_path = parsed.path or text[len("unix:") :]
        if not sock_path:
            raise ValueError(f"Unix socket endpoint {raw!r} has no path")
        norm = os.path.abspath(sock_path)
        return ParsedEndpoint("unix", "localhost", 0, "", norm, f"unix://{norm}")
    if text.startswith(("/", "./", "../")):
        norm = os.path.abspath(text)
        return ParsedEndpoint("unix", "localhost", 0, "", norm, f"unix://{norm}")
    if "://" not in text:
        text = f"http://{text}"
    parsed = urllib.parse.urlparse(text)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Unsupported native daemon endpoint {raw!r}; expected http://host:port or unix:///path/to.sock")
    default_port = 443 if parsed.scheme == "https" else 80
    port = parsed.port or default_port
    base_path = parsed.path.rstrip("/")
    return ParsedEndpoint(
        parsed.scheme, parsed.hostname, port, base_path, None, f"{parsed.scheme}://{parsed.hostname}:{port}{base_path}"
    )


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, socket_path: str, timeout: float) -> None:
        super().__init__("localhost", timeout=timeout)
        self._socket_path = socket_path

    def connect(self) -> None:
        if not hasattr(socket, "AF_UNIX"):
            raise NativeDaemonError("Unix domain sockets are not available on this platform")
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        self.sock = sock


@dataclass(frozen=True, slots=True)
class SiglipDaemonInfo:
    endpoint: str
    precision: str
    patch_budget: int
    dimensions: int
    database_model_id: str
    bound_database_model_id: str
    image_supported: bool


@dataclass(frozen=True, slots=True)
class TaggerDaemonInfo:
    endpoint: str
    model_id: str
    precision: str
    dtype_name: str
    image_size: int
    num_classes: int


@dataclass(frozen=True, slots=True)
class DaemonLimits:
    max_body_bytes: int = 256 * 1024 * 1024
    max_samples_per_request: int = 64
    max_queued_bytes: int = 256 * 1024 * 1024
    max_image_pixels: int = 64_000_000
    max_queue_depth: int = 256


def _iter_bounded_slices(
    items: Sequence[_T],
    raw_bytes_fn: Callable[[_T], int],
    *,
    max_samples: int,
    max_raw_bytes: int,
) -> Iterator[Sequence[_T]]:
    """Split ``items`` into non-empty slices bounded by both sample count and estimated raw payload bytes."""
    n = len(items)
    idx = 0
    sample_cap = max(1, max_samples)
    byte_cap = max(1, max_raw_bytes)
    while idx < n:
        end = idx + 1
        acc_bytes = raw_bytes_fn(items[idx])
        while end < n and (end - idx) < sample_cap:
            next_bytes = raw_bytes_fn(items[end])
            if acc_bytes + next_bytes > byte_cap:
                break
            acc_bytes += next_bytes
            end += 1
        yield items[idx:end]
        idx = end


def _is_timeout_error(exc: NativeDaemonError) -> bool:
    return exc.status == 504 or exc.code in ("request_timeout", "client_timeout")


class NativeDaemonClient:
    """Thread-safe HTTP/UDS client for ``picurate-cpu serve``."""

    def __init__(
        self,
        endpoint: str,
        *,
        timeout: float = 120.0,
        max_retries: int = 200,
        max_retry_duration: float = 300.0,
        max_request_samples: int = 32,
    ):
        self.parsed = parse_endpoint(endpoint)
        self.endpoint = self.parsed.display
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self.max_retry_duration = max(0.0, float(max_retry_duration))
        self.max_request_samples = max(1, max_request_samples)
        self.limits = DaemonLimits()
        self._limits_known = False
        self._tagger_sample_bytes = 1008 * 1008 * 3
        self._local = threading.local()

    def _new_connection(self) -> http.client.HTTPConnection:
        if self.parsed.kind == "unix":
            assert self.parsed.socket_path is not None
            return _UnixHTTPConnection(self.parsed.socket_path, timeout=self.timeout)
        if self.parsed.kind == "https":
            return http.client.HTTPSConnection(self.parsed.host, self.parsed.port, timeout=self.timeout)
        return http.client.HTTPConnection(self.parsed.host, self.parsed.port, timeout=self.timeout)

    def _get_connection(self) -> http.client.HTTPConnection:
        conn: http.client.HTTPConnection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._new_connection()
            self._local.conn = conn
        return conn

    def _drop_connection(self) -> None:
        conn: http.client.HTTPConnection | None = getattr(self._local, "conn", None)
        self._local.conn = None
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass

    def close(self) -> None:
        self._drop_connection()

    def _request_json(self, method: str, route: str, payload: dict[str, Any] | None = None) -> Any:
        path = f"{self.parsed.base_path}{route}"
        body = None if payload is None else json.dumps(payload, separators=(",", ":")).encode("utf-8")
        if body is not None and self._limits_known and len(body) > self.limits.max_body_bytes:
            raise NativeDaemonError(
                f"picurate-cpu daemon ({self.endpoint}) error (HTTP 413): request body ({len(body)} bytes) "
                f"exceeds server max_body_bytes ({self.limits.max_body_bytes})",
                status=413,
                code="payload_too_large",
            )
        headers = {"Accept": "application/json", "Connection": "keep-alive"}
        if body is not None:
            headers["Content-Type"] = "application/json"

        attempt = 0
        reconnected = False
        retry_deadline = time.monotonic() + self.max_retry_duration
        last_warn_at = 0.0
        while True:
            was_reused = getattr(self._local, "conn", None) is not None
            conn = self._get_connection()
            try:
                try:
                    conn.request(method, path, body=body, headers=headers)
                except (BrokenPipeError, ConnectionResetError) as exc:
                    # If the daemon rejected an oversized request early (HTTP 413/429/503) while we were still
                    # writing the request body, drain its buffered HTTP response before closing the socket.
                    early_resp = None
                    early_raw = b""
                    try:
                        early_resp = conn.getresponse()
                        early_raw = early_resp.read()
                    except Exception:  # noqa: BLE001
                        early_resp = None
                    self._drop_connection()
                    if early_resp is not None:
                        status = early_resp.status
                        retry_after = early_resp.getheader("Retry-After")
                        raw = early_raw
                    elif was_reused and not reconnected:
                        reconnected = True
                        continue
                    else:
                        raise NativeDaemonError(f"Cannot reach picurate-cpu daemon at {self.endpoint}: {exc}") from exc
                else:
                    resp = conn.getresponse()
                    raw = resp.read()
                    status = resp.status
                    retry_after = resp.getheader("Retry-After")
            except NativeDaemonError:
                raise
            except (TimeoutError, socket.timeout) as exc:
                self._drop_connection()
                raise NativeDaemonError(
                    f"Timed out waiting for picurate-cpu daemon at {self.endpoint}: {exc}",
                    status=None,
                    code="client_timeout",
                ) from exc
            except (
                OSError,
                http.client.RemoteDisconnected,
                http.client.CannotSendRequest,
                http.client.ResponseNotReady,
                http.client.BadStatusLine,
            ) as exc:
                self._drop_connection()
                if was_reused and not reconnected:
                    reconnected = True
                    continue
                raise NativeDaemonError(f"Cannot reach picurate-cpu daemon at {self.endpoint}: {exc}") from exc

            reconnected = False
            try:
                parsed = json.loads(raw.decode("utf-8")) if raw else {}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                preview = raw[:200].decode("utf-8", errors="replace").strip()
                detail = f": {preview}" if preview else ""
                raise NativeDaemonError(
                    f"Invalid JSON from picurate-cpu daemon at {self.endpoint} (HTTP {status}){detail}",
                    status=status,
                ) from exc

            if 200 <= status < 300:
                return parsed

            err = parsed.get("error") if isinstance(parsed, dict) else None
            msg = err.get("message") if isinstance(err, dict) else f"HTTP {status}"
            code = err.get("code") if isinstance(err, dict) else None

            if status in (429, 503) and attempt < self.max_retries:
                now = time.monotonic()
                remaining = retry_deadline - now
                if attempt == 0 or remaining > 0:
                    attempt += 1
                    default_wait = 0.1 if status == 429 else 1.0
                    try:
                        base_wait = float(retry_after) if retry_after is not None else default_wait
                    except ValueError:
                        base_wait = default_wait
                    if status == 429:
                        # Short sub-second backoff first so tight local pipelines refill smoothly without 1s stalls.
                        wait_s = min(max(0.05 * (1.5 ** min(attempt - 1, 10)), 0.02), max(base_wait, 2.0))
                    else:
                        wait_s = min(max(base_wait, 0.5 * (1.5 ** min(attempt - 1, 8))), 5.0)
                    if remaining > 0:
                        wait_s = min(wait_s, remaining)
                    else:
                        wait_s = min(wait_s, 0.25)
                    if attempt == 1 or (now - last_warn_at) >= 10.0:
                        last_warn_at = now
                        logger.info(
                            "picurate-cpu daemon at %s returned HTTP %d (%s); backing off %.2fs (attempt %d)",
                            self.endpoint,
                            status,
                            code or msg,
                            wait_s,
                            attempt,
                        )
                    time.sleep(wait_s)
                    continue

            raise NativeDaemonError(
                f"picurate-cpu daemon ({self.endpoint}) error (HTTP {status}): {msg}",
                status=status,
                code=code,
            )

    def _update_limits(self, raw_limits: Any) -> None:
        if not isinstance(raw_limits, dict):
            return
        cur = self.limits

        def _pos_int(key: str, fallback: int) -> int:
            val = raw_limits.get(key)
            if isinstance(val, int) and val > 0:
                return val
            return fallback

        self.limits = DaemonLimits(
            max_body_bytes=_pos_int("max_body_bytes", cur.max_body_bytes),
            max_samples_per_request=_pos_int("max_samples_per_request", cur.max_samples_per_request),
            max_queued_bytes=_pos_int("max_queued_bytes", cur.max_queued_bytes),
            max_image_pixels=_pos_int("max_image_pixels", cur.max_image_pixels),
            max_queue_depth=_pos_int("max_queue_depth", cur.max_queue_depth),
        )
        self._limits_known = True

    def list_models(self) -> dict[str, dict[str, Any]]:
        body = self._request_json("GET", "/v1/models")
        if isinstance(body, dict):
            self._update_limits(body.get("limits"))
        items = body.get("data") if isinstance(body, dict) else None
        if not isinstance(items, list):
            raise NativeDaemonError(f"Unexpected /v1/models response from {self.endpoint}")
        return {item["id"]: item for item in items if isinstance(item, dict) and isinstance(item.get("id"), str)}

    def siglip_info(self, *, expected_seq_len: int | None = None, require_image: bool = True) -> SiglipDaemonInfo:
        models = self.list_models()
        info = models.get(SIGLIP_API_MODEL)
        if info is None:
            raise NativeDaemonError(f"Daemon at {self.endpoint} does not serve {SIGLIP_API_MODEL!r}")
        image_supported = bool(info.get("image_supported"))
        if require_image and not image_supported:
            raise NativeDaemonError(
                f"Daemon at {self.endpoint} was loaded with a text-only SigLIP2 directory; image encoding needs full weights"
            )
        patch_budget = int(info.get("patch_budget") or 0)
        if expected_seq_len is not None and patch_budget != expected_seq_len:
            raise ValueError(
                f"Daemon at {self.endpoint} serves SigLIP2 with patch_budget={patch_budget} (--siglip-seq-len), "
                f"but --seq-len {expected_seq_len} was requested"
            )
        precision = str(info.get("precision") or "unknown")
        db_base = str(info.get("database_model_id") or "naflexvit_so400m_patch16_siglip.v2_webli")
        bound = str(info.get("bound_database_model_id") or f"{db_base}{NATIVE_TAG}{precision}@{patch_budget}")
        dims_raw = info.get("default_dimensions") or 1152
        return SiglipDaemonInfo(
            endpoint=self.endpoint,
            precision=precision,
            patch_budget=patch_budget,
            dimensions=int(dims_raw),
            database_model_id=db_base,
            bound_database_model_id=bound,
            image_supported=image_supported,
        )

    def tagger_info(self) -> TaggerDaemonInfo:
        models = self.list_models()
        info = models.get(TAGGER_API_MODEL)
        if info is None:
            raise NativeDaemonError(f"Daemon at {self.endpoint} does not serve {TAGGER_API_MODEL!r}")
        precision = str(info.get("precision") or "unknown")
        dtype_name = str(info.get("dtype_name") or f"native-{precision}")
        model_id = str(info.get("bound_database_model_id") or info.get("database_model_id") or TAGGER_API_MODEL)
        image_size = int(info.get("image_size") or 1008)
        num_classes = int(info.get("num_classes") or 0)
        if num_classes <= 0:
            raise NativeDaemonError(f"Daemon at {self.endpoint} returned invalid num_classes for {TAGGER_API_MODEL!r}")
        self._tagger_sample_bytes = max(1, image_size * image_size * 3)
        return TaggerDaemonInfo(
            endpoint=self.endpoint,
            model_id=model_id,
            precision=precision,
            dtype_name=dtype_name,
            image_size=image_size,
            num_classes=num_classes,
        )

    def tagger_vocabulary(self) -> dict[str, Any]:
        body = self._request_json("GET", "/v1/tagger/vocabulary")
        if not isinstance(body, dict) or not isinstance(body.get("tags"), list) or not isinstance(body.get("tags_split"), list):
            raise NativeDaemonError(f"Unexpected /v1/tagger/vocabulary response from {self.endpoint}")
        return body

    def _decode_tag_probs(self, body: Any, expected_count: int) -> tuple[np.ndarray, list[tuple[int, int, str]]]:
        items = body.get("data") if isinstance(body, dict) else None
        if not isinstance(items, list) or len(items) != expected_count:
            raise NativeDaemonError(f"Expected {expected_count} tag results from {self.endpoint}, got {body!r}")
        ordered = sorted(items, key=lambda d: int(d["index"]))
        rows = [np.frombuffer(base64.b64decode(item["probs_base64"]), dtype="<f4") for item in ordered]
        out = np.empty((expected_count, rows[0].shape[0]), dtype=np.float32)
        metas: list[tuple[int, int, str]] = []
        for idx, (item, vec) in enumerate(zip(ordered, rows)):
            out[idx] = vec
            metas.append((int(item.get("width") or 0), int(item.get("height") or 0), str(item.get("format") or "UNKNOWN")))
        return out, metas

    def _effective_sample_cap(self, *, per_sample_queue_bytes: int | None = None) -> int:
        cap = min(self.max_request_samples, self.limits.max_samples_per_request)
        if per_sample_queue_bytes is not None and per_sample_queue_bytes > 0:
            # Leave headroom for 2 concurrent client RPC workers plus 1 executing batch inside max_queued_bytes.
            queue_cap = max(1, self.limits.max_queued_bytes // (per_sample_queue_bytes * 3))
            cap = min(cap, queue_cap)
        return max(1, cap)

    def _max_raw_image_bytes_per_request(self) -> int:
        # Base64 expands raw bytes by 4/3; reserve 64 KiB for JSON framing and cap multi-image HTTP bodies to ~86 MiB.
        body_headroom = max(4096, self.limits.max_body_bytes - 65536)
        return min((body_headroom * 3) // 4, 64 * 1024 * 1024)

    def _run_with_timeout_bisect(
        self,
        sub: Sequence[_T],
        send_fn: Callable[[Sequence[_T]], Any],
    ) -> list[Any]:
        """Execute ``send_fn`` on ``sub``, splitting multi-sample batches in half on HTTP 504 or client timeout."""
        results: list[Any] = []
        pending_stack: list[Sequence[_T]] = [sub]
        while pending_stack:
            cur = pending_stack.pop()
            try:
                results.append(send_fn(cur))
            except NativeDaemonError as exc:
                if len(cur) > 1 and _is_timeout_error(exc):
                    mid = len(cur) // 2
                    logger.warning(
                        "picurate-cpu daemon timed out on batch of %d samples (%s); splitting into %d + %d",
                        len(cur),
                        exc.code or exc.status,
                        mid,
                        len(cur) - mid,
                    )
                    pending_stack.append(cur[mid:])
                    pending_stack.append(cur[:mid])
                    continue
                raise
        return results

    def tag_image_bytes(
        self,
        images: Sequence[tuple[bytes, str]],
        *,
        model: str = TAGGER_API_MODEL,
    ) -> tuple[np.ndarray, list[tuple[int, int, str]]]:
        """Tag ``(raw_bytes, mime_type)`` images via ``POST /v1/tag`` (``probs_base64``).

        Returns ``(probs_f32 [N, num_classes], [(width, height, format), ...])``.
        """
        if not images:
            return np.empty((0, 0), dtype=np.float32), []
        prob_chunks: list[np.ndarray] = []
        metas: list[tuple[int, int, str]] = []
        sample_cap = self._effective_sample_cap(per_sample_queue_bytes=self._tagger_sample_bytes)
        raw_cap = self._max_raw_image_bytes_per_request()

        def _send_tag_chunk(chunk: Sequence[tuple[bytes, str]]) -> tuple[np.ndarray, list[tuple[int, int, str]]]:
            formatted = [f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}" for raw, mime in chunk]
            payload = {
                "model": model,
                "input": formatted,
                "encoding_format": "probs_base64",
            }
            return self._decode_tag_probs(self._request_json("POST", "/v1/tag", payload), len(chunk))

        for sub in _iter_bounded_slices(
            images,
            lambda pair: len(pair[0]) + 192,
            max_samples=sample_cap,
            max_raw_bytes=raw_cap,
        ):
            for chunk_probs, chunk_metas in self._run_with_timeout_bisect(sub, _send_tag_chunk):
                prob_chunks.append(chunk_probs)
                metas.extend(chunk_metas)
        probs = prob_chunks[0] if len(prob_chunks) == 1 else np.concatenate(prob_chunks, axis=0)
        return probs, metas

    def _decode_embeddings(self, body: Any, expected_count: int) -> np.ndarray:
        items = body.get("data") if isinstance(body, dict) else None
        if not isinstance(items, list) or len(items) != expected_count:
            raise NativeDaemonError(f"Expected {expected_count} embeddings from {self.endpoint}, got {body!r}")
        ordered = sorted(items, key=lambda d: int(d["index"]))
        rows = [np.frombuffer(base64.b64decode(item["embedding"]), dtype="<f4") for item in ordered]
        out = np.empty((expected_count, rows[0].shape[0]), dtype=np.float32)
        for idx, vec in enumerate(rows):
            out[idx] = vec
        return out

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        model: str = SIGLIP_API_MODEL,
        normalize: bool = False,
        dimensions: int | None = None,
        task: str | None = None,
        title: str | None = None,
    ) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        chunks: list[np.ndarray] = []
        sample_cap = self._effective_sample_cap()
        text_byte_cap = min(max(4096, self.limits.max_body_bytes // 2), 16 * 1024 * 1024)

        def _send_text_chunk(chunk: Sequence[str]) -> np.ndarray:
            payload: dict[str, Any] = {
                "model": model,
                "input": list(chunk),
                "normalize": normalize,
                "encoding_format": "base64",
            }
            if dimensions is not None:
                payload["dimensions"] = dimensions
            if task is not None:
                payload["task"] = task
            if title is not None:
                payload["title"] = title
            return self._decode_embeddings(self._request_json("POST", "/v1/embeddings", payload), len(chunk))

        for sub in _iter_bounded_slices(
            texts,
            lambda s: len(s.encode("utf-8", errors="replace")) + 32,
            max_samples=sample_cap,
            max_raw_bytes=text_byte_cap,
        ):
            chunks.extend(self._run_with_timeout_bisect(sub, _send_text_chunk))
        return chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)

    def encode_image_bytes(
        self,
        images: Sequence[tuple[bytes, str]],
        *,
        model: str = SIGLIP_API_MODEL,
        normalize: bool = False,
    ) -> np.ndarray:
        """Encode ``(raw_bytes, mime_type)`` images and return ``(N, D)`` float32 embeddings."""
        if not images:
            return np.empty((0, 0), dtype=np.float32)
        chunks: list[np.ndarray] = []
        sample_cap = self._effective_sample_cap(per_sample_queue_bytes=1024 * 768)
        raw_cap = self._max_raw_image_bytes_per_request()

        def _send_image_chunk(chunk: Sequence[tuple[bytes, str]]) -> np.ndarray:
            formatted = [
                [
                    {
                        "type": "image_url",
                        "image_url": f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}",
                    }
                ]
                for raw, mime in chunk
            ]
            payload = {
                "model": model,
                "input": formatted,
                "normalize": normalize,
                "encoding_format": "base64",
            }
            return self._decode_embeddings(self._request_json("POST", "/v1/embeddings", payload), len(chunk))

        for sub in _iter_bounded_slices(
            images,
            lambda pair: len(pair[0]) + 256,
            max_samples=sample_cap,
            max_raw_bytes=raw_cap,
        ):
            chunks.extend(self._run_with_timeout_bisect(sub, _send_image_chunk))
        return chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
