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
import os
import socket
import threading
import time
import urllib.parse
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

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


class NativeDaemonClient:
    """Thread-safe HTTP/UDS client for ``picurate-cpu serve``."""

    def __init__(
        self,
        endpoint: str,
        *,
        timeout: float = 120.0,
        max_retries: int = 8,
        max_request_samples: int = 32,
    ):
        self.parsed = parse_endpoint(endpoint)
        self.endpoint = self.parsed.display
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_request_samples = max(1, max_request_samples)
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
        headers = {"Accept": "application/json", "Connection": "keep-alive"}
        if body is not None:
            headers["Content-Type"] = "application/json"

        attempt = 0
        reconnected = False
        while True:
            conn = self._get_connection()
            try:
                conn.request(method, path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                status = resp.status
                retry_after = resp.getheader("Retry-After")
            except (
                OSError,
                http.client.RemoteDisconnected,
                http.client.CannotSendRequest,
                http.client.ResponseNotReady,
            ) as exc:
                self._drop_connection()
                if not reconnected:
                    reconnected = True
                    continue
                raise NativeDaemonError(f"Cannot reach picurate-cpu daemon at {self.endpoint}: {exc}") from exc

            reconnected = False
            try:
                parsed = json.loads(raw.decode("utf-8")) if raw else {}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise NativeDaemonError(
                    f"Invalid JSON from picurate-cpu daemon at {self.endpoint} (HTTP {status})",
                    status=status,
                ) from exc

            if 200 <= status < 300:
                return parsed

            err = parsed.get("error") if isinstance(parsed, dict) else None
            msg = err.get("message") if isinstance(err, dict) else f"HTTP {status}"
            code = err.get("code") if isinstance(err, dict) else None

            if status == 429 and attempt < self.max_retries:
                attempt += 1
                try:
                    base_wait = float(retry_after) if retry_after is not None else 0.1
                except ValueError:
                    base_wait = 0.1
                # Short sub-second backoff first so tight local pipelines refill smoothly without 1s stalls.
                wait_s = min(max(0.05 * (1.6 ** (attempt - 1)), 0.02), max(base_wait, 2.0))
                time.sleep(wait_s)
                continue

            raise NativeDaemonError(
                f"picurate-cpu daemon ({self.endpoint}) error (HTTP {status}): {msg}",
                status=status,
                code=code,
            )

    def list_models(self) -> dict[str, dict[str, Any]]:
        body = self._request_json("GET", "/v1/models")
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
        step = self.max_request_samples
        for start in range(0, len(images), step):
            sub = images[start : start + step]
            formatted = [f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}" for raw, mime in sub]
            payload = {
                "model": model,
                "input": formatted,
                "encoding_format": "probs_base64",
            }
            chunk_probs, chunk_metas = self._decode_tag_probs(self._request_json("POST", "/v1/tag", payload), len(sub))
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
        step = self.max_request_samples
        for start in range(0, len(texts), step):
            sub = list(texts[start : start + step])
            payload: dict[str, Any] = {
                "model": model,
                "input": sub,
                "normalize": normalize,
                "encoding_format": "base64",
            }
            if dimensions is not None:
                payload["dimensions"] = dimensions
            if task is not None:
                payload["task"] = task
            if title is not None:
                payload["title"] = title
            chunks.append(self._decode_embeddings(self._request_json("POST", "/v1/embeddings", payload), len(sub)))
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
        step = self.max_request_samples
        for start in range(0, len(images), step):
            sub = images[start : start + step]
            formatted = [
                [
                    {
                        "type": "image_url",
                        "image_url": f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}",
                    }
                ]
                for raw, mime in sub
            ]
            payload = {
                "model": model,
                "input": formatted,
                "normalize": normalize,
                "encoding_format": "base64",
            }
            chunks.append(self._decode_embeddings(self._request_json("POST", "/v1/embeddings", payload), len(sub)))
        return chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
