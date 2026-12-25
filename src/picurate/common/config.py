"""Two-layer shared configuration for CLI and GUI: global ``~/.config/picurate/config.toml`` plus optional per-project
overrides in ``project.json["backend"]``.

Resolution order (highest wins):
  CLI flag > environment variable > ``project.json["backend"]`` > ``~/.config/picurate/config.toml`` > built-in default.
"""

from __future__ import annotations

import dataclasses
import fcntl
import json
import logging
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .files import write_text_atomic
from .native_client import (
    DEFAULT_SIGLIP_SEQ_LEN,
    ENV_NATIVE_ENDPOINT,
    ENV_NATIVE_ISA,
    ENV_NATIVE_MODEL_DIR,
    NATIVE_ISA_CHOICES,
)

logger = logging.getLogger(__name__)

ENV_CONFIG_PATH = "PICURATE_CONFIG"
MAX_TAGGER_CONFIG_BATCH_SIZE = 64
BACKEND_MODES = ("auto", "pytorch", "native_local", "native_daemon")
BACKEND_KEYS = (
    "mode",
    "native_endpoint",
    "siglip2_model_dir",
    "tagger_model_dir",
    "native_isa",
    "device",
    "batch_size",
    "siglip_seq_len",
)


def global_config_path() -> Path:
    override = os.environ.get(ENV_CONFIG_PATH)
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "picurate" / "config.toml"


def _toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return repr(val)
    if isinstance(val, str):
        return json.dumps(val, ensure_ascii=False)
    if isinstance(val, list):
        return "[" + ", ".join(_toml_value(v) for v in val) + "]"
    raise TypeError(f"Unsupported TOML value: {val!r}")


def _dump_toml(data: dict[str, Any]) -> str:
    lines: list[str] = []
    for section in ("backend", "gui"):
        table = data.get(section)
        if not isinstance(table, dict) or not table:
            continue
        if lines:
            lines.append("")
        lines.append(f"[{section}]")
        for key, val in table.items():
            if val is None:
                continue
            lines.append(f"{key} = {_toml_value(val)}")
    return ("\n".join(lines) + "\n") if lines else ""


def validate_backend_value(key: str, raw: Any) -> Any:
    """Validate and coerce one backend config key from CLI strings or TOML/JSON values."""
    if key not in BACKEND_KEYS:
        raise ValueError(f"Unknown config key {key!r}; expected one of {', '.join(BACKEND_KEYS)}")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    if key == "mode":
        val = str(raw).strip().lower()
        if val not in BACKEND_MODES:
            raise ValueError(f"Invalid backend mode {raw!r}; expected one of {', '.join(BACKEND_MODES)}")
        return val
    if key == "native_isa":
        val = str(raw).strip().lower()
        if val not in NATIVE_ISA_CHOICES:
            raise ValueError(f"Invalid native_isa {raw!r}; expected one of {', '.join(NATIVE_ISA_CHOICES)}")
        return val
    if key in ("batch_size", "siglip_seq_len"):
        try:
            val = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be a positive integer, got {raw!r}") from exc
        if val < 1:
            raise ValueError(f"{key} must be >= 1, got {val}")
        return val
    # Paths stay as the user wrote them ("~/models/tagger"); _resolve_backend expands them when they are used.
    return str(raw).strip()


def load_global_config() -> dict[str, Any]:
    path = global_config_path()
    if not path.is_file():
        return {"backend": {}, "gui": {}}
    with path.open("rb") as f:
        raw = tomllib.load(f)
    backend_raw = raw.get("backend") if isinstance(raw.get("backend"), dict) else {}
    backend: dict[str, Any] = {}
    for k, v in backend_raw.items():
        if k in BACKEND_KEYS and v is not None:
            backend[k] = validate_backend_value(k, v)
    gui_raw = raw.get("gui") if isinstance(raw.get("gui"), dict) else {}
    recent = [str(p) for p in gui_raw.get("recent_projects", []) if isinstance(p, str) and p.strip()]
    gui: dict[str, Any] = {}
    if recent:
        gui["recent_projects"] = recent
    return {"backend": backend, "gui": gui}


def save_global_config(cfg: dict[str, Any]) -> Path:
    path = global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, _dump_toml(cfg))
    return path


def load_recent_projects(limit: int = 12) -> list[str]:
    cfg = load_global_config()
    return list(cfg.get("gui", {}).get("recent_projects", []))[:limit]


def record_recent_project(project_dir: str | Path, *, limit: int = 12) -> None:
    resolved = str(Path(project_dir).expanduser().resolve())
    cfg = load_global_config()
    gui = cfg.setdefault("gui", {})
    recent = [p for p in gui.get("recent_projects", []) if p != resolved]
    recent.insert(0, resolved)
    gui["recent_projects"] = recent[:limit]
    save_global_config(cfg)


def load_project_backend_config(project_dir: str | Path | None) -> dict[str, Any]:
    if project_dir is None:
        return {}
    cfg_path = Path(project_dir).expanduser() / "project.json"
    if not cfg_path.is_file():
        return {}
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    raw = data.get("backend")
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k in BACKEND_KEYS and v is not None:
            out[k] = validate_backend_value(k, v)
    return out


def set_backend_config(
    key: str,
    value: Any,
    *,
    project_dir: str | Path | None = None,
    lock_project: bool = False,
) -> Path:
    coerced = validate_backend_value(key, value)
    if project_dir is not None:
        proj_root = Path(project_dir).expanduser().resolve()
        cfg_path = proj_root / "project.json"
        if not cfg_path.is_file():
            raise ValueError(f"No project.json found in {cfg_path.parent}")
        lock_stream = None
        if lock_project:
            lock_stream = open(proj_root / "project.lock", "a")
            try:
                fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock_stream.close()
                raise ValueError("The project is open in another editor") from None
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            backend = dict(data.get("backend") or {})
            if coerced is None:
                backend.pop(key, None)
            else:
                backend[key] = coerced
            if backend:
                data["backend"] = backend
            else:
                data.pop("backend", None)
            write_text_atomic(cfg_path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        finally:
            if lock_stream is not None:
                lock_stream.close()
        return cfg_path

    cfg = load_global_config()
    backend = cfg.setdefault("backend", {})
    if coerced is None:
        backend.pop(key, None)
    else:
        backend[key] = coerced
    return save_global_config(cfg)


def effective_backend_config(project_dir: str | Path | None = None) -> dict[str, Any]:
    """Merge global ``config.toml`` with optional ``project.json["backend"]`` (project overrides global)."""
    merged = dict(load_global_config().get("backend", {}))
    merged.update(load_project_backend_config(project_dir))
    return merged


@dataclass(frozen=True, slots=True)
class ResolvedBackend:
    mode: str  # "pytorch", "native_local", "native_daemon"
    native_model_dir: str | None
    native_endpoint: str | None
    native_isa: str
    device: str | None
    batch_size: int | None
    seq_len: int


def _resolve_backend(
    *,
    task: str,  # "siglip2" or "tagger"
    project_dir: str | Path | None = None,
    native_model_dir: str | None = None,
    native_endpoint: str | None = None,
    native_isa: str | None = None,
    device: str | None = None,
    batch_size: int | None = None,
    seq_len: int | None = None,
    use_env: bool = True,
) -> ResolvedBackend:
    if native_model_dir and native_endpoint:
        raise ValueError("Specify only one of --native-model-dir or --native-endpoint, not both.")

    cfg = effective_backend_config(project_dir)
    model_dir_key = "siglip2_model_dir" if task == "siglip2" else "tagger_model_dir"

    env_endpoint = os.environ.get(ENV_NATIVE_ENDPOINT) or None if use_env else None
    env_model_dir = (os.environ.get(ENV_NATIVE_MODEL_DIR) or None) if (use_env and task == "siglip2") else None
    env_isa = (os.environ.get(ENV_NATIVE_ISA) or None) if use_env else None

    eff_isa = (native_isa or env_isa or cfg.get("native_isa") or "auto").lower()
    eff_device = device if device is not None else cfg.get("device")
    eff_batch = batch_size if batch_size is not None else cfg.get("batch_size")
    eff_seq_len = int(seq_len if seq_len is not None else (cfg.get("siglip_seq_len") or DEFAULT_SIGLIP_SEQ_LEN))

    # 1. Explicit CLI native flags win unconditionally.
    if native_endpoint:
        return ResolvedBackend("native_daemon", None, native_endpoint, eff_isa, eff_device, eff_batch, eff_seq_len)
    if native_model_dir:
        return ResolvedBackend("native_local", native_model_dir, None, eff_isa, eff_device, eff_batch, eff_seq_len)

    # 2. Explicit env vars win over config files (unless both env vars conflict).
    if env_model_dir and env_endpoint:
        raise ValueError(f"Both {ENV_NATIVE_MODEL_DIR} and {ENV_NATIVE_ENDPOINT} are set; unset one or pass an explicit flag.")
    if env_endpoint:
        return ResolvedBackend("native_daemon", None, env_endpoint, eff_isa, eff_device, eff_batch, eff_seq_len)
    if env_model_dir:
        return ResolvedBackend("native_local", env_model_dir, None, eff_isa, eff_device, eff_batch, eff_seq_len)

    # 3. Config file mode + configured targets.
    cfg_mode = str(cfg.get("mode") or "auto")
    cfg_endpoint = cfg.get("native_endpoint")
    cfg_model_dir = cfg.get(model_dir_key)
    if cfg_model_dir:
        cfg_model_dir = os.path.expanduser(cfg_model_dir)

    if cfg_mode == "pytorch":
        return ResolvedBackend("pytorch", None, None, eff_isa, eff_device, eff_batch, eff_seq_len)
    if cfg_mode == "native_daemon":
        if not cfg_endpoint:
            raise ValueError("Backend mode is 'native_daemon', but native_endpoint is not configured.")
        return ResolvedBackend("native_daemon", None, cfg_endpoint, eff_isa, eff_device, eff_batch, eff_seq_len)
    if cfg_mode == "native_local":
        if not cfg_model_dir:
            raise ValueError(f"Backend mode is 'native_local', but {model_dir_key} is not configured.")
        return ResolvedBackend("native_local", cfg_model_dir, None, eff_isa, eff_device, eff_batch, eff_seq_len)

    # cfg_mode == "auto"
    if cfg_endpoint:
        return ResolvedBackend("native_daemon", None, cfg_endpoint, eff_isa, eff_device, eff_batch, eff_seq_len)
    if cfg_model_dir:
        return ResolvedBackend("native_local", cfg_model_dir, None, eff_isa, eff_device, eff_batch, eff_seq_len)
    return ResolvedBackend("pytorch", None, None, eff_isa, eff_device, eff_batch, eff_seq_len)


def resolve_siglip_backend(
    project_dir: str | Path | None = None,
    *,
    native_model_dir: str | None = None,
    native_endpoint: str | None = None,
    native_isa: str | None = None,
    device: str | None = None,
    batch_size: int | None = None,
    seq_len: int | None = None,
) -> ResolvedBackend:
    return _resolve_backend(
        task="siglip2",
        project_dir=project_dir,
        native_model_dir=native_model_dir,
        native_endpoint=native_endpoint,
        native_isa=native_isa,
        device=device,
        batch_size=batch_size,
        seq_len=seq_len,
    )


def resolve_tagger_backend(
    project_dir: str | Path | None = None,
    *,
    native_model_dir: str | None = None,
    native_endpoint: str | None = None,
    native_isa: str | None = None,
    device: str | None = None,
    batch_size: int | None = None,
) -> ResolvedBackend:
    resolved = _resolve_backend(
        task="tagger",
        project_dir=project_dir,
        native_model_dir=native_model_dir,
        native_endpoint=native_endpoint,
        native_isa=native_isa,
        device=device,
        batch_size=batch_size,
    )
    if batch_size is None and resolved.batch_size is not None and resolved.batch_size > MAX_TAGGER_CONFIG_BATCH_SIZE:
        logger.warning(
            "Configured backend batch_size=%d exceeds the tagger maximum (%d); clamping to %d",
            resolved.batch_size,
            MAX_TAGGER_CONFIG_BATCH_SIZE,
            MAX_TAGGER_CONFIG_BATCH_SIZE,
        )
        return dataclasses.replace(resolved, batch_size=MAX_TAGGER_CONFIG_BATCH_SIZE)
    return resolved
