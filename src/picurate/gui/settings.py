"""Settings dialog for shared two-layer backend configuration and project-level settings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThreadPool, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..common.config import (
    BACKEND_MODES,
    global_config_path,
    load_global_config,
    load_project_backend_config,
    resolve_siglip_backend,
    resolve_tagger_backend,
    set_backend_config,
    validate_backend_value,
)
from ..common.native_client import NATIVE_ISA_CHOICES, NativeDaemonClient
from ..common.qt import Job
from ..dataset_editor.repair import MODEL_DEFAULTS
from ..project.project import Project
from .theme import DANGER, SUCCESS, TEXT_SECONDARY


def _probe_backend(project_dir: Path | None) -> tuple[bool, str]:
    """Probe the currently configured SigLIP2 and Tagger backends without modifying any state."""
    lines: list[str] = []
    ok = True
    try:
        sig = resolve_siglip_backend(project_dir)
        tag = resolve_tagger_backend(project_dir)
    except ValueError as exc:
        return False, f"Configuration error: {exc}"

    lines.append(f"SigLIP2 resolved: mode={sig.mode}, isa={sig.native_isa}, seq_len={sig.seq_len}")
    lines.append(f"Tagger resolved:  mode={tag.mode}, isa={tag.native_isa}")

    # Probe daemon if either uses native_daemon
    endpoints = {ep for ep in (sig.native_endpoint, tag.native_endpoint) if ep}
    for ep in endpoints:
        try:
            client = NativeDaemonClient(ep, timeout=5.0, max_retries=1)
            models = client.list_models()
            client.close()
            if models:
                desc = ", ".join(f"{mid} ({m.get('precision', '?')})" for mid, m in sorted(models.items()))
                lines.append(f"Daemon {ep}: OK -> {desc}")
            else:
                lines.append(f"Daemon {ep}: reachable, but no models loaded")
                ok = False
        except Exception as exc:  # noqa: BLE001
            lines.append(f"Daemon {ep}: FAILED ({exc})")
            ok = False

    # Probe local native model directories
    for label, mdir in (("SigLIP2 local", sig.native_model_dir), ("Tagger local", tag.native_model_dir)):
        if not mdir:
            continue
        p = Path(mdir)
        cfg_p = p / "config.json"
        if not cfg_p.is_file():
            lines.append(f"{label} ({mdir}): MISSING config.json")
            ok = False
            continue
        try:
            meta = json.loads(cfg_p.read_text(encoding="utf-8"))
            lines.append(f"{label}: {meta.get('model')} ({meta.get('precision')}) @ {meta.get('revision', '?')[:12]}")
        except Exception as exc:  # noqa: BLE001
            lines.append(f"{label}: unreadable config.json ({exc})")
            ok = False
    if sig.mode == "native_local" or tag.mode == "native_local":
        try:
            import picurate_native  # noqa: F401

            lines.append("picurate_native extension: installed")
        except ImportError:
            lines.append("picurate_native extension: NOT installed (build with maturin develop --release)")
            ok = False

    if sig.mode == "pytorch" or tag.mode == "pytorch":
        try:
            import torch

            if torch.cuda.is_available():
                lines.append(f"PyTorch {torch.__version__}: CUDA available ({torch.cuda.get_device_name(0)})")
            else:
                lines.append(f"PyTorch {torch.__version__}: CPU only (CUDA unavailable)")
        except ImportError:
            lines.append("PyTorch: NOT installed")
            ok = False

    return ok, "\n".join(lines)


class SettingsDialog(QDialog):
    """Unified settings dialog for global/project backend config and project editor/repair settings."""

    settings_saved = Signal()

    def __init__(self, project: Project | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.project = project
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.setWindowTitle("Settings")
        self.resize(680, 560)

        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)

        self.tabs.addTab(self._build_backend_tab(), "Inference Backend")
        if self.project is not None:
            self.tabs.addTab(self._build_project_tab(), "Project & Repair")

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._load_backend_fields()

    def _build_backend_tab(self) -> QWidget:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setSpacing(12)

        scope_row = QHBoxLayout()
        scope_row.addWidget(QLabel("Editing scope:"))
        self.scope_combo = QComboBox()
        self.scope_combo.addItem(f"Global ({global_config_path()})", "global")
        if self.project is not None:
            self.scope_combo.addItem(f"Project override ({self.project.directory.name}/project.json)", "project")
        self.scope_combo.currentIndexChanged.connect(self._load_backend_fields)
        scope_row.addWidget(self.scope_combo, 1)
        outer.addLayout(scope_row)

        hint = QLabel("Precedence: CLI flags > environment variables > project.json > global config.toml > defaults.")
        hint.setObjectName("Muted")
        hint.setWordWrap(True)
        outer.addWidget(hint)

        form = QFormLayout()
        form.setSpacing(8)

        self.mode_combo = QComboBox()
        self.mode_combo.addItem("<inherit / unset>", "")
        for m in BACKEND_MODES:
            self.mode_combo.addItem(m, m)
        form.addRow("Backend mode", self.mode_combo)

        self.endpoint_edit = QLineEdit()
        self.endpoint_edit.setPlaceholderText("http://127.0.0.1:8000 or unix:///run/picurate.sock")
        form.addRow("Daemon endpoint", self.endpoint_edit)

        self.siglip_dir_edit = QLineEdit()
        self.siglip_dir_edit.setPlaceholderText("Packed SigLIP2 model directory (optional)")
        form.addRow("SigLIP2 model dir", self._dir_row(self.siglip_dir_edit, "Select packed SigLIP2 directory"))

        self.tagger_dir_edit = QLineEdit()
        self.tagger_dir_edit.setPlaceholderText("Packed PixAI Tagger model directory (optional)")
        form.addRow("Tagger model dir", self._dir_row(self.tagger_dir_edit, "Select packed PixAI Tagger directory"))

        self.isa_combo = QComboBox()
        self.isa_combo.addItem("<inherit / auto>", "")
        for isa in NATIVE_ISA_CHOICES:
            self.isa_combo.addItem(isa, isa)
        form.addRow("Native SIMD ISA", self.isa_combo)

        self.device_edit = QLineEdit()
        self.device_edit.setPlaceholderText("auto (leave blank), cuda, cuda:0, or cpu")
        form.addRow("PyTorch device", self.device_edit)

        self._loaded_batch_size: int | None = None
        self._loaded_siglip_seq_len: int | None = None
        self._batch_edited = False
        self._seq_len_edited = False

        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(0, 512)
        self.batch_spin.setSpecialValueText("auto")
        self.batch_spin.valueChanged.connect(self._on_batch_spin_changed)
        form.addRow("Default batch size", self.batch_spin)

        self.seq_len_spin = QSpinBox()
        self.seq_len_spin.setRange(0, 4096)
        self.seq_len_spin.setSingleStep(64)
        self.seq_len_spin.setSpecialValueText("default (1024)")
        self.seq_len_spin.valueChanged.connect(self._on_seq_len_spin_changed)
        form.addRow("SigLIP2 seq-len", self.seq_len_spin)

        outer.addLayout(form)

        probe_row = QHBoxLayout()
        self.probe_btn = QPushButton("Test Current Backend")
        self.probe_btn.clicked.connect(self._run_probe)
        probe_row.addWidget(self.probe_btn)
        probe_row.addStretch(1)
        outer.addLayout(probe_row)

        self.probe_result = QLabel("Save changes first, or click Test to check the active backend.")
        self.probe_result.setObjectName("Muted")
        self.probe_result.setWordWrap(True)
        outer.addWidget(self.probe_result)
        outer.addStretch(1)
        return page

    def _dir_row(self, edit: QLineEdit, title: str) -> QWidget:
        w = QWidget()
        row = QHBoxLayout(w)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(edit, 1)
        btn = QPushButton("Browse...")
        btn.clicked.connect(lambda: self._pick_dir(edit, title))
        row.addWidget(btn)
        return w

    def _pick_dir(self, edit: QLineEdit, title: str) -> None:
        chosen = QFileDialog.getExistingDirectory(self, title, edit.text() or "")
        if chosen:
            edit.setText(chosen)

    def _on_batch_spin_changed(self, _value: int) -> None:
        self._batch_edited = True

    def _on_seq_len_spin_changed(self, _value: int) -> None:
        self._seq_len_edited = True

    def _load_backend_fields(self) -> None:
        scope = self.scope_combo.currentData()
        if scope == "project" and self.project is not None:
            data = load_project_backend_config(self.project.directory)
        else:
            data = load_global_config().get("backend", {})
        self._loaded_backend = dict(data)

        self._set_combo_data(self.mode_combo, data.get("mode", ""))
        self.endpoint_edit.setText(str(data.get("native_endpoint") or ""))
        self.siglip_dir_edit.setText(str(data.get("siglip2_model_dir") or ""))
        self.tagger_dir_edit.setText(str(data.get("tagger_model_dir") or ""))
        self._set_combo_data(self.isa_combo, data.get("native_isa", ""))
        self.device_edit.setText(str(data.get("device") or ""))

        raw_batch = data.get("batch_size")
        self._loaded_batch_size = int(raw_batch) if raw_batch is not None else None
        self.batch_spin.blockSignals(True)
        self.batch_spin.setRange(0, max(512, self._loaded_batch_size or 0))
        self.batch_spin.setValue(self._loaded_batch_size or 0)
        self.batch_spin.blockSignals(False)
        self._batch_edited = False

        raw_seq = data.get("siglip_seq_len")
        self._loaded_siglip_seq_len = int(raw_seq) if raw_seq is not None else None
        self.seq_len_spin.blockSignals(True)
        self.seq_len_spin.setRange(0, max(4096, self._loaded_siglip_seq_len or 0))
        self.seq_len_spin.setValue(self._loaded_siglip_seq_len or 0)
        self.seq_len_spin.blockSignals(False)
        self._seq_len_edited = False

    @staticmethod
    def _set_combo_data(combo: QComboBox, value: Any) -> None:
        idx = combo.findData(value or "")
        combo.setCurrentIndex(idx if idx >= 0 else 0)

    def _build_project_tab(self) -> QWidget:
        assert self.project is not None
        page = QWidget()
        form = QFormLayout(page)
        form.setSpacing(8)

        self.export_format = QComboBox()
        self.export_format.addItems(["PNG", "WEBP"])
        self.export_format.setCurrentText(str(self.project.settings.get("format", "PNG")))
        form.addRow("Export image format", self.export_format)

        self.spaces_check = QCheckBox("Convert underscores to spaces on completion")
        self.spaces_check.setChecked(bool(self.project.settings.get("spaces", True)))
        form.addRow("Caption completion", self.spaces_check)

        self.escape_check = QCheckBox("Escape parentheses on completion")
        self.escape_check.setChecked(bool(self.project.settings.get("escape", False)))
        form.addRow("", self.escape_check)

        current = {**MODEL_DEFAULTS, **self.project.settings.get("inference", {})}
        self.mask_backend = QComboBox()
        self.mask_backend.addItems(["Hi-SAM", "SAM-TS", "SAM 2.1", "Manual"])
        self.mask_backend.setCurrentText(current["mask_backend"])
        form.addRow("Default mask model", self.mask_backend)

        self.mask_device = QComboBox()
        self.mask_device.addItems(["Auto", "CPU", "cuda:0"])
        self.mask_device.setEditable(True)
        self.mask_device.setCurrentText(current["mask_device"])
        form.addRow("Mask device", self.mask_device)

        self.lama_device = QComboBox()
        self.lama_device.addItems(["Auto", "CPU", "cuda:0"])
        self.lama_device.setEditable(True)
        self.lama_device.setCurrentText(current["lama_device"])
        form.addRow("LaMa device", self.lama_device)

        self.expand_spin = QSpinBox()
        self.expand_spin.setRange(-20, 40)
        self.expand_spin.setValue(int(current["expansion"]))
        form.addRow("Default mask expand (px)", self.expand_spin)

        self.context_spin = QSpinBox()
        self.context_spin.setRange(16, 256)
        self.context_spin.setValue(int(current["context"]))
        form.addRow("LaMa context (px)", self.context_spin)

        self.offline_check = QCheckBox("Offline mode (use cached repair weights only)")
        self.offline_check.setChecked(bool(current["offline"]))
        form.addRow("", self.offline_check)

        return page

    def _save_backend_scope(self) -> None:
        scope = self.scope_combo.currentData()
        proj_dir = self.project.directory if (scope == "project" and self.project is not None) else None
        batch_val = (
            (self.batch_spin.value() if self.batch_spin.value() > 0 else None) if self._batch_edited else self._loaded_batch_size
        )
        seq_val = (
            (self.seq_len_spin.value() if self.seq_len_spin.value() > 0 else None)
            if self._seq_len_edited
            else self._loaded_siglip_seq_len
        )
        updates = {
            "mode": self.mode_combo.currentData() or None,
            "native_endpoint": self.endpoint_edit.text().strip() or None,
            "siglip2_model_dir": self.siglip_dir_edit.text().strip() or None,
            "tagger_model_dir": self.tagger_dir_edit.text().strip() or None,
            "native_isa": self.isa_combo.currentData() or None,
            "device": self.device_edit.text().strip() or None,
            "batch_size": batch_val,
            "siglip_seq_len": seq_val,
        }
        # Only what the form changed is written: Save without an edit leaves the file as it is on disk.
        for k, v in updates.items():
            coerced = validate_backend_value(k, v)
            if coerced != self._loaded_backend.get(k):
                set_backend_config(k, v, project_dir=proj_dir)
                self._loaded_backend[k] = coerced  # the dialog stays open after a probe
        if proj_dir is not None and self.project is not None:
            b_cfg = load_project_backend_config(proj_dir)
            if b_cfg:
                self.project.settings["backend"] = b_cfg
            else:
                self.project.settings.pop("backend", None)

    def _run_probe(self) -> None:
        try:
            self._save_backend_scope()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Setting", str(exc))
            return
        self.probe_btn.setEnabled(False)
        self.probe_result.setStyleSheet(f"color: {TEXT_SECONDARY};")
        self.probe_result.setText("Probing backend...")
        proj_dir = self.project.directory if self.project is not None else None

        def done(res: tuple[bool, str]) -> None:
            ok, msg = res
            self.probe_btn.setEnabled(True)
            self.probe_result.setStyleSheet(f"color: {SUCCESS if ok else DANGER};")
            self.probe_result.setText(msg)

        def fail(err: str) -> None:
            self.probe_btn.setEnabled(True)
            self.probe_result.setStyleSheet(f"color: {DANGER};")
            self.probe_result.setText(f"Probe error: {err}")

        self.pool.start(Job(lambda _s: _probe_backend(proj_dir)).connect(done, fail))

    def _save(self) -> None:
        try:
            self._save_backend_scope()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Setting", str(exc))
            return
        if self.project is not None:
            self.project.settings["format"] = self.export_format.currentText()
            self.project.settings["spaces"] = self.spaces_check.isChecked()
            self.project.settings["escape"] = self.escape_check.isChecked()
            self.project.settings["inference"] = {
                "mask_backend": self.mask_backend.currentText(),
                "mask_device": self.mask_device.currentText().strip() or "Auto",
                "lama_device": self.lama_device.currentText().strip() or "Auto",
                "expansion": self.expand_spin.value(),
                "context": self.context_spin.value(),
                "offline": self.offline_check.isChecked(),
            }
            self.project.save_settings()
        self.settings_saved.emit()
        self.accept()
