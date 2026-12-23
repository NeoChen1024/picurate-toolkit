"""Non-blocking background CLI task runner and expandable log drawer for the unified GUI.

Runs ``python -m picurate.cli <args>`` inside a managed ``QProcess`` so:
- Cancel sends ``SIGINT`` (triggering every CLI subcommand's clean per-batch resume handler).
- Heavy PyTorch/Rust workloads release 100% of VRAM and RAM when finished.
- Live stdout/stderr lines stream into the collapsible log drawer and parse tqdm progress bars.
"""

from __future__ import annotations

import os
import re
import signal
import sys
from dataclasses import dataclass, field

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Qt, Signal
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .theme import ACCENT, DANGER, SUCCESS, TEXT_SECONDARY, icon

_TQDM_PCT = re.compile(r"(\d{1,3})%\|")
_TQDM_FRAC = re.compile(r"\|\s*(\d+)/(\d+)\s*\[")


@dataclass(slots=True)
class TaskSpec:
    title: str
    cli_args: list[str]
    locks: tuple[str, ...] = ()  # subset of ("project", "review", "tags") temporarily yielded while running
    affects: tuple[str, ...] = ()  # workspaces to disable while running and refresh on completion
    env_overrides: dict[str, str] = field(default_factory=dict)


class TaskManager(QObject):
    """Runs one managed ``picurate`` CLI subprocess at a time with live log and progress signals."""

    task_started = Signal(object)  # TaskSpec
    task_log = Signal(str)
    task_progress = Signal(int, str)  # pct (-1 = indeterminate), status detail
    task_finished = Signal(object, int, bool)  # TaskSpec, exit_code, was_cancelled

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._proc: QProcess | None = None
        self._current: TaskSpec | None = None
        self._cancelled = False
        self._buf = ""

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.state() != QProcess.ProcessState.NotRunning

    @property
    def current(self) -> TaskSpec | None:
        return self._current

    def start(self, spec: TaskSpec) -> bool:
        if self.is_running:
            return False
        self._current = spec
        self._cancelled = False
        self._buf = ""

        proc = QProcess(self)
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        for k, v in spec.env_overrides.items():
            env.insert(k, v)
        proc.setProcessEnvironment(env)
        proc.readyReadStandardOutput.connect(self._on_output)
        proc.finished.connect(self._on_finished)
        proc.errorOccurred.connect(self._on_error)

        self._proc = proc
        self.task_started.emit(spec)
        self.task_log.emit(f"$ picurate {' '.join(spec.cli_args)}")
        proc.start(sys.executable, ["-m", "picurate.cli", *spec.cli_args])
        return True

    def cancel(self) -> None:
        if not self.is_running or self._proc is None:
            return
        self._cancelled = True
        pid = self._proc.processId()
        self.task_log.emit("[cancelling: sending SIGINT to finish current batch cleanly...]")
        if pid and os.name != "nt":
            try:
                os.kill(int(pid), signal.SIGINT)
                return
            except OSError:
                pass
        self._proc.terminate()

    def terminate_immediately(self) -> None:
        if self._proc is not None and self._proc.state() != QProcess.ProcessState.NotRunning:
            self._proc.kill()
            self._proc.waitForFinished(2000)

    def _on_output(self) -> None:
        if self._proc is None:
            return
        raw = bytes(self._proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        if not raw:
            return
        self._buf += raw
        parts = re.split(r"[\r\n]+", self._buf)
        self._buf = parts.pop() if parts else ""
        for line in parts:
            text = line.strip()
            if not text:
                continue
            pct = -1
            m_pct = _TQDM_PCT.search(text)
            if m_pct:
                pct = min(100, max(0, int(m_pct.group(1))))
            else:
                m_frac = _TQDM_FRAC.search(text)
                if m_frac and int(m_frac.group(2)) > 0:
                    pct = min(100, round(100 * int(m_frac.group(1)) / int(m_frac.group(2))))
            if pct >= 0:
                self.task_progress.emit(pct, text)
            else:
                self.task_log.emit(text)
                self.task_progress.emit(-1, text)

    def _on_error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self.task_log.emit("Failed to launch picurate subprocess.")

    def _on_finished(self, exit_code: int, _exit_status: QProcess.ExitStatus) -> None:
        if self._buf.strip():
            self.task_log.emit(self._buf.strip())
            self._buf = ""
        spec = self._current
        cancelled = self._cancelled
        self._proc = None
        self._current = None
        self._cancelled = False
        if spec is not None:
            tag = "cancelled" if cancelled or exit_code == 130 else ("done" if exit_code == 0 else f"failed (rc={exit_code})")
            self.task_log.emit(f"[{spec.title}: {tag}]")
            self.task_finished.emit(spec, exit_code, cancelled or exit_code == 130)


class TaskDock(QWidget):
    """Persistent bottom status/progress strip with an expandable monospace live-log drawer."""

    def __init__(self, manager: TaskManager, parent: QWidget | None = None):
        super().__init__(parent)
        self.manager = manager
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Collapsible log drawer (above the slim bar)
        self.drawer = QWidget()
        drawer_layout = QVBoxLayout(self.drawer)
        drawer_layout.setContentsMargins(0, 0, 0, 0)
        drawer_layout.setSpacing(0)

        header = QHBoxLayout()
        header.setContentsMargins(10, 4, 10, 4)
        title = QLabel("Task Output")
        title.setObjectName("SectionTitle")
        header.addWidget(title)
        header.addStretch(1)
        clear_btn = QPushButton("Clear")
        clear_btn.setObjectName("Ghost")
        clear_btn.clicked.connect(lambda: self.log_view.clear())
        hide_btn = QPushButton("Hide")
        hide_btn.setObjectName("Ghost")
        hide_btn.clicked.connect(lambda: self.set_drawer_visible(False))
        header.addWidget(clear_btn)
        header.addWidget(hide_btn)
        drawer_layout.addLayout(header)

        self.log_view = QPlainTextEdit()
        self.log_view.setObjectName("LogView")
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(4000)
        self.log_view.setFixedHeight(190)
        drawer_layout.addWidget(self.log_view)
        self.drawer.setVisible(False)
        outer.addWidget(self.drawer)

        # Always-visible slim task bar
        bar = QWidget()
        bar.setObjectName("TaskBar")
        bar_layout = QHBoxLayout(bar)
        bar_layout.setContentsMargins(10, 5, 10, 5)
        bar_layout.setSpacing(10)

        self.status_dot = QLabel("●")
        self.status_dot.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 10px;")
        bar_layout.addWidget(self.status_dot)

        self.status_label = QLabel("Idle")
        self.status_label.setMinimumWidth(180)
        bar_layout.addWidget(self.status_label, 1)

        self.progress = QProgressBar()
        self.progress.setFixedWidth(220)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setVisible(False)
        bar_layout.addWidget(self.progress)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("Danger")
        self.cancel_btn.setFixedHeight(26)
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self.manager.cancel)
        bar_layout.addWidget(self.cancel_btn)

        self.log_toggle = QPushButton("Logs")
        self.log_toggle.setObjectName("Ghost")
        self.log_toggle.setIcon(icon("terminal", TEXT_SECONDARY, 14))
        self.log_toggle.setCheckable(True)
        self.log_toggle.toggled.connect(self.set_drawer_visible)
        bar_layout.addWidget(self.log_toggle)

        outer.addWidget(bar)

        manager.task_started.connect(self._on_started)
        manager.task_log.connect(self._append_log)
        manager.task_progress.connect(self._on_progress)
        manager.task_finished.connect(self._on_finished)

    def set_drawer_visible(self, visible: bool) -> None:
        self.drawer.setVisible(visible)
        self.log_toggle.blockSignals(True)
        self.log_toggle.setChecked(visible)
        self.log_toggle.blockSignals(False)

    def set_idle_text(self, text: str) -> None:
        if not self.manager.is_running:
            self.status_label.setText(text)

    def _append_log(self, line: str) -> None:
        self.log_view.appendPlainText(line)
        cursor = self.log_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.log_view.setTextCursor(cursor)

    def _on_started(self, spec: TaskSpec) -> None:
        self.status_dot.setStyleSheet(f"color: {ACCENT}; font-size: 10px;")
        self.status_label.setText(f"Running: {spec.title}")
        self.progress.setRange(0, 0)  # indeterminate until tqdm reports %
        self.progress.setVisible(True)
        self.cancel_btn.setVisible(True)
        self.cancel_btn.setEnabled(True)

    def _on_progress(self, pct: int, detail: str) -> None:
        if pct >= 0:
            if self.progress.maximum() == 0:
                self.progress.setRange(0, 100)
            self.progress.setValue(pct)
        short = detail if len(detail) <= 110 else detail[:107] + "..."
        self.status_label.setText(short)

    def _on_finished(self, spec: TaskSpec, exit_code: int, cancelled: bool) -> None:
        self.progress.setVisible(False)
        self.cancel_btn.setVisible(False)
        if cancelled:
            self.status_dot.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 10px;")
            self.status_label.setText(f"{spec.title}: cancelled (progress saved)")
        elif exit_code == 0:
            self.status_dot.setStyleSheet(f"color: {SUCCESS}; font-size: 10px;")
            self.status_label.setText(f"{spec.title}: completed")
        else:
            self.status_dot.setStyleSheet(f"color: {DANGER}; font-size: 10px;")
            self.status_label.setText(f"{spec.title}: failed (exit code {exit_code}), check Logs")
            self.set_drawer_visible(True)
