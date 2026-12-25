"""Overview workspace: project health dashboard, source management, CLI pipeline launchers, GC/trash, and history rollback."""

from __future__ import annotations

import datetime
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt, QThreadPool, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..common.qt import Job
from ..dedupe.calibrate import VARIANTS, default_variants
from ..dedupe.keeping import load_policies
from ..project.project import MOVE_TYPES, Project
from .tasks import TaskSpec
from .theme import ACCENT, DANGER, SUCCESS, TEXT_SECONDARY, WARNING, icon


def _embeddings_text(emb: dict | None) -> tuple[str, bool]:
    """The embedding database line of the project status, and whether the stored embeddings need a forced re-encode."""
    if emb is None:
        return "no embeddings yet", False
    if emb.get("mismatch") == "decode_policy":
        have = emb.get("decode_policy") or "none recorded"
        return f"embeddings have image decode policy {have}, not {emb.get('expected_decode_policy')}: force a re-encode", True
    if emb.get("schema_mismatch"):
        return f"embeddings have schema version {emb.get('schema_version')}: force a re-encode", True
    return f"{emb['active_encoded']:,} embedded", False


def _stat_card(title: str) -> tuple[QFrame, QLabel, QLabel]:
    card = QFrame()
    card.setObjectName("StatCard")
    box = QVBoxLayout(card)
    box.setContentsMargins(14, 12, 14, 12)
    box.setSpacing(3)
    lbl = QLabel(title)
    lbl.setObjectName("StatLabel")
    val = QLabel("-")
    val.setObjectName("StatValue")
    sub = QLabel("")
    sub.setObjectName("Muted")
    sub.setWordWrap(True)
    box.addWidget(lbl)
    box.addWidget(val)
    box.addWidget(sub)
    return card, val, sub


def _action_card(title: str, subtitle: str, btn_text: str, handler: Callable[[], None], *, primary: bool = False) -> QFrame:
    card = QFrame()
    card.setObjectName("Card")
    box = QVBoxLayout(card)
    box.setContentsMargins(14, 12, 14, 12)
    box.setSpacing(6)
    t = QLabel(title)
    t.setObjectName("SectionTitle")
    s = QLabel(subtitle)
    s.setObjectName("Muted")
    s.setWordWrap(True)
    box.addWidget(t)
    box.addWidget(s, 1)
    row = QHBoxLayout()
    row.addStretch(1)
    btn = QPushButton(btn_text)
    if primary:
        btn.setObjectName("Primary")
    btn.clicked.connect(handler)
    row.addWidget(btn)
    box.addLayout(row)
    return card


class OverviewWorkspace(QWidget):
    """Project command center replacing day-to-day CLI juggling with one clean dashboard."""

    run_task_requested = Signal(object)  # TaskSpec
    navigate_requested = Signal(str)  # workspace key
    relink_requested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.project: Project | None = None
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        root.addWidget(scroll)

        body = QWidget()
        scroll.setWidget(body)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(20, 18, 20, 20)
        layout.setSpacing(16)

        # Top header
        hdr = QHBoxLayout()
        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        self.title_label = QLabel("Project Overview")
        self.title_label.setObjectName("PageTitle")
        self.path_label = QLabel("")
        self.path_label.setObjectName("Muted")
        title_col.addWidget(self.title_label)
        title_col.addWidget(self.path_label)
        hdr.addLayout(title_col, 1)

        self.import_btn = QPushButton("Import Images...")
        self.import_btn.setIcon(icon("folder", size=16))
        self.import_btn.clicked.connect(self.open_import_dialog)
        self.sync_btn = QPushButton("Sync Sources")
        self.sync_btn.setObjectName("Primary")
        self.sync_btn.setIcon(icon("sync", "#ffffff", 16))
        self.sync_btn.clicked.connect(self.run_sync)
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self.refresh)
        hdr.addWidget(self.import_btn)
        hdr.addWidget(self.sync_btn)
        hdr.addWidget(self.refresh_btn)
        layout.addLayout(hdr)

        # KPI Stat cards
        stats_row = QHBoxLayout()
        stats_row.setSpacing(12)
        c1, self.val_images, self.sub_images = _stat_card("ACTIVE IMAGES")
        c2, self.val_excluded, self.sub_excluded = _stat_card("EXCLUDED")
        c3, self.val_dupes, self.sub_dupes = _stat_card("DUPLICATES")
        c4, self.val_tagged, self.sub_tagged = _stat_card("TAGGED")
        c5, self.val_backend, self.sub_backend = _stat_card("BACKEND")
        for c in (c1, c2, c3, c4, c5):
            stats_row.addWidget(c, 1)
        layout.addLayout(stats_row)

        # Pipeline actions grid
        sec_actions = QLabel("Pipeline Actions")
        sec_actions.setObjectName("SectionTitle")
        layout.addWidget(sec_actions)

        grid = QGridLayout()
        grid.setSpacing(12)
        grid.addWidget(
            _action_card(
                "Find Duplicates",
                "Encode new images and match duplicate groups into review.sqlite.",
                "Run Dedupe...",
                self.open_dedupe_dialog,
                primary=True,
            ),
            0,
            0,
        )
        grid.addWidget(
            _action_card(
                "Update Embeddings",
                "Update embeddings.sqlite only (optional reuse from another database).",
                "Update DB...",
                self.open_update_db_dialog,
            ),
            0,
            1,
        )
        grid.addWidget(
            _action_card(
                "Dedupe Incoming Folder",
                "Check a new folder against this library and move duplicates to trash.",
                "Dedupe-Import...",
                self.open_dedupe_import_dialog,
            ),
            0,
            2,
        )
        grid.addWidget(
            _action_card(
                "Calibrate Threshold",
                "Synthesize lossy copies to measure distance distributions and suggest a threshold.",
                "Calibrate...",
                self.open_calibrate_dialog,
            ),
            1,
            0,
        )
        grid.addWidget(
            _action_card(
                "Batch Tagging",
                "Run PixAI Tagger v1.0 over new/changed images into tags.sqlite.",
                "Tag Update...",
                self.open_tag_update_dialog,
            ),
            1,
            1,
        )
        grid.addWidget(
            _action_card(
                "Trash Excluded & GC",
                "Move excluded copies into project trash/ or prune old edit history.",
                "Trash / GC...",
                self.open_gc_dialog,
            ),
            1,
            2,
        )
        layout.addLayout(grid)

        # Bottom split: Sources + Recent Operations / Rollback
        bottom = QHBoxLayout()
        bottom.setSpacing(12)

        # Sources card
        src_card = QFrame()
        src_card.setObjectName("Card")
        src_box = QVBoxLayout(src_card)
        src_box.setContentsMargins(14, 12, 14, 12)
        src_hdr = QHBoxLayout()
        src_title = QLabel("Source Folders")
        src_title.setObjectName("SectionTitle")
        src_hdr.addWidget(src_title)
        src_hdr.addStretch(1)
        relink_btn = QPushButton("Relink...")
        relink_btn.setObjectName("Ghost")
        relink_btn.clicked.connect(self.relink_requested.emit)
        src_hdr.addWidget(relink_btn)
        src_box.addLayout(src_hdr)

        self.sources_table = QTableWidget(0, 3)
        self.sources_table.setHorizontalHeaderLabels(["Path", "Images", "Status"])
        self.sources_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.sources_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.sources_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.sources_table.verticalHeader().setVisible(False)
        self.sources_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.sources_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.sources_table.setMinimumHeight(180)
        src_box.addWidget(self.sources_table)
        bottom.addWidget(src_card, 1)

        # History & Rollback card
        hist_card = QFrame()
        hist_card.setObjectName("Card")
        hist_box = QVBoxLayout(hist_card)
        hist_box.setContentsMargins(14, 12, 14, 12)
        hist_hdr = QHBoxLayout()
        hist_title = QLabel("Recent Operations")
        hist_title.setObjectName("SectionTitle")
        hist_hdr.addWidget(hist_title)
        hist_hdr.addStretch(1)
        self.rollback_btn = QPushButton("Rollback Selected")
        self.rollback_btn.setObjectName("Ghost")
        self.rollback_btn.clicked.connect(self._rollback_selected)
        hist_hdr.addWidget(self.rollback_btn)
        hist_box.addLayout(hist_hdr)

        self.history_table = QTableWidget(0, 4)
        self.history_table.setHorizontalHeaderLabels(["Op", "Time", "Kind", "Description"])
        self.history_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.history_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.history_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.history_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.history_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.history_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.history_table.setMinimumHeight(180)
        hist_box.addWidget(self.history_table)
        bottom.addWidget(hist_card, 1)

        layout.addLayout(bottom)
        layout.addStretch(1)

    def set_project(self, project: Project | None) -> None:
        # A status job reads the project of this workspace on a pool thread, and the caller closes that project next:
        # no job may still run when the project is replaced.
        self.pool.waitForDone()
        self.project = project
        if project is None:
            self.title_label.setText("No Project Loaded")
            self.path_label.setText("")
            return
        self.title_label.setText(project.directory.name)
        self.path_label.setText(str(project.directory))
        self.refresh()

    def refresh(self) -> None:
        if self.project is None:
            return
        project = self.project

        def load(_signals):
            return project, project.status_summary(), project.ops(30)

        self.pool.start(Job(load).connect(self._apply_summary, lambda _err: None))

    def _apply_summary(self, payload: tuple[Project, dict, list[dict]]) -> None:
        project, info, ops = payload
        if project is not self.project:
            return  # the answer for a project that was closed in the meantime
        img = info["images"]
        self.val_images.setText(f"{img['active']:,}")
        self.sub_images.setText(f"{img['total']:,} total · {img['missing']:,} missing · {img['trashed']:,} trashed")

        self.val_excluded.setText(f"{img['excluded_total']:,}")
        self.sub_excluded.setText(
            f"{img['excluded_dedupe']:,} dedupe · {img['excluded_human']:,} human · {img['trash_candidates']:,} ready to trash"
        )

        rev = info["review"]
        if rev is None:
            self.val_dupes.setText("None")
            self.sub_dupes.setText("Run Dedupe to match groups")
        elif rev.get("schema_mismatch"):
            self.val_dupes.setText("Mismatch")
            self.sub_dupes.setText(str(rev.get("error", "")))
        else:
            c = rev["counts"]
            self.val_dupes.setText(f"{c.get('pending', 0):,} pending")
            self.sub_dupes.setText(f"{c.get('decided', 0):,} decided · policy {rev['policy']}")

        tags = info["tags"]
        if tags is None:
            self.val_tagged.setText("None")
            self.sub_tagged.setText("Run Tag Update to score images")
        elif tags.get("schema_mismatch"):
            self.val_tagged.setText("Mismatch")
            self.sub_tagged.setText(str(tags.get("error", "")))
        else:
            self.val_tagged.setText(f"{tags['active_tagged']:,} / {img['active']:,}")
            self.sub_tagged.setText(f"{tags['dtype']} · style {tags['caption_style']}")

        emb = info["embeddings"]
        backend = info["backend"]
        mode = backend.get("mode", "auto")
        emb_txt, emb_unusable = _embeddings_text(emb)
        if backend.get("native_endpoint"):
            self.val_backend.setText("Daemon")
            backend_txt = str(backend["native_endpoint"])
        elif backend.get("siglip2_model_dir") or backend.get("tagger_model_dir"):
            self.val_backend.setText("Native CPU")
            backend_txt = f"mode={mode}, isa={backend.get('native_isa', 'auto')}"
        else:
            self.val_backend.setText("PyTorch")
            backend_txt = ""
        # The card has no room for the embedding count next to an endpoint, but embeddings that cannot be used are
        # shown with every backend.
        if not backend_txt:
            backend_txt = emb_txt
        elif emb_unusable:
            backend_txt = f"{backend_txt} · {emb_txt}"
        self.sub_backend.setText(backend_txt)

        # Populate sources table
        sources = info["sources"]
        self.sources_table.setRowCount(len(sources))
        for r, src in enumerate(sources):
            self.sources_table.setItem(r, 0, QTableWidgetItem(src["path"]))
            self.sources_table.setItem(r, 1, QTableWidgetItem(f"{src['items']:,}"))
            st_item = QTableWidgetItem("OK" if src["exists"] else "MISSING")
            st_item.setForeground(Qt.GlobalColor.green if src["exists"] else Qt.GlobalColor.red)
            self.sources_table.setItem(r, 2, st_item)

        # Populate history table
        self.history_table.setRowCount(len(ops))
        for r, op in enumerate(ops):
            at = datetime.datetime.fromtimestamp(op["at"]).strftime("%Y-%m-%d %H:%M")
            id_item = QTableWidgetItem(str(op["id"]))
            id_item.setData(Qt.ItemDataRole.UserRole, int(op["id"]))
            self.history_table.setItem(r, 0, id_item)
            self.history_table.setItem(r, 1, QTableWidgetItem(at))
            self.history_table.setItem(r, 2, QTableWidgetItem(f"{op['kind']} ({op['changes']})"))
            self.history_table.setItem(r, 3, QTableWidgetItem(op["description"] or ""))

    # -- CLI Task Launchers ------------------------------------------------------------------------------------------

    def run_sync(self) -> None:
        if self.project is None:
            return
        self.run_task_requested.emit(
            TaskSpec(
                title="Sync Sources",
                cli_args=["project", "sync", str(self.project.directory)],
                locks=("project",),
                affects=("overview", "duplicates", "culling", "tagging", "editor"),
            )
        )

    def open_import_dialog(self) -> None:
        if self.project is None:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Import Images")
        dlg.resize(540, 300)
        form = QFormLayout(dlg)

        src_edit = QLineEdit()
        src_edit.setPlaceholderText("Folder to import")
        src_row = QHBoxLayout()
        src_row.addWidget(src_edit, 1)
        browse = QPushButton("Browse...")
        browse.clicked.connect(
            lambda: src_edit.setText(QFileDialog.getExistingDirectory(dlg, "Select Image Folder") or src_edit.text())
        )
        src_row.addWidget(browse)
        form.addRow("Source folder", src_row)

        recursive = QCheckBox("Include subdirectories (-r)")
        recursive.setChecked(True)
        hidden = QCheckBox("Include hidden files/folders")
        no_captions = QCheckBox("Ignore same-stem .txt captions")
        form.addRow("", recursive)
        form.addRow("", hidden)
        form.addRow("", no_captions)

        rules = QPlainTextEdit()
        rules.setPlaceholderText("Optional rsync-style filter rules, one per line:\n+ */\n+ *.png\n- *")
        rules.setMaximumHeight(85)
        form.addRow("Filter rules", rules)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        folder = src_edit.text().strip()
        if not folder or not Path(folder).exists():
            QMessageBox.warning(self, "Import", "Select an existing folder to import.")
            return

        args = ["project", "import", str(self.project.directory)]
        if recursive.isChecked():
            args.append("-r")
        if hidden.isChecked():
            args.append("--include-hidden")
        if no_captions.isChecked():
            args.append("--no-captions")
        for line in rules.toPlainText().splitlines():
            s = line.strip()
            if s.startswith("+ "):
                args.extend(["--include", s[2:].strip()])
            elif s.startswith("- "):
                args.extend(["--exclude", s[2:].strip()])
        args.append(folder)
        self.run_task_requested.emit(
            TaskSpec(
                title="Import Images",
                cli_args=args,
                locks=("project",),
                affects=("overview", "duplicates", "culling", "tagging", "editor"),
            )
        )

    def open_dedupe_dialog(self) -> None:
        if self.project is None:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Run Dedupe")
        dlg.resize(440, 290)
        form = QFormLayout(dlg)

        th = QDoubleSpinBox()
        th.setRange(0.0, 20.0)
        th.setDecimals(3)
        th.setSingleStep(0.05)
        th.setValue(0.100)
        form.addRow("Auto threshold (-t)", th)

        rev_th = QDoubleSpinBox()
        rev_th.setRange(0.0, 20.0)
        rev_th.setDecimals(3)
        rev_th.setSingleStep(0.1)
        rev_th.setValue(1.500)
        form.addRow("Review threshold", rev_th)

        policy = QComboBox()
        policies = load_policies()
        for name in policies:
            policy.addItem(name)
        if "highest-quality" in policies:
            policy.setCurrentText("highest-quality")
        form.addRow("Keeping policy (-k)", policy)

        pixel = QCheckBox("Run pixel check (safe automatic decisions)")
        pixel.setChecked(True)
        force = QCheckBox("Force re-encode embeddings (-f)")
        skip_upd = QCheckBox("Skip encoding update (--skip-update)")
        form.addRow("", pixel)
        form.addRow("", force)
        form.addRow("", skip_upd)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        args = [
            "dedupe",
            "run",
            str(self.project.directory),
            "-t",
            f"{th.value():.4g}",
            "--review-threshold",
            f"{max(rev_th.value(), th.value()):.4g}",
            "-k",
            policy.currentText(),
        ]
        if not pixel.isChecked():
            args.append("--no-pixel-check")
        if force.isChecked():
            args.append("--force-update")
        if skip_upd.isChecked():
            args.append("--skip-update")
        self.run_task_requested.emit(
            TaskSpec(
                title="Dedupe",
                cli_args=args,
                locks=("review",),
                affects=("overview", "duplicates", "culling"),
            )
        )

    def open_update_db_dialog(self) -> None:
        if self.project is None:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Update Embeddings DB")
        dlg.resize(480, 180)
        form = QFormLayout(dlg)

        reuse = QLineEdit()
        reuse.setPlaceholderText("Optional path to another embeddings.sqlite (--reuse-from)")
        row = QHBoxLayout()
        row.addWidget(reuse, 1)
        btn = QPushButton("Browse...")
        btn.clicked.connect(
            lambda: reuse.setText(
                QFileDialog.getOpenFileName(dlg, "Select SQLite DB", "", "SQLite (*.sqlite *.db)")[0] or reuse.text()
            )
        )
        row.addWidget(btn)
        form.addRow("Reuse from DB", row)

        force = QCheckBox("Force re-encode all images (--force-update)")
        form.addRow("", force)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        args = ["dedupe", "update-db", str(self.project.directory)]
        if force.isChecked():
            args.append("--force-update")
        if reuse.text().strip():
            args.extend(["--reuse-from", reuse.text().strip()])
        self.run_task_requested.emit(TaskSpec(title="Update Embeddings", cli_args=args, locks=(), affects=("overview", "culling")))

    def open_dedupe_import_dialog(self) -> None:
        if self.project is None:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Dedupe Incoming Folder")
        dlg.resize(520, 290)
        form = QFormLayout(dlg)

        inc = QLineEdit()
        inc_row = QHBoxLayout()
        inc_row.addWidget(inc, 1)
        inc_btn = QPushButton("Browse...")
        inc_btn.clicked.connect(lambda: inc.setText(QFileDialog.getExistingDirectory(dlg, "Incoming Folder") or inc.text()))
        inc_row.addWidget(inc_btn)
        form.addRow("Incoming folder (-i)", inc_row)

        trash = QLineEdit()
        trash.setPlaceholderText("Leave empty to report only")
        tr_row = QHBoxLayout()
        tr_row.addWidget(trash, 1)
        tr_btn = QPushButton("Browse...")
        tr_btn.clicked.connect(lambda: trash.setText(QFileDialog.getExistingDirectory(dlg, "Trash Folder") or trash.text()))
        tr_row.addWidget(tr_btn)
        form.addRow("Trash folder", tr_row)

        th = QDoubleSpinBox()
        th.setRange(0.0, 20.0)
        th.setDecimals(3)
        th.setValue(0.100)
        form.addRow("Threshold (-t)", th)

        pixel = QCheckBox("Confirm with pixel check")
        pixel.setChecked(True)
        dry = QCheckBox("Dry run (-n, move nothing)")
        dry.setChecked(True)
        form.addRow("", pixel)
        form.addRow("", dry)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        if not inc.text().strip() or not Path(inc.text().strip()).is_dir():
            QMessageBox.warning(self, "Dedupe-Import", "Select an existing incoming folder.")
            return
        args = ["dedupe", "import", "-i", inc.text().strip(), str(self.project.directory), "-t", f"{th.value():.4g}"]
        if trash.text().strip():
            args.extend(["--trash-dir", trash.text().strip()])
        if not pixel.isChecked():
            args.append("--no-pixel-check")
        if dry.isChecked():
            args.append("--dry-run")
        self.run_task_requested.emit(TaskSpec(title="Dedupe-Import", cli_args=args, locks=(), affects=("overview",)))

    def open_calibrate_dialog(self) -> None:
        if self.project is None:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Calibrate Threshold")
        dlg.resize(420, 210)
        form = QFormLayout(dlg)

        samples = QSpinBox()
        samples.setRange(10, 5000)
        samples.setValue(200)
        form.addRow("Samples (-s)", samples)

        variants = QLineEdit(",".join(default_variants))
        variants.setToolTip(f"Available: {', '.join(VARIANTS)}")
        form.addRow("Variants", variants)

        skip_upd = QCheckBox("Skip encoding update (--skip-update)")
        skip_upd.setChecked(True)
        form.addRow("", skip_upd)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        args = [
            "dedupe",
            "calibrate",
            str(self.project.directory),
            "-s",
            str(samples.value()),
            "--variants",
            variants.text().strip() or ",".join(default_variants),
        ]
        if skip_upd.isChecked():
            args.append("--skip-update")
        self.run_task_requested.emit(TaskSpec(title="Calibrate Threshold", cli_args=args, locks=(), affects=()))

    def open_tag_update_dialog(self) -> None:
        if self.project is None:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Run Tag Update")
        dlg.resize(380, 170)
        form = QFormLayout(dlg)

        floor = QDoubleSpinBox()
        floor.setRange(0.0, 1.0)
        floor.setDecimals(3)
        floor.setSingleStep(0.01)
        floor.setValue(0.05)
        form.addRow("Score floor", floor)

        force = QCheckBox("Force re-tag / rebind DB (--force-update)")
        form.addRow("", force)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        args = ["tag", "update", str(self.project.directory), "--score-floor", f"{floor.value():.4g}"]
        if force.isChecked():
            args.append("--force-update")
        self.run_task_requested.emit(
            TaskSpec(
                title="Tag Update",
                cli_args=args,
                locks=("tags",),
                affects=("overview", "culling", "tagging", "editor"),
            )
        )

    def open_gc_dialog(self) -> None:
        if self.project is None:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Trash Excluded & GC")
        dlg.resize(450, 260)
        form = QFormLayout(dlg)

        trash_ex = QCheckBox("Move excluded images to project trash/ (--trash-excluded)")
        trash_ex.setChecked(True)
        form.addRow("", trash_ex)

        move_type = QComboBox()
        move_type.addItems(list(MOVE_TYPES))
        form.addRow("Move type", move_type)

        keep_rev = QSpinBox()
        keep_rev.setRange(-1, 1000)
        keep_rev.setValue(-1)
        keep_rev.setSpecialValueText("do not prune")
        form.addRow("Keep revisions", keep_rev)

        older = QLineEdit()
        older.setPlaceholderText("e.g. 30d, 2w (leave empty to skip)")
        form.addRow("Prune older than", older)

        dry = QCheckBox("Dry run first (-n, preview in Logs without modifying files)")
        dry.setChecked(True)
        form.addRow("", dry)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        if not trash_ex.isChecked() and keep_rev.value() < 0 and not older.text().strip():
            QMessageBox.warning(self, "GC", "Select --trash-excluded or a history pruning rule.")
            return
        args = ["project", "gc", str(self.project.directory)]
        if trash_ex.isChecked():
            args.extend(["--trash-excluded", "--move-type", move_type.currentText()])
        if keep_rev.value() >= 0:
            args.extend(["--keep-revisions", str(keep_rev.value())])
        if older.text().strip():
            args.extend(["--older-than", older.text().strip()])
        if dry.isChecked():
            args.append("--dry-run")
        self.run_task_requested.emit(
            TaskSpec(
                title="GC (Dry Run)" if dry.isChecked() else "Trash Excluded & GC",
                cli_args=args,
                locks=("project",),
                affects=("overview", "duplicates", "culling", "editor"),
            )
        )

    def _rollback_selected(self) -> None:
        if self.project is None:
            return
        row = self.history_table.currentRow()
        if row < 0:
            QMessageBox.information(self, "Rollback", "Select an operation in the Recent Operations table first.")
            return
        item = self.history_table.item(row, 0)
        assert item is not None
        op_id = int(item.data(Qt.ItemDataRole.UserRole))
        if QMessageBox.question(self, "Rollback", f"Rollback operation {op_id}?") != QMessageBox.StandardButton.Yes:
            return
        self.run_task_requested.emit(
            TaskSpec(
                title=f"Rollback Op {op_id}",
                cli_args=["project", "rollback", str(self.project.directory), str(op_id)],
                locks=("project",),
                affects=("overview", "duplicates", "culling", "editor"),
            )
        )
