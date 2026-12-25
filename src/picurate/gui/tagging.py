"""Interactive Tagging workspace: live multi-image caption preview for ``picurate tag configure``, plus one-click
``tag update`` and ``tag export``."""

from __future__ import annotations

import random

import numpy as np
from PySide6.QtCore import Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..common.qt import Job
from ..curate.jobs import thumbnail
from ..project.captions import COMBINE_MODES, TAGS, Generated
from ..project.captions import combine as combine_caption
from ..project.captions import settings as load_tag_settings
from ..project.project import Project
from ..tagger.captions import (
    META_MODES,
    RESOLUTION_MODES,
    STYLES,
    Captioner,
    CaptionOptions,
    Vocabulary,
    format_replacements,
    normalize,
    parse_replacements,
    split_tag_list,
)
from ..tagger.tag_db import TagDB, TagDBMismatchError
from .tasks import TaskSpec
from .theme import DANGER, SUCCESS, TEXT_SECONDARY

_DEFAULT_ALWAYS_FIRST = {"anima": "", "sdxl": "1girl,1boy"}


class TaggingWorkspace(QWidget):
    """Interactive Tag Configure with real-time multi-image preview, plus Tag Update and Tag Export."""

    run_task_requested = Signal(object)  # TaskSpec
    config_saved = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.project: Project | None = None
        self.vocab: Vocabulary | None = None
        self.score_floor: float = 0.05
        self._prev_style: str = STYLES[0]
        self._loaded_thresholds: dict[str, tuple[bool, float]] = {}
        self.sample_items: list[tuple[bytes, str, int, int, str | None, np.ndarray]] = []
        self.sample_thumbs: dict[bytes, QPixmap] = {}
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(2)
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(120)
        self._debounce.timeout.connect(self._render_previews)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        # Header strip
        bar = QWidget()
        bar.setObjectName("TaskBar")
        bar_layout = QHBoxLayout(bar)
        bar_layout.setContentsMargins(16, 10, 16, 10)
        self.db_status = QLabel("No tag database loaded")
        bar_layout.addWidget(self.db_status, 1)

        self.update_btn = QPushButton("Run Tag Update...")
        self.update_btn.clicked.connect(self._open_update_dialog)
        self.export_btn = QPushButton("Export Captions...")
        self.export_btn.clicked.connect(self._open_export_dialog)
        self.save_btn = QPushButton("Save Caption Config")
        self.save_btn.setObjectName("Primary")
        self.save_btn.clicked.connect(self._save_config)
        bar_layout.addWidget(self.update_btn)
        bar_layout.addWidget(self.export_btn)
        bar_layout.addWidget(self.save_btn)
        outer.addWidget(bar)

        split = QSplitter()
        outer.addWidget(split, 1)

        # Left: scrollable caption options form
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setMinimumWidth(340)
        left_scroll.setMaximumWidth(460)
        left_body = QWidget()
        left_scroll.setWidget(left_body)
        form = QFormLayout(left_body)
        form.setContentsMargins(16, 14, 16, 16)
        form.setSpacing(8)

        self.style_combo = QComboBox()
        self.style_combo.addItems(list(STYLES))
        self.style_combo.currentTextChanged.connect(self._on_style_changed)
        form.addRow("Caption style", self.style_combo)

        self.combine_combo = QComboBox()
        self.combine_combo.addItems(list(COMBINE_MODES))
        self.combine_combo.currentTextChanged.connect(self._schedule_preview)
        form.addRow("Combine w/ imported", self.combine_combo)

        self.sep_edit = QLineEdit(", ")
        self.sep_edit.textChanged.connect(self._schedule_preview)
        form.addRow("Separator", self.sep_edit)

        self.th_spins: dict[str, QDoubleSpinBox] = {}
        for cat, label, default_val in (
            ("general", "General threshold", 0.17),
            ("character", "Character threshold", 0.27),
            ("copyright", "Copyright threshold", 0.24),
            ("meta", "Meta threshold", 0.17),
            ("artist", "Artist threshold", 0.15),
        ):
            spin = QDoubleSpinBox()
            spin.setRange(0.0, 2.0)
            spin.setDecimals(4)
            spin.setSingleStep(0.01)
            spin.setValue(default_val)
            spin.valueChanged.connect(self._schedule_preview)
            self.th_spins[cat] = spin
            form.addRow(label, spin)

        self.no_artist_check = QCheckBox("Disable artist tags (--no-artist)")
        self.no_artist_check.toggled.connect(self._no_artist_toggled)
        form.addRow("", self.no_artist_check)

        self.override_artist = QLineEdit()
        self.override_artist.setPlaceholderText("Optional comma-separated override artist(s)")
        self.override_artist.textChanged.connect(self._schedule_preview)
        form.addRow("Override artist(s)", self.override_artist)

        self.rating_check = QCheckBox("Emit rating tag")
        self.rating_check.setChecked(True)
        self.rating_check.toggled.connect(self._schedule_preview)
        form.addRow("", self.rating_check)

        self.meta_combo = QComboBox()
        self.meta_combo.addItems(list(META_MODES))
        self.meta_combo.currentTextChanged.connect(self._schedule_preview)
        form.addRow("Meta tags", self.meta_combo)

        self.res_combo = QComboBox()
        self.res_combo.addItems(list(RESOLUTION_MODES))
        self.res_combo.currentTextChanged.connect(self._schedule_preview)
        form.addRow("Resolution tags", self.res_combo)

        self.prefix_edit = QLineEdit()
        self.prefix_edit.setPlaceholderText("e.g. masterpiece, best quality")
        self.prefix_edit.textChanged.connect(self._schedule_preview)
        form.addRow("Prefix tags", self.prefix_edit)

        self.always_first_edit = QLineEdit()
        self.always_first_edit.setPlaceholderText("e.g. 1girl, 1boy (empty = none)")
        self.always_first_edit.textChanged.connect(self._schedule_preview)
        form.addRow("Always first", self.always_first_edit)

        self.undesired_edit = QLineEdit()
        self.undesired_edit.setPlaceholderText("Comma-separated tags to drop")
        self.undesired_edit.textChanged.connect(self._schedule_preview)
        form.addRow("Undesired tags", self.undesired_edit)

        self.replacements_edit = QLineEdit()
        self.replacements_edit.setPlaceholderText("src,dst;src2,dst2 (empty target removes)")
        self.replacements_edit.textChanged.connect(self._schedule_preview)
        form.addRow("Replacements", self.replacements_edit)

        self.validation_label = QLabel("")
        self.validation_label.setWordWrap(True)
        form.addRow("", self.validation_label)

        split.addWidget(left_scroll)

        # Right: live multi-image preview pane
        right = QWidget()
        right_box = QVBoxLayout(right)
        right_box.setContentsMargins(12, 10, 14, 10)
        # Attached before the widgets are added: a widget that is added to a layout without a parent stays owned by
        # Python, and Qt and Python then both delete it when the workspace goes away.
        right_hdr = QHBoxLayout()
        right_box.addLayout(right_hdr)
        lbl = QLabel("Live Caption Preview")
        lbl.setObjectName("SectionTitle")
        right_hdr.addWidget(lbl)
        right_hdr.addStretch(1)
        self.sample_count = QComboBox()
        self.sample_count.addItems(["5 samples", "10 samples", "20 samples"])
        self.sample_count.currentIndexChanged.connect(lambda _: self._load_samples(random_pick=False))
        self.resample_btn = QPushButton("Resample")
        self.resample_btn.clicked.connect(lambda: self._load_samples(random_pick=True))
        right_hdr.addWidget(self.sample_count)
        right_hdr.addWidget(self.resample_btn)

        self.preview_scroll = QScrollArea()
        self.preview_scroll.setWidgetResizable(True)
        self.preview_container = QWidget()
        self.preview_layout = QVBoxLayout(self.preview_container)
        self.preview_layout.setSpacing(10)
        self.preview_layout.addStretch(1)
        self.preview_scroll.setWidget(self.preview_container)
        right_box.addWidget(self.preview_scroll, 1)

        split.addWidget(right)
        split.setSizes([380, 900])

    def set_project(self, project: Project | None) -> None:
        # A sample job reads the project of this workspace on a pool thread, and the caller closes that project next:
        # no job may still run when the project is replaced.
        self.pool.waitForDone()
        self.project = project
        self.refresh()

    def refresh(self) -> None:
        self.vocab = None
        self.sample_items = []
        self.sample_thumbs = {}
        if self.project is None:
            self.db_status.setText("No project open")
            self.save_btn.setEnabled(False)
            return

        path = self.project.directory / TAGS
        if not path.exists():
            self.db_status.setText("No tags.sqlite yet. Click 'Run Tag Update...' to score images.")
            self.save_btn.setEnabled(False)
            self._clear_previews("Run Tag Update to populate tag scores and preview captions live.")
            return

        try:
            with TagDB(str(path), readonly=True) as store:
                self.vocab = store.vocabulary()
                self.score_floor = store.score_floor or 0.05
                opts, combine = load_tag_settings(store)
                model_id = store.get_meta("model_id") or "?"
                dtype = store.get_meta("dtype") or "?"
                n_rows = len(store)
        except (TagDBMismatchError, RuntimeError, ValueError) as exc:
            self.db_status.setText(f"Tag DB error: {exc}")
            self.save_btn.setEnabled(False)
            self._clear_previews(str(exc))
            return

        self.db_status.setText(f"tags.sqlite: {n_rows:,} tagged images · {model_id} ({dtype}) · floor={self.score_floor:g}")
        self.save_btn.setEnabled(True)
        self._apply_options_to_ui(opts, combine)
        self._load_samples(random_pick=False)

    def _apply_options_to_ui(self, opts: CaptionOptions, combine: str) -> None:
        widgets = [
            self.style_combo,
            self.combine_combo,
            self.sep_edit,
            self.no_artist_check,
            self.override_artist,
            self.rating_check,
            self.meta_combo,
            self.res_combo,
            self.prefix_edit,
            self.always_first_edit,
            self.undesired_edit,
            self.replacements_edit,
            *self.th_spins.values(),
        ]
        for w in widgets:
            w.blockSignals(True)
        try:
            self.style_combo.setCurrentText(opts.style)
            self._prev_style = opts.style
            self.combine_combo.setCurrentText(combine)
            self.sep_edit.setText(opts.separator)
            defaults = self.vocab.thresholds if self.vocab else {}
            self._loaded_thresholds = {}
            for cat, spin in self.th_spins.items():
                explicit = cat in opts.thresholds
                val = float(opts.thresholds[cat] if explicit else defaults.get(cat, 0.35))
                spin.setValue(val)
                self._loaded_thresholds[cat] = (explicit, val)
            artist_th = opts.thresholds.get("artist", defaults.get("artist", 0.15))
            self.no_artist_check.setChecked(artist_th > 1.0)
            self.th_spins["artist"].setEnabled(not self.no_artist_check.isChecked())
            self.override_artist.setText(", ".join(opts.override_artists or []))
            self.rating_check.setChecked(opts.rating)
            self.meta_combo.setCurrentText(opts.meta)
            self.res_combo.setCurrentText(opts.resolution)
            self.prefix_edit.setText(", ".join(opts.prefix))
            self.always_first_edit.setText(", ".join(opts.always_first))
            self.undesired_edit.setText(", ".join(sorted(opts.undesired)))
            self.replacements_edit.setText(format_replacements(opts.replacements))
        finally:
            for w in widgets:
                w.blockSignals(False)

    def _on_style_changed(self, style: str) -> None:
        prev_default = ", ".join(split_tag_list(_DEFAULT_ALWAYS_FIRST.get(self._prev_style, "")))
        cur_norm = ", ".join(split_tag_list(self.always_first_edit.text()))
        if cur_norm == prev_default:
            self.always_first_edit.blockSignals(True)
            self.always_first_edit.setText(", ".join(split_tag_list(_DEFAULT_ALWAYS_FIRST.get(style, ""))))
            self.always_first_edit.blockSignals(False)
        self._prev_style = style
        self._schedule_preview()

    def _no_artist_toggled(self, checked: bool) -> None:
        self.th_spins["artist"].setEnabled(not checked)
        self._schedule_preview()

    def _build_options(self) -> tuple[CaptionOptions, str]:
        style = self.style_combo.currentText()
        thresholds: dict[str, float] = {}
        for cat, spin in self.th_spins.items():
            ui_val = spin.value()
            loaded = self._loaded_thresholds.get(cat)
            if loaded is not None:
                was_explicit, orig_val = loaded
                if abs(ui_val - round(orig_val, 4)) < 1e-9:
                    if was_explicit:
                        thresholds[cat] = orig_val
                    continue
            thresholds[cat] = ui_val
        if self.no_artist_check.isChecked():
            thresholds["artist"] = 2.0
        raw_override = split_tag_list(self.override_artist.text())
        override_artists = [normalize(a.lstrip("@")) for a in raw_override] if raw_override else None
        always_first = split_tag_list(self.always_first_edit.text())
        replacements = parse_replacements(self.replacements_edit.text().strip())
        opts = CaptionOptions(
            style=style,
            thresholds=thresholds,
            rating=self.rating_check.isChecked(),
            meta=self.meta_combo.currentText(),
            resolution=self.res_combo.currentText(),
            prefix=split_tag_list(self.prefix_edit.text()),
            always_first=always_first,
            override_artists=override_artists or None,
            undesired=frozenset(normalize(t) for t in split_tag_list(self.undesired_edit.text())),
            replacements=replacements,
            separator=self.sep_edit.text(),
        )
        return opts, self.combine_combo.currentText()

    def _load_samples(self, *, random_pick: bool) -> None:
        if self.project is None or self.vocab is None:
            return
        count = int(self.sample_count.currentText().split()[0])
        project = self.project
        n_tags = len(self.vocab.tags)
        tag_path = project.directory / TAGS

        def load(_signals):
            with TagDB(str(tag_path), readonly=True) as store:
                tagged = list(store.load_index())
                active = [
                    st["item_id"]
                    for st in project.states(captions=False)
                    if not st["excluded"] and not project.items[st["item_id"]]["missing"]
                ]
                pool_ids = [i for i in active if i in set(tagged)]
                if random_pick and len(pool_ids) > count:
                    chosen = random.sample(pool_ids, count)
                else:
                    chosen = pool_ids[:count]
                samples = []
                thumbs = {}
                for rec, probs in store.scores(chosen, n_tags):
                    item = rec.id
                    src = str(project.original_path(item))
                    imp_cap = project.items[item]["caption"]
                    samples.append((item, src, int(rec.width), int(rec.height), imp_cap, probs))
                    img = thumbnail(src, (112, 112))
                    if img is not None:
                        thumbs[item] = img
                return project, samples, thumbs

        self.pool.start(Job(load).connect(self._samples_loaded, lambda err: self._clear_previews(err)))

    def _samples_loaded(self, res) -> None:
        project, samples, thumbs = res
        if project is not self.project:
            return  # the samples of a project that was closed in the meantime
        self.sample_items = samples
        self.sample_thumbs = {k: QPixmap.fromImage(v) for k, v in thumbs.items()}
        self._render_previews()

    def _schedule_preview(self) -> None:
        self._debounce.start()

    def _clear_previews(self, message: str) -> None:
        while self.preview_layout.count():
            child = self.preview_layout.takeAt(0)
            if child.widget() is not None:
                child.widget().deleteLater()
        lbl = QLabel(message)
        lbl.setObjectName("Muted")
        lbl.setMargin(16)
        self.preview_layout.addWidget(lbl)
        self.preview_layout.addStretch(1)

    def _render_previews(self) -> None:
        if self.vocab is None:
            return
        try:
            opts, combine = self._build_options()
        except ValueError as exc:
            self.validation_label.setStyleSheet(f"color: {DANGER};")
            self.validation_label.setText(str(exc))
            return

        captioner = Captioner(self.vocab, opts)
        too_low = {c: t for c, t in captioner.thresholds.items() if t < self.score_floor}
        if too_low:
            self.validation_label.setStyleSheet(f"color: {DANGER};")
            self.validation_label.setText(
                f"Thresholds below DB score floor ({self.score_floor:g}): " + ", ".join(f"{c} {t:g}" for c, t in too_low.items())
            )
        else:
            self.validation_label.setStyleSheet(f"color: {TEXT_SECONDARY};")
            self.validation_label.setText("Live preview updated")

        if not self.sample_items:
            self._clear_previews("No tagged active images to preview.")
            return

        while self.preview_layout.count():
            child = self.preview_layout.takeAt(0)
            if child.widget() is not None:
                child.widget().deleteLater()

        for item, path, w, h, imported, probs in self.sample_items:
            cap = captioner.caption(probs, w, h)
            final_text, _source = combine_caption(imported, Generated(cap.entries, 0.0), combine, opts.separator)
            card = QFrame()
            card.setObjectName("Card")
            row = QHBoxLayout(card)
            row.setContentsMargins(10, 10, 10, 10)
            row.setSpacing(12)

            thumb_lbl = QLabel()
            thumb_lbl.setFixedSize(112, 112)
            thumb_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pm = self.sample_thumbs.get(item)
            if pm is not None and not pm.isNull():
                thumb_lbl.setPixmap(
                    pm.scaled(112, 112, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                )
            row.addWidget(thumb_lbl)

            text_col = QVBoxLayout()
            hdr = QLabel(f"{path}  ({w}x{h})")
            hdr.setObjectName("Muted")
            hdr.setWordWrap(True)
            cap_lbl = QLabel(final_text or "<empty caption>")
            cap_lbl.setWordWrap(True)
            cap_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            text_col.addWidget(hdr)
            text_col.addWidget(cap_lbl, 1)
            row.addLayout(text_col, 1)
            self.preview_layout.addWidget(card)

        self.preview_layout.addStretch(1)

    def _save_config(self) -> None:
        if self.project is None or self.vocab is None:
            return
        try:
            opts, combine = self._build_options()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Options", str(exc))
            return
        captioner = Captioner(self.vocab, opts)
        too_low = {c: t for c, t in captioner.thresholds.items() if t < self.score_floor}
        if too_low:
            QMessageBox.warning(
                self,
                "Below Score Floor",
                f"Thresholds below tags.sqlite floor ({self.score_floor:g}) are refused: "
                + ", ".join(f"{c} {t:g}" for c, t in too_low.items()),
            )
            return
        path = self.project.directory / TAGS
        try:
            self.project.lock("tags")
        except ValueError as exc:
            QMessageBox.warning(self, "Locked", str(exc))
            return
        try:
            with TagDB(str(path)) as store:
                store.set_caption_options({"options": opts.to_json(), "combine": combine})
        except TagDBMismatchError as exc:
            QMessageBox.warning(self, "Tag Database", str(exc))
            return
        finally:
            self.project.unlock("tags")
        self.validation_label.setStyleSheet(f"color: {SUCCESS};")
        self.validation_label.setText("Saved caption configuration to tags.sqlite.")
        self.config_saved.emit()

    def _open_update_dialog(self) -> None:
        if self.project is None:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Run Tag Update")
        form = QFormLayout(dlg)
        floor = QDoubleSpinBox()
        floor.setRange(0.0, 1.0)
        floor.setDecimals(3)
        floor.setSingleStep(0.01)
        floor.setValue(self.score_floor)
        form.addRow("Score floor", floor)
        force = QCheckBox("Force re-tag all images (--force-update)")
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

    def _open_export_dialog(self) -> None:
        if self.project is None:
            return
        dlg = QDialog(self)
        dlg.setWindowTitle("Export Captions")
        dlg.resize(480, 210)
        form = QFormLayout(dlg)

        out = QLineEdit()
        out.setPlaceholderText("Leave empty to write .txt next to images, or pick .json/.jsonl")
        row = QHBoxLayout()
        row.addWidget(out, 1)
        browse = QPushButton("Browse...")
        browse.clicked.connect(
            lambda: out.setText(QFileDialog.getSaveFileName(dlg, "Export JSON/JSONL", "", "JSON (*.json *.jsonl)")[0] or out.text())
        )
        row.addWidget(browse)
        form.addRow("Single output file", row)

        dry = QCheckBox("Dry run (-n, preview in Logs)")
        dry.setChecked(True)
        force = QCheckBox("Overwrite files edited outside the project (--force)")
        form.addRow("", dry)
        form.addRow("", force)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        form.addRow(btns)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        args = ["tag", "export", str(self.project.directory)]
        if out.text().strip():
            args.extend(["-o", out.text().strip()])
        if dry.isChecked():
            args.append("--dry-run")
        if force.isChecked():
            args.append("--force")
        self.run_task_requested.emit(TaskSpec(title="Export Captions", cli_args=args, locks=("tags",), affects=()))
