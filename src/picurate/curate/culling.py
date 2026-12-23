"""Browser-first Culling workspace: fast visual browsing, multi-criteria filtering (Text / Tag / Example with AND / OR
/ NOT and a live score-distribution histogram), metadata filters (folder, status, format, resolution, aspect),
zoomable contact sheet, and instant left-hand triage (Z/X navigation, R/Del exclude, K force keep, U clear, Ctrl+Z
multi-step undo).
"""

from __future__ import annotations

import logging
import os
import sqlite3
from dataclasses import dataclass, field

import humanize
import numpy as np
from PySide6.QtCore import QAbstractListModel, QEvent, QModelIndex, QRect, QSize, Qt, QThreadPool, Signal
from PySide6.QtGui import QAction, QColor, QKeySequence, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QCompleter,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSplitter,
    QStyle,
    QStyledItemDelegate,
    QTextBrowser,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..common.native_client import (
    ENV_NATIVE_ENDPOINT,
    ENV_NATIVE_MODEL_DIR,
    SIGLIP_API_MODEL,
)
from ..common.native_client import SIGLIP_IMAGE_TOWER as IMAGE_TOWER
from ..common.native_client import NativeDaemonClient, base_tower_name, is_native_model_id
from ..dedupe.db_store import ModelMismatchError
from ..project.captions import TAGS
from ..project.project import EMBEDDINGS, Project
from ..tagger.tag_db import TagDB, TagDBMismatchError
from .canvas import ImageView
from .jobs import LRU, Job, load_image, qimage, thumbnail
from .models import ElidedLabel
from .scores import EmbeddingIndex

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLDS = {"image": 0.90, "text": 0.12}
SLIDER_RANGES = {"image": (0.5, 1.0), "text": (-0.05, 0.30), "tag": (0.0, 1.0)}
BADGES = {"trash": ("T", "#7c828d"), "human": ("H", "#d9534f"), "dedupe": ("D", "#e0a23b"), "keep": ("K", "#3fb975")}
MANUAL_REASON = "culling: picked by hand"

STATUS_FILTERS = (
    ("Active only", "active"),
    ("All images", "all"),
    ("Excluded (any)", "excluded"),
    ("Human excluded", "human"),
    ("Force kept", "keep"),
    ("Duplicate excluded", "dedupe"),
    ("In trash", "trash"),
)
FORMAT_FILTERS = ("Any fmt", "PNG", "JPEG", "WEBP", "BMP")
SIZE_FILTERS = (
    ("Any size", "any"),
    ("Long side >= 1600px", "ge1600"),
    ("Long side >= 1024px", "ge1024"),
    ("Long side < 800px", "lt800"),
    ("Portrait (H > W)", "portrait"),
    ("Landscape (W > H)", "landscape"),
    ("Square", "square"),
)


@dataclass(eq=False)
class Criterion:
    """One example image, text query, or tag condition. Supports optional ``negated`` (NOT)."""

    kind: str  # "image", "text", "tag"
    label: str
    threshold: float
    vector: np.ndarray | None = None
    tag: int | None = None
    floor: float = 0.0
    scores: np.ndarray | None = field(default=None, repr=False)
    enabled: bool = True
    negated: bool = False

    def describe(self) -> str:
        prefix = "NOT " if self.negated else ""
        if self.kind == "text":
            return f'{prefix}text "{self.label}" >= {self.threshold:.3f}'
        if self.kind == "image":
            return f"{prefix}like {self.label} >= {self.threshold:.3f}"
        return f"{prefix}tag {self.label} >= {self.threshold:.2f}"

    def matches(self) -> np.ndarray:
        assert self.scores is not None
        with np.errstate(invalid="ignore"):
            raw = self.scores >= self.threshold
            if self.negated:
                return (~raw) & ~np.isnan(self.scores)
            return raw


class QueryEncoders:
    """Encodes query texts and external example images on demand (PyTorch, in-process native mmap, or daemon)."""

    def __init__(
        self,
        model_id: str,
        *,
        native_model_dir: str | None = None,
        native_isa: str = "auto",
        native_endpoint: str | None = None,
    ):
        if native_model_dir and native_endpoint:
            raise ValueError("Specify only one of native_model_dir or native_endpoint")
        self.model_id = model_id
        self.native_model_dir = native_model_dir
        self.native_isa = native_isa
        self.native_endpoint = native_endpoint
        self.text = None
        self.image = None
        self._native: NativeDaemonClient | None = None
        self._local_native = None

    @property
    def device(self) -> str:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    def _client(self) -> NativeDaemonClient:
        assert self.native_endpoint is not None
        if self._native is None:
            self._native = NativeDaemonClient(self.native_endpoint)
        return self._native

    def _local_encoder(self, *, require_image: bool):
        if self._local_native is None:
            assert self.native_model_dir is not None
            import picurate_native

            _, _, seq_str = self.model_id.partition("@")
            seq_len = int(seq_str) if seq_str else 1024
            engine = picurate_native.NativeSiglip2(self.native_model_dir, seq_len=seq_len, ram=False, isa=self.native_isa)
            if is_native_model_id(self.model_id):
                if engine.model_id != self.model_id:
                    raise ModelMismatchError(
                        f"The native model directory identifies as {engine.model_id}, the database as {self.model_id}"
                    )
            elif base_tower_name(self.model_id) != IMAGE_TOWER:
                raise ModelMismatchError(f"The native model directory serves {IMAGE_TOWER}, the database uses {self.model_id}")
            self._local_native = engine
        if require_image and not self._local_native.image_supported:
            raise ModelMismatchError(
                f"Native model directory {self.native_model_dir} is text-only; external example images need full SigLIP2 weights"
            )
        return self._local_native

    def encode_text(self, text: str) -> np.ndarray:
        if self.native_model_dir:
            return self._local_encoder(require_image=False).encode_texts([text], normalize=False)[0]
        if self.native_endpoint:
            return self._client().encode_texts([text], model=SIGLIP_API_MODEL, normalize=False)[0]
        if self.text is None:
            import torch

            from ..common.siglip_text import load_text_encoder

            cuda = self.device == "cuda"
            self.text = load_text_encoder(device=self.device, dtype=torch.float16 if cuda else torch.float32)
        return self.text.encode([text])[0].numpy()

    def encode_image(self, path: str) -> np.ndarray:
        if self.native_model_dir:
            engine = self._local_encoder(require_image=True)
            rgb = load_image(path).convert("RGB")
            return engine.encode_rgb_images([(rgb.width, rgb.height, rgb.tobytes())], normalize=False)[0]
        if self.native_endpoint:
            if self.image is None:
                from ..dedupe.encoder import NativeImageEncoder

                _, _, seq_str = self.model_id.partition("@")
                kwargs = {"seq_len": int(seq_str)} if seq_str else {}
                encoder = NativeImageEncoder(self.native_endpoint, **kwargs)
                if is_native_model_id(self.model_id):
                    if encoder.model_id != self.model_id:
                        encoder.close()
                        raise ModelMismatchError(
                            f"The native daemon identifies as {encoder.model_id}, the database as {self.model_id}"
                        )
                elif base_tower_name(self.model_id) != IMAGE_TOWER:
                    encoder.close()
                    raise ModelMismatchError(f"The native daemon serves {IMAGE_TOWER}, the database uses {self.model_id}")
                self.image = encoder
            return self.image.encode_pil_images([load_image(path)])[0]

        if is_native_model_id(self.model_id):
            raise ModelMismatchError(
                f"Database {self.model_id} was encoded with picurate-cpu; configure --native-model-dir "
                f"(or {ENV_NATIVE_MODEL_DIR}) or --native-endpoint (or {ENV_NATIVE_ENDPOINT}) "
                "to encode external example images with the matching native backend"
            )
        if self.image is None:
            from ..dedupe.encoder import CLIPImageEncoder

            name, _, seq_len = self.model_id.partition("@")
            kwargs = {"seq_len": int(seq_len)} if seq_len else {}
            encoder = CLIPImageEncoder(name, self.device, **kwargs)
            if encoder.model_id != self.model_id:
                raise ModelMismatchError(f"The encoder identifies as {encoder.model_id}, the database as {self.model_id}")
            self.image = encoder
        return self.image.encode_pil_images([load_image(path)])[0]

    def close(self) -> None:
        if self.image is not None:
            self.image.close()
            self.image = None
        if self._native is not None:
            self._native.close()
            self._native = None
        self._local_native = None


class ScoreHistogramWidget(QWidget):
    """Interactive 64-bin score distribution histogram with a draggable vertical threshold marker."""

    threshold_dragged = Signal(float)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedHeight(78)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self._counts = np.zeros(64, dtype=np.float32)
        self._low = 0.0
        self._high = 1.0
        self._threshold = 0.5
        self._negated = False
        self._has_data = False
        self._dragging = False

    def set_data(self, scores: np.ndarray | None, low: float, high: float, threshold: float, negated: bool) -> None:
        self._low = low
        self._high = high
        self._threshold = threshold
        self._negated = negated
        if scores is None:
            self._has_data = False
            self._counts = np.zeros(64, dtype=np.float32)
        else:
            valid = scores[~np.isnan(scores)]
            if valid.size == 0:
                self._has_data = False
                self._counts = np.zeros(64, dtype=np.float32)
            else:
                hist, _ = np.histogram(valid, bins=64, range=(low, high))
                # Log-compress tall bars slightly so small tail peaks stay visible!
                self._counts = np.log1p(hist.astype(np.float32))
                self._has_data = True
        self.update()

    def set_threshold(self, threshold: float, negated: bool) -> None:
        self._threshold = threshold
        self._negated = negated
        self.update()

    def _x_to_val(self, x: float) -> float:
        pad = 6.0
        span = max(1.0, self.width() - 2 * pad)
        frac = min(1.0, max(0.0, (x - pad) / span))
        return self._low + frac * (self._high - self._low)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self._has_data and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self.threshold_dragged.emit(self._x_to_val(event.position().x()))
            event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._dragging and self._has_data:
            self.threshold_dragged.emit(self._x_to_val(event.position().x()))
            event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._dragging = False

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(1, 1, -1, -1)
        p.setPen(QPen(QColor("#343942"), 1))
        p.setBrush(QColor("#16171a"))
        p.drawRoundedRect(rect, 5, 5)

        if not self._has_data:
            p.setPen(QColor("#707784"))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, "Select a criterion to see score distribution")
            p.end()
            return

        pad_x = 6
        pad_top = 8
        pad_bot = 16
        w = max(1, self.width() - 2 * pad_x)
        h = max(1, self.height() - pad_top - pad_bot)
        peak = float(self._counts.max()) or 1.0
        nbins = len(self._counts)
        bw = w / nbins
        th_frac = min(1.0, max(0.0, (self._threshold - self._low) / max(1e-9, self._high - self._low)))

        for idx, val in enumerate(self._counts):
            if val <= 0:
                continue
            bin_center = self._low + ((idx + 0.5) / nbins) * (self._high - self._low)
            matched = (bin_center < self._threshold) if self._negated else (bin_center >= self._threshold)
            color = QColor("#4c8dff") if matched else QColor("#3d434f")
            bar_h = max(2.0, (val / peak) * h)
            x = pad_x + idx * bw
            p.fillRect(QRect(int(x), int(pad_top + h - bar_h), max(1, int(bw)), int(bar_h)), color)

        # Threshold marker line
        tx = int(pad_x + th_frac * w)
        p.setPen(QPen(QColor("#e05252"), 2))
        p.drawLine(tx, pad_top - 2, tx, pad_top + h + 2)

        # Min / Max axis ticks
        p.setPen(QColor("#808794"))
        font = p.font()
        font.setPointSize(8)
        p.setFont(font)
        p.drawText(QRect(pad_x, self.height() - pad_bot, 60, pad_bot), Qt.AlignmentFlag.AlignLeft, f"{self._low:.2f}")
        p.drawText(
            QRect(self.width() - pad_x - 60, self.height() - pad_bot, 60, pad_bot),
            Qt.AlignmentFlag.AlignRight,
            f"{self._high:.2f}",
        )
        p.end()


class GridModel(QAbstractListModel):
    """Virtual contact-sheet model over filtered/sorted item indices."""

    def __init__(self, tab: CullingTab):
        super().__init__()
        self.tab = tab
        self.order = np.empty(0, dtype=np.int64)

    def set_order(self, order: np.ndarray) -> None:
        self.beginResetModel()
        self.order = order
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:  # noqa: N802  # type: ignore[override]
        return 0 if parent.isValid() else len(self.order)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):  # type: ignore[override]
        if role == Qt.ItemDataRole.SizeHintRole:
            return self.tab.cell_size()
        if role == Qt.ItemDataRole.UserRole and index.isValid():
            return int(self.order[index.row()])
        if role == Qt.ItemDataRole.ToolTipRole and index.isValid():
            return self.tab.tooltip(int(self.order[index.row()]))
        return None


class GridDelegate(QStyledItemDelegate):
    def __init__(self, tab: CullingTab):
        super().__init__()
        self.tab = tab

    def sizeHint(self, option, index) -> QSize:  # noqa: N802
        return self.tab.cell_size()

    def paint(self, painter: QPainter, option, index) -> None:  # noqa: N802
        tab = self.tab
        i = index.data(Qt.ItemDataRole.UserRole)
        t = tab.thumb_size
        rect = option.rect.adjusted(3, 3, -3, -3)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Card surface
        bg = QColor("#2a3548") if selected else QColor("#23262b")
        border = QColor("#4c8dff") if selected else QColor("#2e323b")
        painter.setPen(QPen(border, 2 if selected else 1))
        painter.setBrush(bg)
        painter.drawRoundedRect(rect, 6, 6)

        box = QRect(rect.left() + 5, rect.top() + 5, t, t)
        pixmap = tab.thumbs.get(i)
        if pixmap is None:
            tab.request_thumbnail(i)
            painter.fillRect(box, QColor("#18191c"))
        elif not pixmap.isNull():
            size = pixmap.size().scaled(box.size(), Qt.AspectRatioMode.KeepAspectRatio)
            target = QRect(0, 0, size.width(), size.height())
            target.moveCenter(box.center())
            painter.drawPixmap(target, pixmap)

        # Dim excluded images subtly so active vs excluded stands out immediately
        if tab.excluded[i]:
            painter.fillRect(box, QColor(15, 16, 20, 125))

        # Status badge (top-right corner)
        badge = tab.badge(i)
        if badge is not None:
            letter, colour = BADGES[badge]
            font = painter.font()
            font.setBold(True)
            font.setPointSize(9)
            painter.setFont(font)
            r = QRect(box.right() - 22, box.top() + 3, 20, 20)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(colour))
            painter.drawRoundedRect(r, 4, 4)
            painter.setPen(QColor("#ffffff"))
            painter.drawText(r, Qt.AlignmentFlag.AlignCenter, letter)

        # Caption line below thumbnail: score (if sorted by criterion) + basename
        label_rect = QRect(rect.left() + 5, box.bottom() + 3, rect.width() - 10, rect.bottom() - box.bottom() - 5)
        score = tab.score_text(i)
        name = os.path.basename(tab.items_path(i))
        caption = f"{score}  {name}" if score else name
        font = painter.font()
        font.setBold(False)
        font.setPointSize(9)
        painter.setFont(font)
        painter.setPen(QColor("#cfd5e0") if not tab.excluded[i] else QColor("#828894"))
        elided = painter.fontMetrics().elidedText(caption, Qt.TextElideMode.ElideMiddle, label_rect.width())
        painter.drawText(label_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided)
        painter.restore()


class _ZoomableGridView(QListView):
    """QListView supporting Ctrl+Wheel thumbnail zooming."""

    zoom_delta = Signal(int)

    def wheelEvent(self, event) -> None:  # noqa: N802
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            delta = 16 if event.angleDelta().y() > 0 else -16
            self.zoom_delta.emit(delta)
            event.accept()
            return
        super().wheelEvent(event)


class CullingTab(QWidget):
    """Browser-first Culling workspace with instant left-hand triage, multi-step undo, metadata filters, NOT criteria,
    and score distribution histogram."""

    edit_image_requested = Signal(bytes)  # item_id -> jump to Editor

    def __init__(
        self,
        project: Project,
        *,
        native_model_dir: str | None = None,
        native_isa: str = "auto",
        native_endpoint: str | None = None,
    ):
        super().__init__()
        self.project = project
        self.native_model_dir = native_model_dir
        self.native_isa = native_isa
        self.native_endpoint = native_endpoint

        self.loaded = False
        self.loading = False
        self.items: list[bytes] = []
        self.position: dict[bytes, int] = {}
        self.paths_lower: list[str] = []
        self.item_dims: list[tuple[int, int, str]] = []  # (width, height, format) from embeddings/tags DB
        self.index: EmbeddingIndex | None = None
        self.encoders: QueryEncoders | None = None
        self.criteria: list[Criterion] = []
        self.tag_ids: dict[str, int] = {}
        self.tag_names: list[str] = []
        self.tag_thresholds: list[float] = []
        self.tag_floor = 0.0
        self.tagged = np.zeros(0, dtype=bool)
        self._set_size(0)
        self.sorted = np.empty(0, dtype=np.int64)
        self.sort_key: Criterion | None = None
        self.undo_stack: list[int] = []
        self.thumb_size = 176
        self._expanded_preview = False

        self.thumbs: LRU = LRU(2500)
        self.thumb_jobs: dict[int, Job] = {}
        self.preview_job: Job | None = None
        self.tags_job: Job | None = None

        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(4)
        self.compute_pool = QThreadPool(self)
        self.compute_pool.setMaxThreadCount(1)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_top_bar())

        self.splitter = QSplitter()
        root.addWidget(self.splitter, 1)
        self.criteria_panel = self._build_criteria_panel()
        self.grid_panel = self._build_grid_panel()
        self.preview_panel = self._build_preview_panel()
        self.splitter.addWidget(self.criteria_panel)
        self.splitter.addWidget(self.grid_panel)
        self.splitter.addWidget(self.preview_panel)
        self.splitter.setSizes([320, 880, 400])

        status = QHBoxLayout()
        status.setContentsMargins(10, 4, 10, 5)
        self.counts_label = QLabel()
        self.message_label = ElidedLabel()
        status.addWidget(self.counts_label)
        status.addSpacing(14)
        status.addWidget(self.message_label, 1)
        root.addLayout(status)

        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

        self._criterion_selected(-1)
        self.setEnabled(False)
        self.message("Not loaded yet")

    def cell_size(self) -> QSize:
        return QSize(self.thumb_size + 16, self.thumb_size + 32)

    def _set_size(self, n: int) -> None:
        self.match = np.ones(n, dtype=bool)
        self.excluded_by: list[dict | None] = [None] * n
        self.excluded = np.zeros(n, dtype=bool)
        self.decided = np.zeros(n, dtype=bool)
        self.kept = np.zeros(n, dtype=bool)
        self.trashed = np.zeros(n, dtype=bool)
        self.missing = np.zeros(n, dtype=bool)

    # -- UI construction ---------------------------------------------------------------------------------------------

    def _build_top_bar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("TaskBar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(10, 6, 10, 6)
        row.setSpacing(8)

        self.toggle_left_btn = QPushButton("Filters")
        self.toggle_left_btn.setCheckable(True)
        self.toggle_left_btn.setChecked(True)
        self.toggle_left_btn.toggled.connect(self.criteria_panel_set_visible)
        row.addWidget(self.toggle_left_btn)

        self.status_combo = QComboBox()
        for label, key in STATUS_FILTERS:
            self.status_combo.addItem(label, key)
        self.status_combo.currentIndexChanged.connect(lambda _: self.refresh_view(force=True))
        row.addWidget(self.status_combo)

        self.path_filter = QLineEdit()
        self.path_filter.setPlaceholderText("Filter folder / filename...")
        self.path_filter.setClearButtonEnabled(True)
        self.path_filter.setMinimumWidth(160)
        self.path_filter.textChanged.connect(lambda _: self.refresh_view(force=True))
        row.addWidget(self.path_filter, 1)

        self.format_combo = QComboBox()
        self.format_combo.addItems(list(FORMAT_FILTERS))
        self.format_combo.currentIndexChanged.connect(lambda _: self.refresh_view(force=True))
        row.addWidget(self.format_combo)

        self.size_combo = QComboBox()
        for label, key in SIZE_FILTERS:
            self.size_combo.addItem(label, key)
        self.size_combo.currentIndexChanged.connect(lambda _: self.refresh_view(force=True))
        row.addWidget(self.size_combo)

        row.addWidget(QLabel("Zoom"))
        self.zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.zoom_slider.setRange(96, 300)
        self.zoom_slider.setValue(self.thumb_size)
        self.zoom_slider.setFixedWidth(95)
        self.zoom_slider.valueChanged.connect(self._set_thumb_size)
        row.addWidget(self.zoom_slider)

        self.toggle_right_btn = QPushButton("Preview")
        self.toggle_right_btn.setCheckable(True)
        self.toggle_right_btn.setChecked(True)
        self.toggle_right_btn.toggled.connect(self.preview_panel_set_visible)
        row.addWidget(self.toggle_right_btn)

        help_btn = QPushButton("?")
        help_btn.setObjectName("Ghost")
        help_btn.setFixedWidth(28)
        help_btn.setToolTip("Keyboard shortcuts (F1)")
        help_btn.clicked.connect(self.show_help)
        row.addWidget(help_btn)
        return bar

    def criteria_panel_set_visible(self, visible: bool) -> None:
        self.criteria_panel.setVisible(visible)

    def preview_panel_set_visible(self, visible: bool) -> None:
        self.preview_panel.setVisible(visible)
        if not visible:
            self._expanded_preview = False
            self.grid_panel.setVisible(True)

    def _build_criteria_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(260)
        box = QVBoxLayout(panel)
        box.setContentsMargins(10, 10, 8, 8)
        box.setSpacing(8)

        hdr = QLabel("Search & Score Criteria")
        hdr.setObjectName("SectionTitle")
        box.addWidget(hdr)

        add_row = QHBoxLayout()
        add_row.setSpacing(6)
        self.kind = QComboBox()
        self.kind.addItems(["Text", "Tag"])
        self.kind.setFixedWidth(72)
        self.kind.currentTextChanged.connect(self._kind_changed)
        self.query = QLineEdit()
        self.query.setPlaceholderText("Text query (Enter to score, F to focus)")
        self.query.returnPressed.connect(self.add_query)
        self.completer = QCompleter([])
        self.completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.completer.setFilterMode(Qt.MatchFlag.MatchContains)
        add_btn = QPushButton("Add")
        add_btn.clicked.connect(self.add_query)
        add_row.addWidget(self.kind)
        add_row.addWidget(self.query, 1)
        add_row.addWidget(add_btn)
        box.addLayout(add_row)

        ex_row = QHBoxLayout()
        ex_row.setSpacing(6)
        self.example_button = QPushButton("Current Image (E)")
        self.example_button.clicked.connect(self.add_current_example)
        self.file_button = QPushButton("Example Files...")
        self.file_button.clicked.connect(self.add_example_files)
        ex_row.addWidget(self.example_button, 1)
        ex_row.addWidget(self.file_button, 1)
        box.addLayout(ex_row)

        self.criteria_list = QListWidget()
        self.criteria_list.currentRowChanged.connect(self._criterion_selected)
        self.criteria_list.itemChanged.connect(self._criterion_toggled)
        box.addWidget(self.criteria_list, 1)

        crit_btns = QHBoxLayout()
        crit_btns.setSpacing(6)
        self.not_btn = QPushButton("Invert (NOT)")
        self.not_btn.setCheckable(True)
        self.not_btn.clicked.connect(self._toggle_not)
        rm_btn = QPushButton("Remove")
        rm_btn.clicked.connect(self.remove_criterion)
        clr_btn = QPushButton("Clear")
        clr_btn.clicked.connect(self.clear)
        crit_btns.addWidget(self.not_btn)
        crit_btns.addWidget(rm_btn)
        crit_btns.addWidget(clr_btn)
        box.addLayout(crit_btns)

        # Live score histogram + draggable threshold
        self.histogram = ScoreHistogramWidget()
        self.histogram.threshold_dragged.connect(self._histogram_threshold)
        box.addWidget(self.histogram)

        th_row = QHBoxLayout()
        th_row.setSpacing(6)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.valueChanged.connect(self._slider_moved)
        self.spin = QDoubleSpinBox()
        self.spin.setDecimals(3)
        self.spin.setSingleStep(0.005)
        self.spin.setRange(-1.0, 1.0)
        self.spin.valueChanged.connect(self._threshold_changed)
        self.align_btn = QPushButton("T")
        self.align_btn.setFixedWidth(30)
        self.align_btn.setToolTip("Set threshold to current image's score (T)")
        self.align_btn.clicked.connect(self.threshold_at_current)
        th_row.addWidget(self.slider, 1)
        th_row.addWidget(self.spin)
        th_row.addWidget(self.align_btn)
        box.addLayout(th_row)

        comb_row = QHBoxLayout()
        self.filter_by_criteria = QCheckBox("Filter grid")
        self.filter_by_criteria.setChecked(True)
        self.filter_by_criteria.setToolTip("When unchecked, criteria sort the grid without hiding non-matches")
        self.filter_by_criteria.toggled.connect(lambda _: self.recompute())
        self.combine = QComboBox()
        self.combine.addItems(["Any (OR)", "All (AND)"])
        self.combine.currentIndexChanged.connect(lambda _: self.recompute())
        comb_row.addWidget(self.filter_by_criteria)
        comb_row.addWidget(self.combine, 1)
        box.addLayout(comb_row)

        # Batch actions + Multi-step Undo
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        box.addWidget(sep)

        self.batch_exclude_btn = QPushButton("Exclude Visible (0)...")
        self.batch_exclude_btn.setObjectName("Danger")
        self.batch_exclude_btn.clicked.connect(self.batch_exclude_visible)
        box.addWidget(self.batch_exclude_btn)

        self.undo_button = QPushButton("Undo (Ctrl+Z)")
        self.undo_button.setEnabled(False)
        self.undo_button.clicked.connect(self.undo)
        box.addWidget(self.undo_button)
        return panel

    def _build_grid_panel(self) -> QWidget:
        panel = QWidget()
        box = QVBoxLayout(panel)
        box.setContentsMargins(4, 6, 4, 2)
        box.setSpacing(4)

        sub = QHBoxLayout()
        self.sort_label = QLabel("Project order")
        self.sort_label.setObjectName("Muted")
        hint = QLabel("Z/X navigate · R/Del exclude · K keep · U clear · Space expand preview")
        hint.setObjectName("Muted")
        sub.addWidget(self.sort_label)
        sub.addStretch(1)
        sub.addWidget(hint)
        box.addLayout(sub)

        self.model = GridModel(self)
        self.view = _ZoomableGridView()
        self.view.setModel(self.model)
        self.view.setItemDelegate(GridDelegate(self))
        self.view.setViewMode(QListView.ViewMode.ListMode)
        self.view.setFlow(QListView.Flow.LeftToRight)
        self.view.setWrapping(True)
        self.view.setResizeMode(QListView.ResizeMode.Adjust)
        self.view.setUniformItemSizes(True)
        self.view.setLayoutMode(QListView.LayoutMode.Batched)
        self.view.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.view.customContextMenuRequested.connect(self._show_context_menu)
        self.view.doubleClicked.connect(lambda _idx: self.toggle_expanded_preview())
        self.view.zoom_delta.connect(self._adjust_thumb_size)
        self.view.selectionModel().currentChanged.connect(lambda current, _: self._current_changed(current))
        self.view.verticalScrollBar().valueChanged.connect(lambda _: self._cancel_thumbnails())
        box.addWidget(self.view, 1)
        return panel

    def _build_preview_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(260)
        box = QVBoxLayout(panel)
        box.setContentsMargins(6, 8, 10, 8)
        box.setSpacing(8)

        self.preview = ImageView()
        box.addWidget(self.preview, 1)

        # Quick action strip right under preview
        acts = QHBoxLayout()
        acts.setSpacing(6)
        ex_btn = QPushButton("Exclude (R)")
        ex_btn.setObjectName("Danger")
        ex_btn.clicked.connect(self.exclude_selected_now)
        keep_btn = QPushButton("Keep (K)")
        keep_btn.clicked.connect(self.keep_selected_now)
        clr_btn = QPushButton("Clear (U)")
        clr_btn.clicked.connect(self.clear_selected_now)
        edit_btn = QPushButton("Edit")
        edit_btn.setObjectName("Primary")
        edit_btn.setToolTip("Open in Dataset Editor (Ctrl+E)")
        edit_btn.clicked.connect(self.open_current_in_editor)
        acts.addWidget(ex_btn)
        acts.addWidget(keep_btn)
        acts.addWidget(clr_btn)
        acts.addWidget(edit_btn)
        box.addLayout(acts)

        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setObjectName("Muted")
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        box.addWidget(self.info)

        self.tags_preview = QLabel()
        self.tags_preview.setWordWrap(True)
        self.tags_preview.setObjectName("Muted")
        self.tags_preview.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        box.addWidget(self.tags_preview)
        return panel

    # -- keyboard event filter (strictly suppressed in text/numeric inputs!) -----------------------------------------

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.KeyPress and self.isVisible() and QApplication.activeWindow() is self.window():
            focus = QApplication.focusWidget()
            widget = focus
            while widget is not None:
                if isinstance(widget, (QPlainTextEdit, QTextEdit, QLineEdit, QAbstractSpinBox)):
                    if event.key() == Qt.Key.Key_Escape:
                        self.view.setFocus()
                        return True
                    return super().eventFilter(obj, event)
                widget = widget.parentWidget()

            mods = event.modifiers()
            key = event.key()
            if mods == Qt.KeyboardModifier.ControlModifier:
                if key == Qt.Key.Key_Z:
                    self.undo()
                    return True
                if key == Qt.Key.Key_E:
                    self.open_current_in_editor()
                    return True
            if mods == Qt.KeyboardModifier.NoModifier:
                if key == Qt.Key.Key_Escape and self._expanded_preview:
                    self.toggle_expanded_preview(False)
                    return True
                if key == Qt.Key.Key_Z:
                    self.step_selection(-1)
                    return True
                if key == Qt.Key.Key_X:
                    self.step_selection(1)
                    return True
                if key in (Qt.Key.Key_R, Qt.Key.Key_Delete):
                    self.exclude_selected_now()
                    return True
                if key == Qt.Key.Key_K:
                    self.keep_selected_now()
                    return True
                if key == Qt.Key.Key_U:
                    self.clear_selected_now()
                    return True
                if key == Qt.Key.Key_E:
                    self.add_current_example()
                    return True
                if key == Qt.Key.Key_T:
                    self.threshold_at_current()
                    return True
                if key == Qt.Key.Key_F:
                    self.criteria_panel.setVisible(True)
                    self.toggle_left_btn.setChecked(True)
                    self.query.setFocus()
                    self.query.selectAll()
                    return True
                if key == Qt.Key.Key_Space and not event.isAutoRepeat():
                    self.toggle_expanded_preview()
                    return True
                if key == Qt.Key.Key_F1:
                    self.show_help()
                    return True
        return super().eventFilter(obj, event)

    # -- loading -----------------------------------------------------------------------------------------------------

    def activate(self) -> None:
        if self.loaded:
            self.reload_exclusions()
        elif not self.loading:
            self.loading = True
            self.message("Loading project images, embeddings, and tags...")
            project = self.project
            items = list(project.items)

            def load(_signals):
                result: dict = {
                    "items": items,
                    "states": project.states(captions=False),
                    "index": None,
                    "dims": {},
                    "tags": None,
                    "notes": [],
                }
                emb_path = project.directory / EMBEDDINGS
                if emb_path.exists():
                    try:
                        result["index"] = EmbeddingIndex.load(emb_path, items)
                        conn = sqlite3.connect(f"{emb_path.as_uri()}?mode=ro", uri=True)
                        try:
                            for row in conn.execute("SELECT id, width, height, format FROM embeddings"):
                                result["dims"][row[0]] = (int(row[1] or 0), int(row[2] or 0), str(row[3] or "").upper())
                        finally:
                            conn.close()
                    except ModelMismatchError as error:
                        result["notes"].append(f"{error}: no similarity search")
                else:
                    result["notes"].append("no embeddings yet (run Dedupe or Update DB for text/image search)")

                tag_path = project.directory / TAGS
                if tag_path.exists():
                    try:
                        db = TagDB(str(tag_path), readonly=True)
                    except TagDBMismatchError as error:
                        result["notes"].append(f"{error}: no tag conditions")
                    else:
                        try:
                            if db.get_meta("model_id") is not None:
                                vocab = db.vocabulary()
                                thresholds = [0.35] * len(vocab.tags)
                                for category, part in vocab.slices.items():
                                    for t in range(*part.indices(len(vocab.tags))):
                                        thresholds[t] = vocab.thresholds.get(category, 0.35)
                                result["tags"] = (list(vocab.tags), thresholds, db.score_floor or 0.0, set(db.load_index()))
                                for row in db.conn.execute("SELECT item, width, height, format FROM images"):
                                    if row[0] not in result["dims"]:
                                        result["dims"][row[0]] = (int(row[1] or 0), int(row[2] or 0), str(row[3] or "").upper())
                        finally:
                            db.conn.close()
                else:
                    result["notes"].append("no tags yet (run Tag Update for tag conditions)")
                return result

            self.compute_pool.start(Job(load).connect(self._loaded, self._load_failed))

    def _load_failed(self, error: str) -> None:
        self.loading = False
        self.message(f"Loading failed: {error}")

    def _loaded(self, result: dict) -> None:
        self.loading = False
        self.loaded = True
        self.items = result["items"]
        self.position = {item: i for i, item in enumerate(self.items)}
        self.paths_lower = [self.project.items[item]["path"].lower() for item in self.items]
        dims_map = result["dims"]
        self.item_dims = []
        for item in self.items:
            if item in dims_map:
                self.item_dims.append(dims_map[item])
            else:
                ext = os.path.splitext(self.project.items[item]["path"])[1].lstrip(".").upper()
                fmt = "JPEG" if ext == "JPG" else ext
                self.item_dims.append((0, 0, fmt))
        self._set_size(len(self.items))
        self._set_states(result["states"])
        self.index = result["index"]
        if self.index is not None:
            self.encoders = QueryEncoders(
                self.index.model_id,
                native_model_dir=self.native_model_dir,
                native_isa=self.native_isa,
                native_endpoint=self.native_endpoint,
            )
        if result["tags"] is not None:
            names, self.tag_thresholds, self.tag_floor, tagged = result["tags"]
            self.tag_names = names
            self.tag_ids = {name: t for t, name in enumerate(names)}
            self.tagged = np.fromiter((item in tagged for item in self.items), dtype=bool, count=len(self.items))
            self.completer = QCompleter(names, self)
            self.completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
            self.completer.setFilterMode(Qt.MatchFlag.MatchContains)
            self.completer.setMaxVisibleItems(15)
        self.kind.clear()
        kinds = (["Text"] if self.text_available() else []) + (["Tag"] if self.tag_ids else [])
        self.kind.addItems(kinds)
        self.query.setEnabled(bool(kinds))
        self.example_button.setEnabled(self.index is not None)
        self.file_button.setEnabled(self.index is not None)
        self.setEnabled(True)
        self.sorted = np.arange(len(self.items))
        self.recompute()
        notes = list(result["notes"])
        if self.index is not None and not self.text_available():
            notes.append(f"text queries need {IMAGE_TOWER} embeddings, these are {self.index.model_id}")
        self.message(f"{len(self.items):,} images" + "".join(f" · {note}" for note in notes))

    def text_available(self) -> bool:
        return self.index is not None and base_tower_name(self.index.model_id) == IMAGE_TOWER

    def _set_states(self, states: list[dict]) -> None:
        for state in states:
            i = self.position.get(state["item_id"])
            if i is None:
                continue
            self.excluded_by[i] = state["excluded_by"]
            self.excluded[i] = state["excluded"]
            self.trashed[i] = bool(state.get("trashed"))
            self.missing[i] = bool(self.project.items[state["item_id"]]["missing"])
            decision = (state["exclusion"] or {}).get("decision")
            self.decided[i] = decision is not None
            self.kept[i] = decision == "keep"

    def reload_exclusions(self) -> None:
        project = self.project
        self.compute_pool.start(
            Job(lambda _s: project.states(captions=False)).connect(
                lambda states: (self._set_states(states), self.recompute()),
                lambda error: self.message(f"Cannot read project: {error}"),
            )
        )

    # -- zoom & preview expansion ------------------------------------------------------------------------------------

    def _set_thumb_size(self, px: int) -> None:
        self.thumb_size = px
        self.thumbs.clear()
        self._cancel_thumbnails()
        self.view.doItemsLayout()
        self.view.viewport().update()

    def _adjust_thumb_size(self, delta: int) -> None:
        new_val = min(300, max(96, self.thumb_size + delta))
        self.zoom_slider.setValue(new_val)

    def toggle_expanded_preview(self, expand: bool | None = None) -> None:
        target = (not self._expanded_preview) if expand is None else expand
        if target and self.current_item() is None:
            return
        self._expanded_preview = target
        if target:
            self.preview_panel.setVisible(True)
            self.toggle_right_btn.setChecked(True)
            self.grid_panel.setVisible(False)
            self.preview.fit()
        else:
            self.grid_panel.setVisible(True)
            self.view.setFocus()

    # -- criteria & histogram ----------------------------------------------------------------------------------------

    def _kind_changed(self, kind: str) -> None:
        if kind == "Tag":
            self.query.setPlaceholderText("tag, NOT tag, or tag >= 0.4")
            self.query.setCompleter(self.completer)
        else:
            self.query.setPlaceholderText("Text query (Enter to score, F to focus)")
            self.query.setCompleter(None)

    def add_query(self) -> None:
        text = self.query.text().strip()
        if not text:
            return
        negated = False
        if text.upper().startswith("NOT "):
            negated = True
            text = text[4:].strip()
            if not text:
                return
        if self.kind.currentText() == "Tag":
            name, _, value = text.partition(">=")
            name = name.strip().lower().replace(" ", "_")
            tag = self.tag_ids.get(name)
            if tag is None:
                self.message(f"No tag {name!r} in the tagger vocabulary")
                return
            try:
                threshold = float(value) if value.strip() else self.tag_thresholds[tag]
            except ValueError:
                self.message(f"Not a probability: {value.strip()!r}")
                return
            criterion = Criterion("tag", name, max(threshold, self.tag_floor), tag=tag, floor=self.tag_floor, negated=negated)
            self.query.clear()
            self._add(criterion)
            tagged, position = self.tagged, self.position
            path = self.project.directory / TAGS

            def compute(_signals):
                db = TagDB(str(path), readonly=True)
                try:
                    rows = db.tag_scores(tag)
                finally:
                    db.conn.close()
                scores = np.where(tagged, np.float32(0), np.float32(np.nan))
                for item, prob in rows:
                    i = position.get(item)
                    if i is not None:
                        scores[i] = prob
                return scores

            self._compute(criterion, compute)
            return

        criterion = Criterion("text", text, DEFAULT_THRESHOLDS["text"], negated=negated)
        self.query.clear()
        self._add(criterion)
        encoders, index = self.encoders, self.index
        assert encoders is not None and index is not None
        self.message("Encoding query...")

        def compute(_signals):
            criterion.vector = encoders.encode_text(text)
            return index.cosine(criterion.vector[None])[:, 0]

        self._compute(criterion, compute)

    def add_current_example(self) -> None:
        i = self.current_item()
        if i is None or self.index is None:
            return
        vector = self.index.vector(i)
        if vector is None:
            self.message("This image has no embedding")
            return
        criterion = Criterion("image", os.path.basename(self.items_path(i)), DEFAULT_THRESHOLDS["image"], vector=vector)
        self._add(criterion)
        index = self.index
        self._compute(criterion, lambda _s: index.cosine(vector[None])[:, 0])

    def add_example_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Example images", "", "Images (*.png *.jpg *.jpeg *.webp *.bmp *.gif)")
        encoders, index = self.encoders, self.index
        if not paths or encoders is None or index is None:
            return
        self.message("Encoding example image(s)...")
        for path in paths:
            criterion = Criterion("image", os.path.basename(path), DEFAULT_THRESHOLDS["image"])
            self._add(criterion)

            def compute(_s, criterion=criterion, path=path):
                criterion.vector = encoders.encode_image(path)
                return index.cosine(criterion.vector[None])[:, 0]

            self._compute(criterion, compute)

    def _add(self, criterion: Criterion) -> None:
        self.criteria.append(criterion)
        item = QListWidgetItem()
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Checked)
        self.criteria_list.blockSignals(True)
        self.criteria_list.addItem(item)
        self.criteria_list.blockSignals(False)
        self.criteria_list.setCurrentRow(len(self.criteria) - 1)
        self._update_labels()

    def _compute(self, criterion: Criterion, function) -> None:
        def done(scores) -> None:
            criterion.scores = scores
            if criterion in self.criteria:
                self.message(f"Scored {criterion.describe()}")
                if criterion is self.current_criterion():
                    self._sync_histogram()
                    self._resort()
                self.recompute()

        def failed(error: str) -> None:
            self.message(f"{criterion.describe()}: {error}")
            if criterion in self.criteria:
                self._remove(self.criteria.index(criterion))

        self.compute_pool.start(Job(function).connect(done, failed))

    def current_criterion(self) -> Criterion | None:
        row = self.criteria_list.currentRow()
        return self.criteria[row] if 0 <= row < len(self.criteria) else None

    def _criterion_selected(self, row: int) -> None:
        criterion = self.current_criterion()
        for widget in (self.slider, self.spin, self.not_btn, self.align_btn):
            widget.setEnabled(criterion is not None)
        if criterion is not None:
            self.spin.blockSignals(True)
            self.spin.setValue(criterion.threshold)
            self.spin.blockSignals(False)
            self.not_btn.blockSignals(True)
            self.not_btn.setChecked(criterion.negated)
            self.not_btn.blockSignals(False)
            self._sync_slider()
        self._sync_histogram()
        self._resort()

    def _criterion_toggled(self, item: QListWidgetItem) -> None:
        row = self.criteria_list.row(item)
        if 0 <= row < len(self.criteria):
            self.criteria[row].enabled = item.checkState() == Qt.CheckState.Checked
            self.recompute()

    def _toggle_not(self, checked: bool) -> None:
        criterion = self.current_criterion()
        if criterion is None:
            return
        criterion.negated = checked
        self._sync_histogram()
        self.recompute()

    def remove_criterion(self) -> None:
        row = self.criteria_list.currentRow()
        if 0 <= row < len(self.criteria):
            self._remove(row)

    def _remove(self, row: int) -> None:
        del self.criteria[row]
        self.criteria_list.blockSignals(True)
        self.criteria_list.takeItem(row)
        self.criteria_list.blockSignals(False)
        self._criterion_selected(self.criteria_list.currentRow())
        self.recompute()

    def clear(self) -> None:
        if not self.criteria:
            return
        self.criteria.clear()
        self.criteria_list.clear()
        self._criterion_selected(-1)
        self.recompute()

    def _sync_slider(self) -> None:
        criterion = self.current_criterion()
        if criterion is None:
            return
        low, high = SLIDER_RANGES[criterion.kind]
        self.slider.blockSignals(True)
        self.slider.setValue(round((min(max(criterion.threshold, low), high) - low) / (high - low) * 1000))
        self.slider.blockSignals(False)

    def _sync_histogram(self) -> None:
        criterion = self.current_criterion()
        if criterion is None:
            self.histogram.set_data(None, 0.0, 1.0, 0.5, False)
            return
        low, high = SLIDER_RANGES[criterion.kind]
        self.histogram.set_data(criterion.scores, low, high, criterion.threshold, criterion.negated)

    def _histogram_threshold(self, value: float) -> None:
        self.spin.setValue(round(value, 3))

    def _slider_moved(self, value: int) -> None:
        criterion = self.current_criterion()
        if criterion is not None:
            low, high = SLIDER_RANGES[criterion.kind]
            self.spin.setValue(low + (high - low) * value / 1000)

    def _threshold_changed(self, value: float) -> None:
        criterion = self.current_criterion()
        if criterion is None:
            return
        criterion.threshold = max(value, criterion.floor) if criterion.kind == "tag" else value
        self._sync_slider()
        self.histogram.set_threshold(criterion.threshold, criterion.negated)
        self.recompute()

    def threshold_at_current(self) -> None:
        criterion, i = self.current_criterion(), self.current_item()
        if criterion is None or i is None or criterion.scores is None or np.isnan(criterion.scores[i]):
            return
        self.spin.setValue(float(np.floor(criterion.scores[i] * 1000) / 1000))

    # -- filtering & sorting -----------------------------------------------------------------------------------------

    def recompute(self) -> None:
        active = [c for c in self.criteria if c.enabled and c.scores is not None]
        if active and self.filter_by_criteria.isChecked():
            combine = np.logical_or if self.combine.currentIndex() == 0 else np.logical_and
            self.match = combine.reduce([c.matches() for c in active])
        else:
            self.match = np.ones(len(self.items), dtype=bool)
        self._update_labels()
        self.refresh_view()

    def _resort(self) -> None:
        criterion = self.current_criterion()
        if criterion is not None and criterion.scores is not None:
            key = np.where(np.isnan(criterion.scores), np.inf, -criterion.scores)
            self.sorted = np.argsort(key, kind="stable")
            self.sort_label.setText(f"Sorted by {criterion.describe().rpartition(' >=')[0]}")
        else:
            self.sorted = np.arange(len(self.items))
            self.sort_label.setText("Project order")
        self.sort_key = criterion
        self.refresh_view(force=True)

    def _metadata_mask(self) -> np.ndarray:
        n = len(self.items)
        mask = np.ones(n, dtype=bool)

        status_key = self.status_combo.currentData() or "active"
        if status_key == "active":
            mask &= ~self.excluded & ~self.trashed & ~self.missing
        elif status_key == "excluded":
            mask &= self.excluded & ~self.trashed
        elif status_key == "human":
            mask &= np.fromiter((by is not None and by["by"] == "human" for by in self.excluded_by), dtype=bool, count=n)
        elif status_key == "keep":
            mask &= self.kept & ~self.trashed
        elif status_key == "dedupe":
            mask &= np.fromiter((by is not None and by["by"] == "dedupe" for by in self.excluded_by), dtype=bool, count=n)
        elif status_key == "trash":
            mask &= self.trashed
        else:  # "all" (non-trashed)
            mask &= ~self.trashed

        needle = self.path_filter.text().strip().lower()
        if needle:
            mask &= np.fromiter((needle in p for p in self.paths_lower), dtype=bool, count=n)

        fmt = self.format_combo.currentText()
        if fmt != "Any fmt":
            mask &= np.fromiter((d[2] == fmt for d in self.item_dims), dtype=bool, count=n)

        size_key = self.size_combo.currentData() or "any"
        if size_key != "any":

            def _ok(d: tuple[int, int, str]) -> bool:
                w, h, _ = d
                if w <= 0 or h <= 0:
                    return False
                if size_key == "ge1600":
                    return max(w, h) >= 1600
                if size_key == "ge1024":
                    return max(w, h) >= 1024
                if size_key == "lt800":
                    return max(w, h) < 800
                if size_key == "portrait":
                    return h > w
                if size_key == "landscape":
                    return w > h
                if size_key == "square":
                    return abs(w - h) <= max(w, h) * 0.05
                return True

            mask &= np.fromiter((_ok(d) for d in self.item_dims), dtype=bool, count=n)
        return mask

    def refresh_view(self, force: bool = False) -> None:
        if not self.items:
            self.model.set_order(np.empty(0, dtype=np.int64))
            self._update_counts()
            return
        combined_mask = self.match & self._metadata_mask()
        order = self.sorted[combined_mask[self.sorted]]
        if not force and np.array_equal(order, self.model.order):
            self.view.viewport().update()
            self._update_counts()
            return

        prev_row = self.view.currentIndex().row() if self.view.currentIndex().isValid() else 0
        prev_item = self.current_item()
        self.model.set_order(order)
        if len(order) > 0:
            target_row = None
            if prev_item is not None:
                hits = np.flatnonzero(order == prev_item)
                if len(hits):
                    target_row = int(hits[0])
            if target_row is None:
                target_row = min(max(prev_row, 0), len(order) - 1)
            idx = self.model.index(target_row)
            self.view.setCurrentIndex(idx)
            self.view.scrollTo(idx)
        else:
            self.preview.set_image(None)
            self.info.clear()
            self.tags_preview.clear()
        self._update_counts()

    def _update_labels(self) -> None:
        self.criteria_list.blockSignals(True)
        for row, criterion in enumerate(self.criteria):
            count = "..." if criterion.scores is None else f"{int(np.count_nonzero(criterion.matches())):,}"
            self.criteria_list.item(row).setText(f"{criterion.describe()}  ({count})")
        self.criteria_list.blockSignals(False)

    def _update_counts(self) -> None:
        vis = self.model.order
        n_vis = len(vis)
        undecided_vis = int(np.count_nonzero(~self.decided[vis] & ~self.trashed[vis])) if n_vis else 0
        self.counts_label.setText(
            f"Showing {n_vis:,} of {len(self.items):,} · "
            f"{int(self.excluded.sum()):,} excluded · {int(self.kept.sum()):,} force-kept"
        )
        self.batch_exclude_btn.setText(f"Exclude Visible ({undecided_vis:,})...")
        self.batch_exclude_btn.setEnabled(undecided_vis > 0)
        self.undo_button.setEnabled(bool(self.undo_stack))
        self.undo_button.setText(f"Undo ({len(self.undo_stack)}) (Ctrl+Z)" if self.undo_stack else "Undo (Ctrl+Z)")

    # -- instant triage actions (atomic write + multi-step undo) -----------------------------------------------------

    def selected_indices(self) -> list[int]:
        rows = sorted({idx.row() for idx in self.view.selectionModel().selectedIndexes()})
        if rows:
            return [int(self.model.order[r]) for r in rows if 0 <= r < len(self.model.order)]
        cur = self.current_item()
        return [cur] if cur is not None else []

    def step_selection(self, delta: int) -> None:
        n = len(self.model.order)
        if n == 0:
            return
        row = self.view.currentIndex().row() if self.view.currentIndex().isValid() else 0
        nxt = max(0, min(n - 1, row + delta))
        idx = self.model.index(nxt)
        self.view.setCurrentIndex(idx)
        self.view.scrollTo(idx)

    def _apply_instant_decision(self, decision: str | None, *, reason: str, verb: str) -> None:
        idxs = self.selected_indices()
        if not idxs:
            return
        targets = [self.items[i] for i in idxs if not self.trashed[i]]
        if not targets:
            return
        try:
            self.project.lock("project")
        except ValueError as err:
            QMessageBox.warning(self, "Project Locked", str(err))
            return
        try:
            desc = f"{verb} {len(targets)} image(s)" if len(targets) > 1 else f"{verb} {self.items_path(idxs[0])}"
            op, count = self.project.set_exclusions(targets, decision, reason=reason, kind="culling", description=desc)
        except Exception as err:  # noqa: BLE001
            QMessageBox.critical(self, "Culling", f"Failed to update project: {err}")
            return
        finally:
            self.project.unlock("project")

        if op is not None and count:
            self.undo_stack.append(op)
            # Update local state immediately for zero-lag responsiveness
            for i in idxs:
                if self.trashed[i]:
                    continue
                if decision == "exclude":
                    self.excluded[i] = True
                    self.excluded_by[i] = {"by": "human", "reason": reason}
                    self.decided[i] = True
                    self.kept[i] = False
                elif decision == "keep":
                    self.excluded[i] = False
                    self.excluded_by[i] = None
                    self.decided[i] = True
                    self.kept[i] = True
                else:
                    self.decided[i] = False
                    self.kept[i] = False
            self.message(f"{verb} {count} image(s) (op {op}; Ctrl+Z to undo)")
            if decision is None:
                self.reload_exclusions()
            else:
                self.refresh_view()
                self._show_info()

    def exclude_selected_now(self) -> None:
        reason = self.query_description()
        self._apply_instant_decision("exclude", reason=reason, verb="Excluded")

    def keep_selected_now(self) -> None:
        self._apply_instant_decision("keep", reason="", verb="Force kept")

    def clear_selected_now(self) -> None:
        self._apply_instant_decision(None, reason="", verb="Cleared decision on")

    def batch_exclude_visible(self) -> None:
        vis = self.model.order
        targets = [int(i) for i in vis if not self.decided[i] and not self.trashed[i]]
        if not targets:
            return
        query = self.query_description()
        text = f"Exclude all {len(targets):,} visible undecided images?\n\nReason: {query}"
        if QMessageBox.question(self, "Batch Exclude", text) != QMessageBox.StandardButton.Yes:
            return
        reasons = {self.items[i]: query for i in targets}
        try:
            self.project.lock("project")
        except ValueError as err:
            QMessageBox.warning(self, "Project Locked", str(err))
            return
        try:
            op, count = self.project.exclude(reasons, "culling", query.removeprefix("culling: "))
        except Exception as err:  # noqa: BLE001
            QMessageBox.critical(self, "Batch Exclude", str(err))
            return
        finally:
            self.project.unlock("project")
        if op is not None and count:
            self.undo_stack.append(op)
            self.message(f"Batch excluded {count:,} images as op {op} (Ctrl+Z to undo)")
        self.reload_exclusions()

    def undo(self) -> None:
        if not self.undo_stack:
            return
        op = self.undo_stack.pop()
        try:
            self.project.lock("project")
        except ValueError as err:
            self.undo_stack.append(op)
            QMessageBox.warning(self, "Project Locked", str(err))
            return
        try:
            _, skipped, restored, _ = self.project.rollback(op)
        except Exception as err:  # noqa: BLE001
            QMessageBox.critical(self, "Undo", str(err))
            return
        finally:
            self.project.unlock("project")
        self.message(
            f"Undid op {op}: {restored} change(s) restored" + (f" ({len(skipped)} changed since, left alone)" if skipped else "")
        )
        self.reload_exclusions()

    def query_description(self) -> str:
        active = [c for c in self.criteria if c.enabled and c.scores is not None]
        if not active:
            return MANUAL_REASON
        joined = "; ".join(c.describe() for c in active)
        if len(active) == 1:
            return f"culling: {joined}"
        return f"culling: {'any' if self.combine.currentIndex() == 0 else 'all'} of {joined}"

    def open_current_in_editor(self) -> None:
        i = self.current_item()
        if i is not None:
            self.edit_image_requested.emit(self.items[i])

    def _show_context_menu(self, pos) -> None:
        if not self.selected_indices():
            return
        menu = QMenu(self)
        act_ex = QAction("Exclude (R / Del)", self)
        act_ex.triggered.connect(self.exclude_selected_now)
        act_keep = QAction("Force Keep (K)", self)
        act_keep.triggered.connect(self.keep_selected_now)
        act_clr = QAction("Clear Decision (U)", self)
        act_clr.triggered.connect(self.clear_selected_now)
        menu.addAction(act_ex)
        menu.addAction(act_keep)
        menu.addAction(act_clr)
        menu.addSeparator()
        if self.index is not None:
            act_sim = QAction("Find Similar Images (E)", self)
            act_sim.triggered.connect(self.add_current_example)
            menu.addAction(act_sim)
        act_edit = QAction("Open in Editor (Ctrl+E)", self)
        act_edit.triggered.connect(self.open_current_in_editor)
        menu.addAction(act_edit)
        menu.exec(self.view.viewport().mapToGlobal(pos))

    # -- current image & preview -------------------------------------------------------------------------------------

    def current_item(self) -> int | None:
        index = self.view.currentIndex()
        return index.data(Qt.ItemDataRole.UserRole) if index.isValid() else None

    def items_path(self, i: int) -> str:
        return self.project.items[self.items[i]]["path"]

    def _current_changed(self, index) -> None:
        self._show_info()
        if not index.isValid():
            self.preview.set_image(None)
            self.tags_preview.clear()
            return
        i = index.data(Qt.ItemDataRole.UserRole)
        path = str(self.project.source_path(self.items[i]))
        if self.preview_job is not None:
            self.preview_job.cancel()
        self.preview_job = Job(lambda _s: (i, qimage(load_image(path))))
        self.preview_job.connect(self._preview_ready, lambda err: self._preview_failed(i, err))
        self.pool.start(self.preview_job)
        self._load_item_tags(i)

    def _preview_ready(self, result) -> None:
        i, image = result
        if i == self.current_item():
            self.preview.set_image(image)
            self.preview.fit()

    def _preview_failed(self, i: int, error: str) -> None:
        if i == self.current_item():
            self.preview.set_image(None)
            self.message(f"Cannot read {self.items_path(i)}: {error}")

    def _load_item_tags(self, i: int) -> None:
        if not self.tag_names or not self.tagged[i]:
            self.tags_preview.clear()
            return
        item_id = self.items[i]
        tag_path = self.project.directory / TAGS
        names = self.tag_names

        def fetch(_s):
            conn = sqlite3.connect(f"{tag_path.as_uri()}?mode=ro", uri=True)
            try:
                row = conn.execute("SELECT id FROM images WHERE item = ?", (item_id,)).fetchone()
                if row is None:
                    return i, []
                top = conn.execute(
                    "SELECT tag_id, prob FROM scores WHERE image_id = ? ORDER BY prob DESC LIMIT 12", (row[0],)
                ).fetchall()
                return i, [(names[tid], prob) for tid, prob in top if 0 <= tid < len(names)]
            finally:
                conn.close()

        self.pool.start(Job(fetch).connect(self._tags_ready, lambda _e: None))

    def _tags_ready(self, res) -> None:
        i, pairs = res
        if i != self.current_item():
            return
        if not pairs:
            self.tags_preview.clear()
            return
        self.tags_preview.setText("Top tags: " + ", ".join(f"{t} ({p:.2f})" for t, p in pairs))

    def _show_info(self) -> None:
        i = self.current_item()
        if i is None:
            self.info.clear()
            return
        row = self.project.items[self.items[i]]
        w, h, fmt = self.item_dims[i]
        dim_str = f"{w}x{h} {fmt}" if w and h else fmt
        lines = [f"{row['path']}  ({dim_str}, {humanize.naturalsize(row['size'], binary=True)})"]
        lines.append(self.exclusion_text(i))
        for criterion in self.criteria:
            if criterion.scores is not None:
                score = criterion.scores[i]
                hit = "✓" if criterion.matches()[i] else "·"
                lines.append(f"{hit} {criterion.describe()}: {score:.3f}")
        self.info.setText("\n".join(lines))

    def exclusion_text(self, i: int) -> str:
        by = self.excluded_by[i]
        if by is None:
            return "Kept by hand (Force Keep)" if self.kept[i] else "Active (Included)"
        if by["by"] == "trash":
            return "In trash"
        if by["by"] == "human":
            return "Excluded by hand" + (f": {by['reason']}" if by.get("reason") else "")
        return f"Excluded as duplicate (group {by['group']})"

    def badge(self, i: int) -> str | None:
        by = self.excluded_by[i]
        return by["by"] if by is not None else "keep" if self.kept[i] else None

    def score_text(self, i: int) -> str:
        criterion = self.sort_key
        if criterion is None or criterion.scores is None:
            return ""
        score = criterion.scores[i]
        return "-" if np.isnan(score) else f"{score:.3f}"

    def tooltip(self, i: int) -> str:
        return f"{self.items_path(i)}\n{self.exclusion_text(i)}"

    # -- thumbnails --------------------------------------------------------------------------------------------------

    def request_thumbnail(self, i: int) -> None:
        if i in self.thumb_jobs:
            return
        path = str(self.project.source_path(self.items[i]))
        size = (self.thumb_size, self.thumb_size)
        job = Job(lambda _s: (i, size[0], thumbnail(path, size)))
        job.connect(self._thumbnail_ready, lambda _err: self._thumbnail_ready((i, size[0], None)))
        self.thumb_jobs[i] = job
        self.pool.start(job)

    def _thumbnail_ready(self, result) -> None:
        i, req_size, image = result
        self.thumb_jobs.pop(i, None)
        if req_size != self.thumb_size:
            return
        self.thumbs.put(i, QPixmap() if image is None else QPixmap.fromImage(image))
        self.view.viewport().update()

    def _cancel_thumbnails(self) -> None:
        for i, job in list(self.thumb_jobs.items()):
            if job.cancel():
                del self.thumb_jobs[i]

    # -- misc --------------------------------------------------------------------------------------------------------

    def message(self, text: str) -> None:
        self.message_label.setText(text)
        logger.info("%s", text)

    def show_help(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Culling Shortcuts")
        dialog.resize(580, 480)
        layout = QVBoxLayout(dialog)
        browser = QTextBrowser()
        browser.setHtml(HELP_HTML)
        layout.addWidget(browser)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.show()

    def shutdown(self) -> None:
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        self._cancel_thumbnails()
        if self.preview_job is not None:
            self.preview_job.cancel()
        self.pool.waitForDone()
        self.compute_pool.waitForDone()
        if self.encoders is not None:
            self.encoders.close()
        self.encoders = None
        self.index = None


HELP_HTML = """
<h2>Culling Workspace</h2>
<p>Browse all project images directly like a contact sheet. Filter by status, folder/filename, format, resolution,
aspect ratio, or add <b>Text</b>, <b>Tag</b> (supports <code>NOT tag</code>), and <b>Example Image</b> criteria with
a live draggable score histogram.</p>
<table cellspacing="6">
<tr><td><b>Z / X</b> (or Arrows)</td><td>Previous / next image</td></tr>
<tr><td><b>R</b> or <b>Delete</b></td><td>Exclude selected image(s) immediately (saved to project history)</td></tr>
<tr><td><b>K</b></td><td>Force keep selected image(s) immediately</td></tr>
<tr><td><b>U</b></td><td>Clear manual exclusion decision</td></tr>
<tr><td><b>Ctrl+Z</b></td><td>Undo last culling operation (multi-step rollback)</td></tr>
<tr><td><b>E</b></td><td>Add current image as a similarity example</td></tr>
<tr><td><b>T</b></td><td>Align current criterion threshold to current image's score</td></tr>
<tr><td><b>F</b></td><td>Focus search/query box</td></tr>
<tr><td><b>Space</b> / Double-click</td><td>Toggle expanded full preview (Esc to exit)</td></tr>
<tr><td><b>Ctrl+Wheel</b></td><td>Zoom thumbnail grid size</td></tr>
<tr><td><b>Ctrl+E</b></td><td>Open current image in Dataset Editor</td></tr>
</table>
<p>All single-letter shortcuts are automatically disabled while typing in any search or numeric field.</p>
"""
