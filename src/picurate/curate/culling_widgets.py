"""Reusable Qt widgets and filter constants for the Culling workspace."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QAbstractListModel, QModelIndex, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QListView, QStyle, QStyledItemDelegate, QWidget

if TYPE_CHECKING:
    from .culling import CullingTab

BADGES = {"trash": ("T", "#7c828d"), "human": ("H", "#d9534f"), "dedupe": ("D", "#e0a23b"), "keep": ("K", "#3fb975")}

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


class ZoomableGridView(QListView):
    """QListView supporting Ctrl+Wheel thumbnail zooming."""

    zoom_delta = Signal(int)

    def wheelEvent(self, event) -> None:  # noqa: N802
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            delta = 16 if event.angleDelta().y() > 0 else -16
            self.zoom_delta.emit(delta)
            event.accept()
            return
        super().wheelEvent(event)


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
