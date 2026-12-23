"""Neutral dark image-workstation theme (Lightroom / DaVinci Resolve aesthetic) and crisp vector icons.

Designed so image colors and tonal contrast stay neutral and unobstructed on #18191c canvas backgrounds, with clear
visual hierarchy across cards, toolbars, navigation rail, and status badges.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPalette, QPen, QPixmap
from PySide6.QtWidgets import QApplication

# Core neutral-dark workstation palette
BG_CANVAS = "#16171a"
BG_RAIL = "#1b1d21"
BG_WINDOW = "#1f2126"
BG_SURFACE = "#25282e"
BG_ELEVATED = "#2d3139"
BG_HOVER = "#353a44"
BORDER = "#343942"
BORDER_SUBTLE = "#2b2f37"

TEXT_PRIMARY = "#e6e8ec"
TEXT_SECONDARY = "#a0a6b2"
TEXT_MUTED = "#707784"

ACCENT = "#4c8dff"
ACCENT_HOVER = "#639cff"
ACCENT_PRESSED = "#3875e0"

DANGER = "#d9534f"
DANGER_HOVER = "#e56763"
SUCCESS = "#3fb975"
WARNING = "#e0a23b"


STYLESHEET = f"""
QMainWindow, QDialog {{
    background-color: {BG_WINDOW};
    color: {TEXT_PRIMARY};
}}

QWidget {{
    color: {TEXT_PRIMARY};
    font-size: 13px;
}}

/* MenuBar */
QMenuBar {{
    background-color: {BG_RAIL};
    color: {TEXT_PRIMARY};
    border-bottom: 1px solid {BORDER_SUBTLE};
    padding: 2px 6px;
}}
QMenuBar::item {{
    padding: 5px 10px;
    border-radius: 4px;
    background: transparent;
}}
QMenuBar::item:selected {{
    background-color: {BG_HOVER};
}}
QMenu {{
    background-color: {BG_SURFACE};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 4px;
}}
QMenu::item {{
    padding: 6px 24px 6px 12px;
    border-radius: 4px;
}}
QMenu::item:selected {{
    background-color: {ACCENT};
    color: #ffffff;
}}
QMenu::separator {{
    height: 1px;
    background: {BORDER};
    margin: 4px 8px;
}}

/* Left navigation rail */
QWidget#NavRail {{
    background-color: {BG_RAIL};
    border-right: 1px solid {BORDER_SUBTLE};
}}
QToolButton#NavButton {{
    background: transparent;
    color: {TEXT_SECONDARY};
    border: none;
    border-left: 3px solid transparent;
    border-radius: 0px;
    padding: 10px 8px;
    font-size: 11px;
    font-weight: 500;
}}
QToolButton#NavButton:hover {{
    background-color: {BG_SURFACE};
    color: {TEXT_PRIMARY};
}}
QToolButton#NavButton:checked {{
    background-color: {BG_SURFACE};
    color: {TEXT_PRIMARY};
    border-left: 3px solid {ACCENT};
    font-weight: 600;
}}
QToolButton#NavButton:disabled {{
    color: {TEXT_MUTED};
}}

/* Cards & section surfaces */
QFrame#Card {{
    background-color: {BG_SURFACE};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 8px;
}}
QFrame#StatCard {{
    background-color: {BG_SURFACE};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 8px;
}}
QLabel#PageTitle {{
    font-size: 20px;
    font-weight: 600;
    color: {TEXT_PRIMARY};
}}
QLabel#SectionTitle {{
    font-size: 13px;
    font-weight: 600;
    color: {TEXT_PRIMARY};
}}
QLabel#Muted {{
    color: {TEXT_SECONDARY};
    font-size: 12px;
}}
QLabel#StatValue {{
    font-size: 22px;
    font-weight: 700;
    color: {TEXT_PRIMARY};
}}
QLabel#StatLabel {{
    font-size: 11px;
    color: {TEXT_SECONDARY};
}}

/* Toolbars */
QToolBar {{
    background-color: {BG_SURFACE};
    border: none;
    border-bottom: 1px solid {BORDER_SUBTLE};
    spacing: 4px;
    padding: 4px 8px;
}}
QToolBar::separator {{
    width: 1px;
    background-color: {BORDER};
    margin: 4px 6px;
}}
QToolBar QToolButton {{
    background: transparent;
    color: {TEXT_PRIMARY};
    border: 1px solid transparent;
    border-radius: 5px;
    padding: 5px 9px;
}}
QToolBar QToolButton:hover {{
    background-color: {BG_HOVER};
}}
QToolBar QToolButton:checked {{
    background-color: {ACCENT};
    color: #ffffff;
}}

/* Buttons */
QPushButton {{
    background-color: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER};
    border-radius: 5px;
    padding: 6px 12px;
    font-weight: 500;
}}
QPushButton:hover {{
    background-color: {BG_HOVER};
    border-color: #464d59;
}}
QPushButton:pressed {{
    background-color: {BG_SURFACE};
}}
QPushButton:disabled {{
    background-color: {BG_SURFACE};
    color: {TEXT_MUTED};
    border-color: {BORDER_SUBTLE};
}}
QPushButton#Primary {{
    background-color: {ACCENT};
    color: #ffffff;
    border: 1px solid {ACCENT};
    font-weight: 600;
}}
QPushButton#Primary:hover {{
    background-color: {ACCENT_HOVER};
    border-color: {ACCENT_HOVER};
}}
QPushButton#Primary:pressed {{
    background-color: {ACCENT_PRESSED};
}}
QPushButton#Primary:disabled {{
    background-color: #2b3a54;
    border-color: #2b3a54;
    color: #8293b0;
}}
QPushButton#Danger {{
    background-color: {DANGER};
    color: #ffffff;
    border: 1px solid {DANGER};
    font-weight: 600;
}}
QPushButton#Danger:hover {{
    background-color: {DANGER_HOVER};
    border-color: {DANGER_HOVER};
}}
QPushButton#Danger:disabled {{
    background-color: #4a2a2a;
    border-color: #4a2a2a;
    color: #9e7a7a;
}}
QPushButton#Ghost {{
    background: transparent;
    border: 1px solid transparent;
    color: {TEXT_SECONDARY};
    padding: 4px 8px;
}}
QPushButton#Ghost:hover {{
    background-color: {BG_HOVER};
    color: {TEXT_PRIMARY};
}}

/* Inputs */
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: {BG_CANVAS};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER};
    border-radius: 5px;
    padding: 5px 8px;
    selection-background-color: {ACCENT};
    selection-color: #ffffff;
}}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border-color: {ACCENT};
}}
QLineEdit:disabled, QPlainTextEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    background-color: {BG_SURFACE};
    color: {TEXT_MUTED};
}}
QComboBox::drop-down {{
    border: none;
    width: 22px;
}}
QComboBox QAbstractItemView {{
    background-color: {BG_SURFACE};
    border: 1px solid {BORDER};
    selection-background-color: {ACCENT};
    selection-color: #ffffff;
}}

/* Lists, tables, trees */
QListView, QListWidget, QTableWidget, QTreeWidget {{
    background-color: {BG_CANVAS};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 6px;
    outline: none;
    alternate-background-color: {BG_RAIL};
}}
QListView::item:selected, QListWidget::item:selected, QTableWidget::item:selected {{
    background-color: #2a4268;
    color: #ffffff;
}}
QHeaderView::section {{
    background-color: {BG_SURFACE};
    color: {TEXT_SECONDARY};
    border: none;
    border-bottom: 1px solid {BORDER};
    border-right: 1px solid {BORDER_SUBTLE};
    padding: 5px 8px;
    font-weight: 600;
    font-size: 12px;
}}

/* Tabs */
QTabWidget::pane {{
    border: 1px solid {BORDER_SUBTLE};
    background-color: {BG_WINDOW};
    border-radius: 6px;
}}
QTabBar::tab {{
    background-color: {BG_SURFACE};
    color: {TEXT_SECONDARY};
    border: 1px solid {BORDER_SUBTLE};
    border-bottom: none;
    padding: 6px 14px;
    margin-right: 2px;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
}}
QTabBar::tab:selected {{
    background-color: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    font-weight: 600;
}}

/* Splitters */
QSplitter::handle {{
    background-color: {BORDER_SUBTLE};
}}
QSplitter::handle:horizontal {{
    width: 2px;
}}
QSplitter::handle:vertical {{
    height: 2px;
}}
QSplitter::handle:hover {{
    background-color: {ACCENT};
}}

/* Sliders & Progress */
QSlider::groove:horizontal {{
    height: 4px;
    background: {BG_ELEVATED};
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {ACCENT};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {TEXT_PRIMARY};
    border: 1px solid {BG_CANVAS};
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}}
QSlider::handle:horizontal:hover {{
    background: #ffffff;
}}
QProgressBar {{
    background-color: {BG_CANVAS};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 4px;
    height: 10px;
    text-align: center;
    font-size: 10px;
}}
QProgressBar::chunk {{
    background-color: {ACCENT};
    border-radius: 3px;
}}

/* Scrollbars */
QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: #3d434f;
    border-radius: 5px;
    min-height: 28px;
    margin: 2px;
}}
QScrollBar::handle:vertical:hover {{
    background: #525a6a;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    height: 0px;
    width: 0px;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 10px;
    margin: 0;
}}
QScrollBar::handle:horizontal {{
    background: #3d434f;
    border-radius: 5px;
    min-width: 28px;
    margin: 2px;
}}

/* Checkboxes & GroupBoxes */
QCheckBox {{
    spacing: 6px;
}}
QGroupBox {{
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 10px;
    font-weight: 600;
    color: {TEXT_SECONDARY};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}}

/* Task bar & log drawer */
QWidget#TaskBar {{
    background-color: {BG_RAIL};
    border-top: 1px solid {BORDER_SUBTLE};
}}
QPlainTextEdit#LogView {{
    background-color: #111215;
    color: #cfd5e0;
    border: none;
    border-top: 1px solid {BORDER_SUBTLE};
    font-family: monospace;
    font-size: 12px;
}}
QStatusBar {{
    background-color: {BG_RAIL};
    color: {TEXT_SECONDARY};
    border-top: 1px solid {BORDER_SUBTLE};
}}
QGraphicsView {{
    background-color: {BG_CANVAS};
    border: none;
}}
QScrollArea {{
    background: transparent;
    border: none;
}}
QToolTip {{
    background-color: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER};
    padding: 4px 8px;
    border-radius: 4px;
}}
"""


def apply_dark_theme(app: QApplication) -> None:
    """Apply the unified neutral dark image-workstation palette and stylesheet to ``app``."""
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor(BG_WINDOW))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(TEXT_PRIMARY))
    pal.setColor(QPalette.ColorRole.Base, QColor(BG_CANVAS))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(BG_RAIL))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor(BG_ELEVATED))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor(TEXT_PRIMARY))
    pal.setColor(QPalette.ColorRole.Text, QColor(TEXT_PRIMARY))
    pal.setColor(QPalette.ColorRole.Button, QColor(BG_ELEVATED))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(TEXT_PRIMARY))
    pal.setColor(QPalette.ColorRole.BrightText, QColor("#ffffff"))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(ACCENT))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    pal.setColor(QPalette.ColorRole.PlaceholderText, QColor(TEXT_MUTED))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(TEXT_MUTED))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(TEXT_MUTED))
    app.setPalette(pal)
    app.setStyleSheet(STYLESHEET)


def icon(name: str, color: str = TEXT_PRIMARY, size: int = 20) -> QIcon:
    """Paint a crisp minimalist stroke vector icon at 2x resolution for HiDPI clarity."""
    px = size * 2
    pm = QPixmap(px, px)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color), 2.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    # Coordinates normalized to a 40x40 canvas scaled to px
    scale = px / 40.0
    p.scale(scale, scale)

    if name == "overview":
        p.drawRoundedRect(QRectF(5, 5, 13, 13), 2.5, 2.5)
        p.drawRoundedRect(QRectF(22, 5, 13, 13), 2.5, 2.5)
        p.drawRoundedRect(QRectF(5, 22, 13, 13), 2.5, 2.5)
        p.drawRoundedRect(QRectF(22, 22, 13, 13), 2.5, 2.5)
    elif name == "duplicates":
        p.drawRoundedRect(QRectF(5, 8, 20, 20), 3, 3)
        p.drawRoundedRect(QRectF(15, 13, 20, 20), 3, 3)
    elif name == "culling":
        path = QPainterPath()
        path.moveTo(5, 8)
        path.lineTo(35, 8)
        path.lineTo(24, 21)
        path.lineTo(24, 33)
        path.lineTo(16, 29)
        path.lineTo(16, 21)
        path.closeSubpath()
        p.drawPath(path)
    elif name == "tagging":
        path = QPainterPath()
        path.moveTo(6, 6)
        path.lineTo(20, 6)
        path.lineTo(34, 20)
        path.lineTo(20, 34)
        path.lineTo(6, 20)
        path.closeSubpath()
        p.drawPath(path)
        p.drawEllipse(QPointF(13.5, 13.5), 2.2, 2.2)
    elif name == "editor":
        p.drawRoundedRect(QRectF(5, 7, 30, 26), 3, 3)
        p.drawLine(QPointF(13, 25), QPointF(28, 12))
        p.drawLine(QPointF(24, 12), QPointF(28, 12))
        p.drawLine(QPointF(28, 12), QPointF(28, 16))
    elif name == "settings":
        p.drawEllipse(QPointF(20, 20), 6.5, 6.5)
        p.drawEllipse(QPointF(20, 20), 13.5, 13.5)
    elif name == "terminal":
        p.drawRoundedRect(QRectF(4, 7, 32, 26), 3, 3)
        p.drawLine(QPointF(11, 15), QPointF(16, 20))
        p.drawLine(QPointF(16, 20), QPointF(11, 25))
        p.drawLine(QPointF(20, 25), QPointF(29, 25))
    elif name == "play":
        path = QPainterPath()
        path.moveTo(12, 8)
        path.lineTo(31, 20)
        path.lineTo(12, 32)
        path.closeSubpath()
        p.drawPath(path)
    elif name == "stop":
        p.drawRoundedRect(QRectF(10, 10, 20, 20), 3, 3)
    elif name == "folder":
        path = QPainterPath()
        path.moveTo(5, 10)
        path.lineTo(15, 10)
        path.lineTo(19, 14)
        path.lineTo(35, 14)
        path.lineTo(35, 31)
        path.lineTo(5, 31)
        path.closeSubpath()
        p.drawPath(path)
    elif name == "sync":
        p.drawArc(QRectF(7, 7, 26, 26), 30 * 16, 140 * 16)
        p.drawArc(QRectF(7, 7, 26, 26), 210 * 16, 140 * 16)
        p.drawLine(QPointF(30, 13), QPointF(33, 8))
        p.drawLine(QPointF(10, 27), QPointF(7, 32))
    elif name == "trash":
        p.drawLine(QPointF(7, 11), QPointF(33, 11))
        p.drawLine(QPointF(15, 7), QPointF(25, 7))
        p.drawRoundedRect(QRectF(10, 11, 20, 23), 2, 2)
        p.drawLine(QPointF(16, 17), QPointF(16, 28))
        p.drawLine(QPointF(24, 17), QPointF(24, 28))
    else:
        p.drawEllipse(QPointF(20, 20), 11, 11)

    p.end()
    pm.setDevicePixelRatio(2.0)
    return QIcon(pm)
