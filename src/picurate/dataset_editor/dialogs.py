"""Modal dialogs (help, inference settings, import picker, export options) for the Dataset Editor."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QSpinBox,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ..common.images import PathFilter
from .inference import MODEL_DEFAULTS

HELP_HTML = """
<h2>Keyboard Shortcuts</h2>
<h3>General</h3>
<table cellspacing="8">
<tr><td><b>F1</b></td><td>Open this help</td></tr>
<tr><td><b>Ctrl+N</b></td><td>New project</td></tr>
<tr><td><b>Ctrl+O</b></td><td>Open project</td></tr>
<tr><td><b>Ctrl+S</b></td><td>Save edit records</td></tr>
<tr><td><b>Z / X</b></td><td>Previous / next image</td></tr>
<tr><td><b>Alt+Left / Alt+Right</b></td><td>Previous / next image (also while editing text)</td></tr>
<tr><td><b>C</b></td><td>Cycle Unreviewed → Approved → Skipped</td></tr>
<tr><td><b>E</b></td><td>Cycle exclusion: automatic → force keep → force exclude</td></tr>
<tr><td><b>A / S</b></td><td>Crop / Watermark Fill mode; exit Preview</td></tr>
<tr><td><b>D</b></td><td>Toggle Preview</td></tr>
<tr><td><b>F</b></td><td>Focus the caption editor</td></tr>
</table>
<p>Z, X, C, A, S, D and F are disabled in text and numeric inputs.</p>
<h3>Image canvas</h3>
<table cellspacing="8">
<tr><td><b>Wheel up / down</b></td><td>Previous / next image</td></tr>
<tr><td><b>Ctrl+wheel</b></td><td>Zoom in / out</td></tr>
<tr><td><b>Space+left drag</b></td><td>Pan (middle-button drag also works)</td></tr>
<tr><td><b>Arrow keys</b></td><td>Move the crop by 1 pixel in Crop mode</td></tr>
<tr><td><b>Shift+arrow keys</b></td><td>Move the crop by 10 pixels</td></tr>
</table>
<p>Click Preview to toggle the output view. Click it again to return to the previous tool.
Image undo/redo is available through the Undo Image / Redo buttons.</p>
<h3>Caption editor</h3>
<table cellspacing="8">
<tr><td><b>Ctrl+R</b></td><td>Show completion candidates</td></tr>
<tr><td><b>Tab</b></td><td>Accept the selected completion; with the list closed, open it (never a tab character)</td></tr>
<tr><td><b>Up / Down</b></td><td>Select a candidate when the list is open</td></tr>
<tr><td><b>Enter</b></td><td>Insert a newline; never accept a completion</td></tr>
<tr><td><b>Comma</b></td><td>Insert a comma and end completion</td></tr>
<tr><td><b>Esc</b></td><td>Dismiss completion; if already closed, return focus to the image canvas</td></tr>
<tr><td><b>Ctrl+W</b></td><td>Delete the preceding word</td></tr>
<tr><td><b>Ctrl+U / Ctrl+K</b></td><td>Delete to the start / end of the line</td></tr>
<tr><td><b>Ctrl+Z</b></td><td>Undo a text edit</td></tr>
<tr><td><b>Ctrl+A / C / X / V</b></td><td>Select all / copy / cut / paste</td></tr>
</table>
<p>Ctrl+W/U/K delete the selection if there is one. Selecting a tag or placing the caret
inside it highlights its other duplicates in yellow. Manual text is never auto-corrected.</p>
"""


def create_help_dialog(parent: QWidget) -> QDialog:
    dialog = QDialog(parent)
    dialog.setWindowTitle("Help — Keyboard Shortcuts")
    dialog.resize(680, 640)
    layout = QVBoxLayout(dialog)
    browser = QTextBrowser()
    browser.setHtml(HELP_HTML)
    layout.addWidget(browser)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    return dialog


def prompt_inference_settings(parent: QWidget, current_settings: dict) -> tuple[dict | None, str | None]:
    """Show the inference settings dialog. Returns ``(new_settings, error_message)``."""
    current = {**MODEL_DEFAULTS, **current_settings}
    dialog = QDialog(parent)
    dialog.setWindowTitle("Project Settings — Inference")
    form = QFormLayout(dialog)
    backend = QComboBox()
    backend.addItems(["Hi-SAM", "SAM-TS", "SAM 2.1", "Manual"])
    backend.setCurrentText(current["mask_backend"])
    form.addRow("Default mask backend", backend)
    devices = []
    for key, label in (("mask_device", "Mask device"), ("lama_device", "LaMa device")):
        combo = QComboBox()
        combo.setEditable(True)
        combo.addItems(["Auto", "CPU", "cuda:0", "cuda:1"])
        combo.setCurrentText(current[key])
        form.addRow(label, combo)
        devices.append(combo)
    expansion = QSpinBox()
    expansion.setRange(-20, 30)
    expansion.setValue(current["expansion"])
    context = QSpinBox()
    context.setRange(0, 2048)
    context.setValue(current["context"])
    offline = QCheckBox("Use cached models only (no downloads)")
    offline.setChecked(current["offline"])
    form.addRow("Default mask expansion (px)", expansion)
    form.addRow("LaMa context padding (px)", context)
    form.addRow(offline)
    form.addRow(
        QLabel(
            "Weights use Hugging Face's shared cache. Models load on first use.\n"
            "Explicit CUDA never silently falls back to CPU. Existing repairs stay unchanged."
        )
    )
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    form.addRow(buttons)
    if not dialog.exec():
        return None, None
    values = [widget.currentText().strip() for widget in devices]
    if any(value not in ("Auto", "CPU") and not (value.startswith("cuda:") and value[5:].isdigit()) for value in values):
        return None, "Device must be Auto, CPU, or cuda:N"
    return (
        dict(
            mask_backend=backend.currentText(),
            mask_device=values[0],
            lama_device=values[1],
            expansion=expansion.value(),
            context=context.value(),
            offline=offline.isChecked(),
        ),
        None,
    )


def prompt_import_images(parent: QWidget, on_error) -> tuple[list[str], bool, list[tuple[str, str]]] | None:
    """Prompt the user to choose a folder (with optional rsync-style filters) or files to import."""
    choice = QMessageBox(parent)
    choice.setWindowTitle("Import Images")
    choice.setText("Import external images and copy their current captions into this project.")
    subfolders = QCheckBox("Include subfolders")
    choice.setCheckBox(subfolders)
    folder = choice.addButton("Folder…", QMessageBox.ButtonRole.AcceptRole)
    files = choice.addButton("Image files…", QMessageBox.ButtonRole.AcceptRole)
    choice.addButton(QMessageBox.StandardButton.Cancel)
    choice.exec()
    filters: list[tuple[str, str]] = []
    if choice.clickedButton() == folder:
        directory = QFileDialog.getExistingDirectory(parent, "Import image folder")
        paths = [directory] if directory else []
        while paths:
            text, ok = QInputDialog.getMultiLineText(
                parent,
                "Import filters",
                "Optional rsync-style rules, one per line, first match wins:\n"
                "- *_draft.png    exclude by name\n+ */    then + *.png    then - *    only PNG files\n"
                "- /raw/    a directory at the top of the folder",
            )
            if not ok:
                return None
            try:
                filters = [PathFilter.parse(line) for line in text.splitlines() if line.strip()]
                break
            except ValueError as error:
                on_error(error)
    elif choice.clickedButton() == files:
        paths, _ = QFileDialog.getOpenFileNames(
            parent, "Import images", "", "Images (*.png *.jpg *.jpeg *.webp *.bmp *.PNG *.JPG *.JPEG *.WEBP *.BMP)"
        )
    else:
        return None
    if not paths:
        return None
    return paths, subfolders.isChecked(), filters


def prompt_export_options(parent: QWidget, output_dir: Path, current_format: str) -> tuple[str, int] | None:
    """Prompt for export format and scope index. Returns ``(fmt, scope_index)`` or ``None`` if cancelled."""
    dialog = QDialog(parent)
    dialog.setWindowTitle("Batch Export")
    form = QFormLayout(dialog)
    form.addRow("Output directory", QLabel(str(output_dir)))
    fmt = QComboBox()
    fmt.addItems(["PNG", "WEBP"])
    fmt.setCurrentText(current_format)
    form.addRow("Format (lossless)", fmt)
    scope = QComboBox()
    scope.addItems(["All (except skip)", "Approved only", "Current image"])
    form.addRow("Scope", scope)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    form.addRow(buttons)
    if not dialog.exec():
        return None
    return fmt.currentText(), scope.currentIndex()
