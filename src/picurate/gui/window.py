"""Unified desktop workstation window for ``picurate gui``.

Hosts a single ``Project`` instance with shared lock coordination across five workspaces:
  1. Overview   (project status, sources, CLI pipeline launchers, GC/trash, history/rollback)
  2. Duplicates (duplicate group review)
  3. Culling    (criteria-driven filtering and manual triage)
  4. Tagging    (interactive caption configuration with live preview, tag update & export)
  5. Editor     (captions, crops, watermark fills, LaMa repair, dataset export)

Plus a clean MenuBar, slim left navigation rail, Welcome / Recent Projects launcher, unified Settings dialog,
and a persistent non-blocking bottom TaskDock with expandable live logs and SIGINT cancel.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt, QThreadPool
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..common.config import load_recent_projects, record_recent_project, resolve_siglip_backend
from ..curate.culling import CullingTab
from ..curate.duplicates import DuplicatesTab
from ..dataset_editor.window import Window as DatasetEditorWindow
from ..dedupe.keeping import Policy, load_policies
from ..dedupe.review import ReviewDB
from ..project.project import REVIEW, Project
from .overview import OverviewWorkspace
from .settings import SettingsDialog
from .tagging import TaggingWorkspace
from .tasks import TaskDock, TaskManager, TaskSpec
from .theme import ACCENT, TEXT_SECONDARY, icon

WORKSPACES: tuple[tuple[str, str, str], ...] = (
    ("overview", "Overview", "overview"),
    ("duplicates", "Duplicates", "duplicates"),
    ("culling", "Culling", "culling"),
    ("tagging", "Tagging", "tagging"),
    ("editor", "Editor", "editor"),
)


class WelcomeScreen(QWidget):
    """Displayed when ``picurate gui`` opens without a project directory."""

    new_project_requested = Signal = None  # populated below

    def __init__(self, on_new, on_open, on_open_path, parent: QWidget | None = None):
        super().__init__(parent)
        self._on_open_path = on_open_path

        outer = QVBoxLayout(self)
        outer.addStretch(1)

        card = QFrame()
        card.setObjectName("Card")
        card.setFixedWidth(560)
        box = QVBoxLayout(card)
        box.setContentsMargins(28, 26, 28, 26)
        box.setSpacing(14)

        title = QLabel("picurate")
        title.setObjectName("PageTitle")
        sub = QLabel("Deduplication, culling, tagging, and dataset editing in one workspace.")
        sub.setObjectName("Muted")
        sub.setWordWrap(True)
        box.addWidget(title)
        box.addWidget(sub)

        btn_row = QHBoxLayout()
        new_btn = QPushButton("New Project...")
        new_btn.setObjectName("Primary")
        new_btn.clicked.connect(on_new)
        open_btn = QPushButton("Open Project...")
        open_btn.clicked.connect(on_open)
        btn_row.addWidget(new_btn)
        btn_row.addWidget(open_btn)
        btn_row.addStretch(1)
        box.addLayout(btn_row)

        recent_lbl = QLabel("Recent Projects")
        recent_lbl.setObjectName("SectionTitle")
        box.addWidget(recent_lbl)

        self.recent_list = QListWidget()
        self.recent_list.setMinimumHeight(180)
        self.recent_list.itemActivated.connect(self._activated)
        box.addWidget(self.recent_list)

        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(card)
        row.addStretch(1)
        outer.addLayout(row)
        outer.addStretch(1)

        self.reload_recent()

    def reload_recent(self) -> None:
        self.recent_list.clear()
        recent = load_recent_projects()
        if not recent:
            placeholder = QListWidgetItem("No recent projects yet.")
            placeholder.setFlags(Qt.ItemFlag.NoItemFlags)
            self.recent_list.addItem(placeholder)
            return
        for path_str in recent:
            p = Path(path_str)
            exists = (p / "project.json").is_file()
            label = f"{p.name}   ({path_str})" if exists else f"{p.name} [missing]   ({path_str})"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, path_str)
            if not exists:
                item.setForeground(Qt.GlobalColor.gray)
            self.recent_list.addItem(item)

    def _activated(self, item: QListWidgetItem) -> None:
        path = item.data(Qt.ItemDataRole.UserRole)
        if path:
            self._on_open_path(path)


class PicurateWindow(QMainWindow):
    """Unified desktop shell owning one ``Project`` and coordinating all five workspaces and background CLI tasks."""

    def __init__(
        self,
        project_dir: str | Path | None = None,
        *,
        policies: dict[str, Policy] | None = None,
        prefetch: int = 3,
        native_model_dir: str | None = None,
        native_isa: str | None = None,
        native_endpoint: str | None = None,
        initial_workspace: str = "overview",
    ):
        super().__init__()
        self.policies = policies or load_policies()
        self.prefetch = prefetch
        self.cli_native_model_dir = native_model_dir
        self.cli_native_isa = native_isa
        self.cli_native_endpoint = native_endpoint

        self.project: Project | None = None
        self.review: ReviewDB | None = None
        self.duplicates: DuplicatesTab | None = None
        self.culling: CullingTab | None = None
        self._suspended_locks: list[str] = []

        self.setWindowTitle("picurate")
        self.resize(1540, 960)

        self.task_manager = TaskManager(self)
        self.task_manager.task_finished.connect(self._on_task_finished)

        self._build_menubar()
        self._build_body()

        if project_dir is not None:
            self.open_project_path(Path(project_dir), initial_workspace=initial_workspace)
        else:
            self._show_welcome()

    # -- construction ------------------------------------------------------------------------------------------------

    def _build_menubar(self) -> None:
        bar = self.menuBar()

        # File menu
        file_menu = bar.addMenu("&File")
        self._menu_action(file_menu, "New Project...", self.new_project, "Ctrl+N")
        self._menu_action(file_menu, "Open Project...", self.open_project_dialog, "Ctrl+O")
        self.recent_menu = QMenu("Recent Projects", self)
        file_menu.addMenu(self.recent_menu)
        self._rebuild_recent_menu()
        file_menu.addSeparator()
        self.act_import = self._menu_action(file_menu, "Import Images...", lambda: self.overview.open_import_dialog())
        self.act_sync = self._menu_action(file_menu, "Sync Sources", lambda: self.overview.run_sync(), "F5")
        self.act_relink = self._menu_action(file_menu, "Relink Sources...", self._relink_sources)
        file_menu.addSeparator()
        self.act_close = self._menu_action(file_menu, "Close Project", self.close_project)
        self._menu_action(file_menu, "Quit", self.close, "Ctrl+Q")

        # Pipeline menu (exposes all major CLI workflows cleanly)
        pipe_menu = bar.addMenu("&Pipeline")
        self.pipe_actions: list[QAction] = [
            self._menu_action(pipe_menu, "Run Dedupe...", lambda: self.overview.open_dedupe_dialog()),
            self._menu_action(pipe_menu, "Update Embeddings DB...", lambda: self.overview.open_update_db_dialog()),
            self._menu_action(pipe_menu, "Dedupe Incoming Folder...", lambda: self.overview.open_dedupe_import_dialog()),
            self._menu_action(pipe_menu, "Calibrate Threshold...", lambda: self.overview.open_calibrate_dialog()),
        ]
        pipe_menu.addSeparator()
        self.pipe_actions.extend(
            [
                self._menu_action(pipe_menu, "Tag Update...", lambda: self.overview.open_tag_update_dialog()),
                self._menu_action(pipe_menu, "Export Captions...", lambda: self.tagging._open_export_dialog()),
            ]
        )
        pipe_menu.addSeparator()
        self.pipe_actions.append(self._menu_action(pipe_menu, "Trash Excluded && GC...", lambda: self.overview.open_gc_dialog()))

        # View menu
        view_menu = bar.addMenu("&View")
        for idx, (key, label, _ic) in enumerate(WORKSPACES, start=1):
            self._menu_action(view_menu, label, lambda _=False, k=key: self.select_workspace(k), f"Ctrl+{idx}")
        view_menu.addSeparator()
        self._menu_action(
            view_menu,
            "Toggle Task Logs",
            lambda: self.task_dock.set_drawer_visible(not self.task_dock.drawer.isVisible()),
            "Ctrl+`",
        )

        # Settings menu
        settings_menu = bar.addMenu("&Settings")
        self._menu_action(settings_menu, "Inference Backend && Project Settings...", self.open_settings, "Ctrl+,")

    def _menu_action(self, menu: QMenu, text: str, fn, shortcut: str | None = None) -> QAction:
        act = QAction(text, self)
        act.triggered.connect(fn)
        if shortcut:
            act.setShortcut(QKeySequence(shortcut))
        menu.addAction(act)
        return act

    def _rebuild_recent_menu(self) -> None:
        self.recent_menu.clear()
        recent = load_recent_projects()
        if not recent:
            empty = QAction("(No recent projects)", self)
            empty.setEnabled(False)
            self.recent_menu.addAction(empty)
            return
        for path_str in recent:
            p = Path(path_str)
            act = QAction(f"{p.name}  ({path_str})", self)
            act.triggered.connect(lambda _=False, target=path_str: self.open_project_path(Path(target)))
            self.recent_menu.addAction(act)

    def _build_body(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        main_row = QHBoxLayout()
        main_row.setContentsMargins(0, 0, 0, 0)
        main_row.setSpacing(0)

        # Left navigation rail
        self.rail = QWidget()
        self.rail.setObjectName("NavRail")
        self.rail.setFixedWidth(84)
        rail_box = QVBoxLayout(self.rail)
        rail_box.setContentsMargins(0, 8, 0, 8)
        rail_box.setSpacing(2)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.nav_buttons: dict[str, QToolButton] = {}
        for key, label, ic_name in WORKSPACES:
            btn = QToolButton()
            btn.setObjectName("NavButton")
            btn.setText(label)
            btn.setIcon(icon(ic_name, TEXT_SECONDARY, 20))
            btn.setIconSize(QSize(22, 22))
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            btn.setCheckable(True)
            btn.setFixedWidth(84)
            btn.clicked.connect(lambda _=False, k=key: self.select_workspace(k))
            self.nav_group.addButton(btn)
            self.nav_buttons[key] = btn
            rail_box.addWidget(btn)

        rail_box.addStretch(1)

        settings_btn = QToolButton()
        settings_btn.setObjectName("NavButton")
        settings_btn.setText("Settings")
        settings_btn.setIcon(icon("settings", TEXT_SECONDARY, 20))
        settings_btn.setIconSize(QSize(20, 20))
        settings_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        settings_btn.setFixedWidth(84)
        settings_btn.clicked.connect(self.open_settings)
        rail_box.addWidget(settings_btn)

        main_row.addWidget(self.rail)

        # Workspace stack
        self.stack = QStackedWidget()
        main_row.addWidget(self.stack, 1)

        self.welcome = WelcomeScreen(self.new_project, self.open_project_dialog, lambda p: self.open_project_path(Path(p)))
        self.overview = OverviewWorkspace()
        self.overview.run_task_requested.connect(self.run_task)
        self.overview.navigate_requested.connect(self.select_workspace)
        self.overview.relink_requested.connect(self._relink_sources)

        self.duplicates_host = QWidget()
        self.duplicates_layout = QVBoxLayout(self.duplicates_host)
        self.duplicates_layout.setContentsMargins(0, 0, 0, 0)

        self.culling_host = QWidget()
        self.culling_layout = QVBoxLayout(self.culling_host)
        self.culling_layout.setContentsMargins(0, 0, 0, 0)

        self.tagging = TaggingWorkspace()
        self.tagging.run_task_requested.connect(self.run_task)
        self.tagging.config_saved.connect(self._on_tag_config_saved)

        self.editor = DatasetEditorWindow(embedded=True)

        self.pages: dict[str, QWidget] = {
            "welcome": self.welcome,
            "overview": self.overview,
            "duplicates": self.duplicates_host,
            "culling": self.culling_host,
            "tagging": self.tagging,
            "editor": self.editor,
        }
        for page in self.pages.values():
            self.stack.addWidget(page)

        root.addLayout(main_row, 1)

        # Bottom persistent TaskDock
        self.task_dock = TaskDock(self.task_manager, self)
        root.addWidget(self.task_dock)

    # -- project lifecycle -------------------------------------------------------------------------------------------

    def _set_project_actions_enabled(self, enabled: bool) -> None:
        for act in (self.act_import, self.act_sync, self.act_relink, self.act_close, *self.pipe_actions):
            act.setEnabled(enabled)
        for btn in self.nav_buttons.values():
            btn.setEnabled(enabled)

    def _show_welcome(self) -> None:
        self._set_project_actions_enabled(False)
        self.welcome.reload_recent()
        self.stack.setCurrentWidget(self.welcome)
        self.setWindowTitle("picurate")
        self.task_dock.set_idle_text("No project open")

    def new_project(self) -> None:
        if self.task_manager.is_running:
            QMessageBox.warning(self, "Task Running", "Wait for or cancel the running background task first.")
            return
        directory = QFileDialog.getExistingDirectory(self, "Select an empty project directory")
        if directory:
            self.open_project_path(Path(directory), create=True)

    def open_project_dialog(self) -> None:
        if self.task_manager.is_running:
            QMessageBox.warning(self, "Task Running", "Wait for or cancel the running background task first.")
            return
        directory = QFileDialog.getExistingDirectory(self, "Open project directory")
        if directory:
            self.open_project_path(Path(directory))

    def open_project_path(self, directory: Path, *, create: bool = False, initial_workspace: str = "overview") -> None:
        if self.task_manager.is_running:
            QMessageBox.warning(self, "Task Running", "Wait for or cancel the running background task first.")
            return
        if self.project is not None and not self.editor.save():
            return
        try:
            proj = Project(directory, create=create)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Cannot Open Project", str(exc))
            return
        try:
            proj.lock("project")
        except ValueError as exc:
            proj.close()
            QMessageBox.warning(self, "Project Locked", str(exc))
            return

        if not self.close_project():
            proj.close()
            return
        self.project = proj
        try:
            record_recent_project(proj.directory)
        except OSError:
            pass
        self._rebuild_recent_menu()
        self.setWindowTitle(f"{proj.directory.name} - picurate")
        self._set_project_actions_enabled(True)

        self.overview.set_project(proj)
        self._mount_duplicates()
        self._mount_culling()
        self.tagging.set_project(proj)
        self.editor.attach_shared_project(proj)

        self.select_workspace(initial_workspace if initial_workspace in self.nav_buttons else "overview")
        self.task_dock.set_idle_text(f"Ready: {proj.directory.name} ({len(proj.items):,} images)")

    def close_project(self) -> bool:
        if self.task_manager.is_running:
            QMessageBox.warning(self, "Task Running", "Wait for or cancel the running background task first.")
            return False
        if self.project is None:
            return True
        if not self.editor.save():
            return False
        self.editor.attach_shared_project(None)
        self._unmount_duplicates()
        self._unmount_culling()
        self.overview.set_project(None)
        self.tagging.set_project(None)
        self.project.close()
        self.project = None
        self._show_welcome()
        return True

    def _clear_layout(self, layout: QVBoxLayout) -> None:
        while layout.count():
            child = layout.takeAt(0)
            w = child.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()

    def _unmount_duplicates(self) -> None:
        if self.duplicates is not None:
            self.duplicates.shutdown()
            self.duplicates = None
        if self.review is not None:
            self.review.close()
            self.review = None
        if self.project is not None:
            self.project.unlock("review", force=True)
        self._clear_layout(self.duplicates_layout)

    def _mount_duplicates(self) -> None:
        self._unmount_duplicates()
        if self.project is None:
            return
        rev_path = self.project.directory / REVIEW
        if not rev_path.exists():
            empty = QWidget()
            box = QVBoxLayout(empty)
            box.addStretch(1)
            lbl = QLabel("No duplicate groups yet.")
            lbl.setObjectName("PageTitle")
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            sub = QLabel("Run Dedupe to encode images and find duplicate groups.")
            sub.setObjectName("Muted")
            sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
            btn = QPushButton("Run Dedupe...")
            btn.setObjectName("Primary")
            btn.setFixedWidth(180)
            btn.clicked.connect(self.overview.open_dedupe_dialog)
            row = QHBoxLayout()
            row.addStretch(1)
            row.addWidget(btn)
            row.addStretch(1)
            box.addWidget(lbl)
            box.addWidget(sub)
            box.addSpacing(12)
            box.addLayout(row)
            box.addStretch(1)
            self.duplicates_layout.addWidget(empty)
            return
        try:
            self.project.lock("review")
            self.review = ReviewDB(str(rev_path))
        except ValueError as exc:
            self.project.unlock("review", force=True)
            lbl = QLabel(f"Cannot open review database: {exc}")
            lbl.setMargin(24)
            self.duplicates_layout.addWidget(lbl)
            return
        self.duplicates = DuplicatesTab(self.project, self.review, policies=self.policies, prefetch=self.prefetch)
        self.duplicates.run_dedupe_requested.connect(self.overview.open_dedupe_dialog)
        self.duplicates_layout.addWidget(self.duplicates)

    def _unmount_culling(self) -> None:
        if self.culling is not None:
            self.culling.shutdown()
            self.culling = None
        self._clear_layout(self.culling_layout)

    def _mount_culling(self) -> None:
        self._unmount_culling()
        if self.project is None:
            return
        try:
            resolved = resolve_siglip_backend(
                self.project.directory,
                native_model_dir=self.cli_native_model_dir,
                native_endpoint=self.cli_native_endpoint,
                native_isa=self.cli_native_isa,
            )
            n_dir, n_isa, n_ep = resolved.native_model_dir, resolved.native_isa, resolved.native_endpoint
        except ValueError:
            n_dir, n_isa, n_ep = self.cli_native_model_dir, self.cli_native_isa or "auto", self.cli_native_endpoint
        self.culling = CullingTab(
            self.project,
            native_model_dir=n_dir,
            native_isa=n_isa,
            native_endpoint=n_ep,
        )
        self.culling.edit_image_requested.connect(self.jump_to_editor)
        self.culling_layout.addWidget(self.culling)

    # -- navigation & settings ---------------------------------------------------------------------------------------

    def select_workspace(self, key: str) -> None:
        if self.project is None or key not in self.nav_buttons:
            return
        # Save pending editor changes whenever leaving Editor
        if self.stack.currentWidget() is self.editor and key != "editor":
            if not self.editor.save():
                self.nav_buttons["editor"].setChecked(True)
                return
        btn = self.nav_buttons[key]
        btn.setChecked(True)
        for k, b in self.nav_buttons.items():
            ic_name = dict((wk, ic) for wk, _, ic in WORKSPACES)[k]
            b.setIcon(icon(ic_name, ACCENT if k == key else TEXT_SECONDARY, 20))
        self.stack.setCurrentWidget(self.pages[key])
        if key == "overview":
            self.overview.refresh()
        elif key == "culling" and self.culling is not None:
            self.culling.activate()
        elif key == "tagging":
            self.tagging.refresh()

    def jump_to_editor(self, item_id: bytes) -> None:
        self.select_workspace("editor")
        self.editor.select_item(item_id)

    def open_settings(self) -> None:
        dlg = SettingsDialog(self.project, self)
        dlg.settings_saved.connect(self._on_settings_saved)
        dlg.exec()

    def _on_settings_saved(self) -> None:
        if self.project is None:
            return
        self.overview.refresh()
        # Re-mount Culling so new backend config applies cleanly on next activation
        self._mount_culling()
        if self.stack.currentWidget() is self.culling_host and self.culling is not None:
            self.culling.activate()
        # Sync editor caption completion settings
        self.editor.spaces.blockSignals(True)
        self.editor.escape.blockSignals(True)
        self.editor.spaces.setChecked(self.project.settings.get("spaces", True))
        self.editor.escape.setChecked(self.project.settings.get("escape", False))
        self.editor.spaces.blockSignals(False)
        self.editor.escape.blockSignals(False)
        self.editor.caption.spaces = self.project.settings.get("spaces", True)
        self.editor.caption.escape = self.project.settings.get("escape", False)

    def _on_tag_config_saved(self) -> None:
        self.overview.refresh()
        if self.project is not None:
            self.editor.rebuild_items()

    def _relink_sources(self) -> None:
        if self.project is None:
            return
        self.editor.relink_sources()
        self.overview.refresh()

    # -- background CLI task execution with lock handoff -------------------------------------------------------------

    def run_task(self, spec: TaskSpec) -> None:
        if self.task_manager.is_running:
            QMessageBox.information(self, "Task Busy", "Another background task is already running.")
            return
        if self.project is not None:
            if not self.editor.save():
                return
            self._suspended_locks = list(spec.locks)
            if "review" in spec.locks:
                self._unmount_duplicates()
            if "project" in spec.locks:
                self.project.unlock("project", force=True)
            if "tags" in spec.locks:
                self.project.unlock("tags", force=True)

        for key in spec.affects:
            if key in self.pages and key != "overview":
                self.pages[key].setEnabled(False)

        if "calibrate" in spec.cli_args or "--dry-run" in spec.cli_args:
            self.task_dock.set_drawer_visible(True)

        self.task_manager.start(spec)

    def _on_task_finished(self, spec: TaskSpec, _exit_code: int, _cancelled: bool) -> None:
        for key in self.pages:
            self.pages[key].setEnabled(True)
        if self.project is not None:
            if "project" in self._suspended_locks:
                try:
                    self.project.lock("project")
                except ValueError:
                    pass
                self.project.reload_from_disk()
            self._suspended_locks = []

            if "overview" in spec.affects:
                self.overview.refresh()
            if "duplicates" in spec.affects:
                self._mount_duplicates()
            if "culling" in spec.affects:
                self._mount_culling()
                if self.stack.currentWidget() is self.culling_host and self.culling is not None:
                    self.culling.activate()
            if "tagging" in spec.affects:
                self.tagging.refresh()
            if "editor" in spec.affects:
                self.editor.attach_shared_project(self.project)

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.task_manager.is_running:
            choice = QMessageBox.question(
                self,
                "Task Running",
                "A background task is still running. Cancel it and quit?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if choice != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.task_manager.terminate_immediately()
        if not self.editor.shutdown_embedded():
            event.ignore()
            return
        if not self.close_project():
            event.ignore()
            return
        # The application ends after this window. A job thread that still runs Python code then, for example a
        # backend probe of the Settings dialog, would use Qt objects while they are destroyed.
        for pool in self.findChildren(QThreadPool):
            pool.waitForDone()
        super().closeEvent(event)
