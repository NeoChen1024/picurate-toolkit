"""The Duplicates tab: group list, comparison canvas, member panel and the decisions about the project's duplicate
groups (``review.sqlite``). Nothing is moved from here; the losers of decided groups count as excluded."""

from __future__ import annotations

import itertools
import logging
from collections.abc import Callable

import humanize
from PySide6.QtCore import QEvent, QSize, Qt, QThreadPool, Signal
from PySide6.QtGui import QAction, QActionGroup, QBrush, QColor, QIcon, QImage, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTextBrowser,
    QTextEdit,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from ..dedupe.keeping import Policy, load_policies
from ..dedupe.review import STATUSES, GroupRow, MemberRow, ReviewDB
from ..project.project import Project
from .canvas import CompareCanvas
from .jobs import LRU, Job, diff_images, load_image, qimage, thumbnail
from .models import GROUP_ROLE, STATUS_BADGES, BadgeDelegate, ElidedLabel, GroupListModel

logger = logging.getLogger(__name__)

THUMB = (96, 96)
FILTERS = (
    "all",
    "pending",
    "decided",
    "skipped",
    "stale",
    "compression only",
    "pixel differences",
    "keeps nothing",
    "discarded",
    "in the trash",
)
TRASH_FILTER = "in the trash"  # groups with fewer than two members left outside the project's trash; hidden otherwise
PIXEL_FILTERS = {"compression only": "same", "pixel differences": "different"}  # any status but stale
KEEP_FILTERS = {"keeps nothing": {"keeps_nothing": True}, "discarded": {"discarded": True}}  # any status but stale


class DuplicatesTab(QWidget):
    """The duplicate groups of one project. The caller holds the project's review lock."""

    run_dedupe_requested = Signal()

    def __init__(self, project: Project, review: ReviewDB, *, policies: dict[str, Policy] | None = None, prefetch: int = 3):
        super().__init__()
        self.project = project
        self.review = review
        self.roots = {source: str(path) for source, path in project.sources.items()}
        self.policies = policies or load_policies()
        self.policy = self.policies.get(self.review.get_meta("policy") or "highest-quality") or next(iter(self.policies.values()))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # Two pools: whatever the current group needs (its images, its diff, thumbnails) never queues behind
        # prefetch reads, which on a network share can take seconds each.
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(4)
        self.prefetch_pool = QThreadPool(self)
        self.prefetch_pool.setMaxThreadCount(3)
        self.prefetch_depth = prefetch
        # Current pair, the previous one, and the prefetched pairs ahead (5000x3000 is ~100 MB per entry).
        self.images: LRU = LRU(2 * (prefetch + 2))  # path -> (PIL image, QImage)
        self.diffs: LRU = LRU(prefetch + 2)  # (path_a, path_b) -> (overlay QImage, plain QImage)
        self.thumbs: LRU = LRU(300)  # path -> QPixmap
        self.pending_loads: set[str] = set()
        self.loading: dict[str, Job] = {}  # full images in flight or queued, by path
        self.diffing: set[tuple[str, str]] = set()  # diffs in flight
        self.prefetch_pairs: list[tuple[str, str | None]] = []
        self.direction = 1  # last navigation direction, prefetch goes this way
        self.pending_only = False
        self.shown: tuple[str, str | None] | None = None

        self.current: GroupRow | None = None
        self.members: list[MemberRow] = []
        self.exclusion_marks: dict[bytes, str] = {}
        self.a = 0
        self.b = 1
        self.trashed_groups = 0

        self._build_toolbar()
        self._build_panes()
        self._build_statusbar()
        app = QApplication.instance()
        assert app is not None
        app.installEventFilter(self)
        self.reload_groups()

    # -- construction ------------------------------------------------------------------------------------------------

    def _action(self, toolbar: QToolBar, label: str, fn: Callable, shortcut: str | None = None, checkable: bool = False) -> QAction:
        action = QAction(label, self)
        action.triggered.connect(fn)
        if shortcut:
            action.setShortcut(QKeySequence(shortcut))
        action.setCheckable(checkable)
        toolbar.addAction(action)
        return action

    def _build_toolbar(self) -> None:
        bar = QToolBar()
        bar.setMovable(False)
        self.layout().addWidget(bar)
        bar.addWidget(QLabel(" Show "))
        self.filter = QComboBox()
        self.filter.addItems(FILTERS)
        self.filter.setCurrentText("all")
        self.filter.currentTextChanged.connect(lambda _: self.reload_groups())
        bar.addWidget(self.filter)
        bar.addWidget(QLabel(" Policy "))
        self.policy_box = QComboBox()
        for name, policy in self.policies.items():
            self.policy_box.addItem(name)
            self.policy_box.setItemData(self.policy_box.count() - 1, policy.description or name, Qt.ItemDataRole.ToolTipRole)
        self.policy_box.setCurrentText(self.policy.name)
        self.policy_box.setToolTip("Keeping policy used by Policy pick (P); remembered in the review database")
        self.policy_box.currentTextChanged.connect(self._policy_chosen)
        bar.addWidget(self.policy_box)
        bar.addSeparator()
        self.mode_group = QActionGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_actions: dict[str, QAction] = {}
        for label, mode in (("Side by side", "side"), ("Flip", "flip"), ("Diff", "diff")):
            action = self._action(bar, label, lambda checked=False, m=mode: self.canvas.set_mode(m), checkable=True)
            self.mode_group.addAction(action)
            self.mode_actions[mode] = action
        self.mode_actions["side"].setChecked(True)
        bar.addSeparator()
        self.zoom_group = QActionGroup(self)
        self.zoom_group.setExclusive(True)
        self.zoom_group.setExclusionPolicy(QActionGroup.ExclusionPolicy.ExclusiveOptional)  # neither is checked after a manual zoom
        # Clicking the depressed button would release it (ExclusiveOptional); the handlers re-assert the state.
        self.zoom_actions = {
            "fit": self._action(bar, "Fit", lambda: (self.canvas.fit(), self._zoom_changed("fit")), checkable=True),
            "actual": self._action(bar, "100%", lambda: (self.canvas.actual_size(), self._zoom_changed("actual")), checkable=True),
        }
        for action in self.zoom_actions.values():
            self.zoom_group.addAction(action)
        self.zoom_actions["fit"].setChecked(True)
        bar.addSeparator()
        self._action(bar, "Prev (Z)", lambda: self.navigate(-1), "Alt+Left")
        self._action(bar, "Next (X)", lambda: self.navigate(1), "Alt+Right")
        self._action(bar, "Policy pick (P)", self.reset_pending_to_policy)
        self._action(bar, "Re-run Dedupe...", self.run_dedupe_requested.emit)
        bar.addSeparator()
        self._action(bar, "Help", self.show_help, "F1")

    def _build_panes(self) -> None:
        self.groups_model = GroupListModel()
        self.group_list = QListView()
        self.group_list.setModel(self.groups_model)
        self.group_list.setItemDelegate(BadgeDelegate(self.group_list))
        self.group_list.setUniformItemSizes(True)
        self.group_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.group_list.setMinimumWidth(170)
        self.group_list.setMaximumWidth(320)
        self.group_list.selectionModel().currentChanged.connect(self._group_selected)

        self.canvas = CompareCanvas()
        self.canvas.navigate.connect(self.navigate)
        self.canvas.mode_changed.connect(self._mode_changed)
        self.canvas.zoom_changed.connect(self._zoom_changed)

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 10, 8)
        layout.setSpacing(6)
        self.group_label = QLabel("No group")
        self.group_label.setObjectName("SectionTitle")
        self.group_label.setWordWrap(True)
        layout.addWidget(self.group_label)
        sub_lbl = QLabel("Members · 1-9 = A · Shift+1-9 = B · checkbox = keep")
        sub_lbl.setObjectName("Muted")
        layout.addWidget(sub_lbl)
        self.member_list = QListWidget()
        self.member_list.setIconSize(QSize(*THUMB))
        self.member_list.setSpacing(4)
        self.member_list.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.member_list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        # Long paths keep both ends: the end is what tells same-named files from different sources apart.
        self.member_list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.member_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.member_list.itemChanged.connect(self._member_checked)
        self.member_list.itemClicked.connect(self._member_clicked)
        layout.addWidget(self.member_list, 1)
        self.edges_label = QLabel()
        self.edges_label.setObjectName("Muted")
        self.edges_label.setWordWrap(True)
        self.edges_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.edges_label)

        note_row = QHBoxLayout()
        note_row.addWidget(QLabel("Note (F)"))
        self.note = QLineEdit()
        self.note.setPlaceholderText("Optional reviewer note...")
        self.note.editingFinished.connect(self._note_edited)
        note_row.addWidget(self.note, 1)
        layout.addLayout(note_row)

        self.status_label = QLabel()
        layout.addWidget(self.status_label)

        # Clear decision action bar
        act_row1 = QHBoxLayout()
        act_row1.setSpacing(6)
        btn_only_a = QPushButton("Keep Only A (Shift+K)")
        btn_only_a.clicked.connect(self.keep_only_a)
        btn_keep_all = QPushButton("Keep All (Ctrl+A)")
        btn_keep_all.clicked.connect(self.keep_all)
        act_row1.addWidget(btn_only_a, 1)
        act_row1.addWidget(btn_keep_all, 1)
        layout.addLayout(act_row1)

        act_row2 = QHBoxLayout()
        act_row2.setSpacing(6)
        btn_decide = QPushButton("Decide & Next (Enter)")
        btn_decide.setObjectName("Primary")
        btn_decide.clicked.connect(self.decide_and_next)
        btn_discard = QPushButton("Discard (R)")
        btn_discard.setObjectName("Danger")
        btn_discard.clicked.connect(self.discard_and_next)
        btn_undo = QPushButton("Undo (U)")
        btn_undo.clicked.connect(self.undo)
        act_row2.addWidget(btn_decide, 2)
        act_row2.addWidget(btn_discard, 1)
        act_row2.addWidget(btn_undo)
        layout.addLayout(act_row2)

        split = QSplitter()
        split.addWidget(self.group_list)
        split.addWidget(self.canvas)
        split.addWidget(panel)
        split.setSizes([220, 880, 400])
        self.layout().addWidget(split, 1)

    def _build_statusbar(self) -> None:
        row = QHBoxLayout()
        row.setContentsMargins(6, 0, 6, 4)
        self.position_label = QLabel("Group 0 / 0")
        self.counts_label = QLabel()
        self.message_label = ElidedLabel()
        row.addWidget(self.position_label)
        row.addSpacing(12)
        row.addWidget(self.counts_label)
        row.addSpacing(12)
        row.addWidget(self.message_label, 1)
        self.layout().addLayout(row)
        self.message("Ready · nothing is moved here: the images a decided group does not keep count as excluded")

    # -- groups --------------------------------------------------------------------------------------------------------

    def reload_groups(self, select_id: int | None = None) -> None:
        """Re-read the group list for the current filter; keep (or set) the selection."""
        if select_id is None and self.current is not None:
            select_id = self.current.id
        status = self.filter.currentText()
        if status == TRASH_FILTER:
            groups = self.review.groups(STATUSES)
        elif status in PIXEL_FILTERS:
            groups = self.review.groups(None, pixel=PIXEL_FILTERS[status])
        elif status in KEEP_FILTERS:
            groups = self.review.groups(None, **KEEP_FILTERS[status])
        else:
            groups = self.review.groups(None if status == "all" else status)
        # Once gc has moved the losers to the trash (or they are gone), a group has nothing left to compare: those
        # are listed only under "in the trash", so stepping through the groups does not stop at every decided one.
        left = self._members_left()
        self.trashed_groups = sum(1 for n in left.values() if n < 2)
        groups = [g for g in groups if (left.get(g.id, 0) < 2) == (status == TRASH_FILTER)]
        self.groups_model.set_groups(groups)
        self._update_counts()
        row = self.groups_model.row_of(select_id) if select_id is not None else -1
        if row < 0 and groups:
            row = 0
        if row >= 0:
            self.group_list.setCurrentIndex(self.groups_model.index(row))
        else:
            self.current = None
            self.members = []
            self._show_members()
            self.canvas.clear()
            self.group_label.setText("No group")
            self.position_label.setText("Group 0 / 0")

    def _members_left(self) -> dict[int, int]:
        """Per group, how many members are still in the project and not in its trash."""
        items, trashed = self.project.items, self.project.trashed
        return {
            gid: sum(1 for i in members if i in items and i not in trashed) for gid, members in self.review.member_items().items()
        }

    def _update_counts(self) -> None:
        c = self.review.counts()
        excluded = self.review.excluded_count()
        trash = f" · {self.trashed_groups} groups in the trash" if self.trashed_groups else ""
        self.counts_label.setText(
            f"{c['pending']} pending · {c['decided']} decided · {c['skipped']} skipped · {excluded} images excluded as duplicates{trash}"
        )

    def navigate(self, delta: int, pending_only: bool = False) -> None:
        n = self.groups_model.rowCount()
        if n == 0:
            return
        row = self.group_list.currentIndex().row()
        self.direction, self.pending_only = (1 if delta > 0 else -1), pending_only
        if pending_only:
            candidates = range(row + 1, n) if delta > 0 else range(row - 1, -1, -1)
            for r in candidates:
                if self.groups_model.groups[r].status == "pending":
                    self.group_list.setCurrentIndex(self.groups_model.index(r))
                    return
            self.message("No more pending groups in this direction")
            return
        row = max(0, min(n - 1, row + delta))
        self.group_list.setCurrentIndex(self.groups_model.index(row))

    def _group_selected(self, index, previous) -> None:
        if not index.isValid():
            return
        group = index.data(GROUP_ROLE)
        if previous.isValid() and previous.row() != index.row():
            self.direction = 1 if index.row() > previous.row() else -1
        self.position_label.setText(f"Group {index.row() + 1:,} / {self.groups_model.rowCount():,}")
        self.show_group(group)

    def show_group(self, group: GroupRow) -> None:
        self.current = group
        self.members = self.review.members(group.id)
        self.exclusion_marks = self._exclusion_marks()
        keeps = [i for i, m in enumerate(self.members) if m.keep]
        self.a = keeps[0] if keeps else 0
        edges = self.review.edges(group.id)
        self.b = self._nearest(self.a, edges)
        self.note.blockSignals(True)
        self.note.setText(group.note)
        self.note.blockSignals(False)
        self._show_members()
        names = {m.item: str(i + 1) for i, m in enumerate(self.members)}
        pixels = self.review.edge_pixels(group.id)

        def edge_text(a: bytes, b: bytes, d: float) -> str:
            text = f"{names.get(a, '?')}–{names.get(b, '?')}: {d:.3f}"
            v = pixels.get((a, b))
            if v is None:
                return text
            if v.peak is not None:
                return text + f" ({'≈' if v.same else '≠'} px {v.peak:.1f})"
            return text + f" ({v.status})"

        self.edges_label.setText("  ".join(edge_text(a, b, d) for a, b, d in edges[:30]) + ("  …" if len(edges) > 30 else ""))
        self.edges_label.setToolTip(
            "Embedding distance per pair, then the pixel check: ≈ differs by compression only, ≠ has pixel differences; "
            "px is the largest local difference. It passes at 12 or less, and only when the rest of the picture carries "
            "comparable compression noise: a small px on an otherwise identical copy is a local edit"
        )
        self._refresh_group_label()
        self._request_images()
        self._prefetch()

    def _pair_of(self, group: GroupRow) -> tuple[str, str | None]:
        """The A/B files :meth:`show_group` would pick for ``group``, without touching the window state."""
        members = self.review.members(group.id)
        if not members:
            return "", None
        keeps = [i for i, m in enumerate(members) if m.keep]
        a = keeps[0] if keeps else 0
        b = self._nearest(a, self.review.edges(group.id), members)
        return self._file(members[a]), self._file(members[b]) if b != a else None

    def _prefetch(self) -> None:
        """Queue the full images of the next groups in the direction of travel, at low priority, and drop queued
        prefetches that are no longer ahead (the user turned around)."""
        row = self.group_list.currentIndex().row()
        rows = range(row + 1, self.groups_model.rowCount()) if self.direction > 0 else range(row - 1, -1, -1)
        if self.pending_only:
            rows = (r for r in rows if self.groups_model.groups[r].status == "pending")  # type: ignore[assignment]
        self.prefetch_pairs = [self._pair_of(self.groups_model.groups[r]) for r in itertools.islice(rows, self.prefetch_depth)]
        wanted = [p for pair in self.prefetch_pairs for p in pair if p]
        current = {self._file(self.members[self.a]), self._file(self.members[self.b])} if self.members else set()
        for path, job in list(self.loading.items()):
            if path not in wanted and path not in current and job.cancel():
                del self.loading[path]  # one that already started finishes and lands in the cache
        for path in wanted:
            self._load_image(path, self.prefetch_pool)
        self._prefetch_diffs()

    def _load_image(self, path: str, pool: QThreadPool) -> None:
        if path in self.images or path in self.loading:
            return

        def read(signals):
            im = load_image(path)
            return path, im, qimage(im)

        job = Job(read).connect(self._image_loaded, lambda error: self._image_failed(path, error))
        self.loading[path] = job
        pool.start(job)

    def _nearest(self, i: int, edges: list[tuple[bytes, bytes, float]], members: list[MemberRow] | None = None) -> int:
        """The member closest to member ``i`` by the stored edges (edges are sorted by distance), else another one."""
        members = self.members if members is None else members
        index = {m.item: k for k, m in enumerate(members)}
        me = members[i].item
        for a, b, _ in edges:
            if a == me and b in index:
                return index[b]
            if b == me and a in index:
                return index[a]
        return next((k for k in range(len(members)) if k != i), i)

    def _refresh_group_label(self) -> None:
        g = self.current
        if g is None:
            return
        label = STATUS_BADGES.get(g.status, STATUS_BADGES["pending"])[1]
        carried = f" · keeps carried over from group {g.carried_from}" if g.carried_from is not None else ""
        self.group_label.setText(f"Group {g.id}: {g.n} images · distances {g.min_distance:.3f} – {g.max_distance:.3f}{carried}")
        kept = sum(1 for m in self.members if m.keep)
        if g.discard:
            keeps = f"whole group discarded: all {len(self.members)} excluded once decided (R restores)"
        elif kept == 0:
            keeps = "keeps nothing: cannot be decided; tick a member, or R to discard the whole group"
        else:
            keeps = f"keeping {kept} of {len(self.members)}"
        self.status_label.setText(f"Status: {label} (C cycles) · {keeps}")

    # -- members -------------------------------------------------------------------------------------------------------

    def _file(self, m: MemberRow) -> str:
        """Where the member's image is now: in the project's trash once gc moved it there."""
        return str(self.project.source_path(m.item)) if m.item in self.project.items else m.file(self.roots)

    def _member_text(self, i: int) -> str:
        m = self.members[i]
        tag = "A" if i == self.a else "B" if i == self.b else " "
        dist = "" if m.distance_to_winner is None else f" · d={m.distance_to_winner:.3f}"
        size = humanize.naturalsize(m.size, binary=True)
        source = self.roots.get(m.source_id, "?")
        text = f"{i + 1} [{tag}] {m.path}\nin {source}\n{m.width}×{m.height} · {m.format} · {size}{dist}"
        return text + self.exclusion_marks.get(m.item, "")

    def _exclusion_marks(self) -> dict[bytes, str]:
        """What else decides about the members: a person (in the editor), or another decided group."""
        marks = {}
        states = self.project.exclusions([m.item for m in self.members])
        for m in self.members:
            state = states.get(m.item)
            if state is None:
                marks[m.item] = "\n⚠ no longer in the project"
                continue
            human = (state["exclusion"] or {}).get("decision")
            by = state["excluded_by"]
            if state["trashed"]:
                marks[m.item] = "\n🗑 in the project's trash"
            elif human == "exclude":
                marks[m.item] = f"\n✕ excluded by hand{': ' + by['reason'] if by and by.get('reason') else ''}"
            elif human == "keep":
                marks[m.item] = "\n✓ kept by hand"
            elif by is not None and self.current is not None and by["group"] != self.current.id:
                marks[m.item] = f"\n✕ excluded by group {by['group']}"
        return marks

    def _style_member_item(self, item: QListWidgetItem, i: int) -> None:
        m = self.members[i]
        if m.keep:
            item.setBackground(QBrush(QColor("#1f2e28")))
        elif i == self.a or i == self.b:
            item.setBackground(QBrush(QColor("#232934")))
        else:
            item.setBackground(QBrush(QColor("#1c1e22")))

    def _refresh_members(self) -> None:
        """Update labels and check boxes in place (never rebuild the list from inside one of its own signals)."""
        self.member_list.blockSignals(True)
        for i in range(min(self.member_list.count(), len(self.members))):
            item = self.member_list.item(i)
            item.setText(self._member_text(i))
            item.setCheckState(Qt.CheckState.Checked if self.members[i].keep else Qt.CheckState.Unchecked)
            self._style_member_item(item, i)
        self.member_list.blockSignals(False)

    def _show_members(self) -> None:
        self.member_list.blockSignals(True)
        self.member_list.clear()
        stale = self.current is not None and self.current.status == "stale"
        for i, m in enumerate(self.members):
            item = QListWidgetItem(self._member_text(i))
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | (Qt.ItemFlag(0) if stale else Qt.ItemFlag.ItemIsUserCheckable))
            item.setCheckState(Qt.CheckState.Checked if m.keep else Qt.CheckState.Unchecked)
            item.setData(Qt.ItemDataRole.UserRole, i)
            item.setToolTip(self._file(m))
            self._style_member_item(item, i)
            pix = self.thumbs.get(self._file(m))
            if pix is not None:
                item.setIcon(QIcon(pix))
            else:
                self._request_thumbnail(self._file(m))
            self.member_list.addItem(item)
        self.member_list.blockSignals(False)
        if 0 <= self.a < self.member_list.count():
            self.member_list.scrollToItem(self.member_list.item(self.a), QAbstractItemView.ScrollHint.PositionAtCenter)

    def _member_checked(self, item: QListWidgetItem) -> None:
        if self.current is None:
            return
        i = item.data(Qt.ItemDataRole.UserRole)
        keep = item.checkState() == Qt.CheckState.Checked
        if i is None or not (0 <= i < len(self.members)) or self.members[i].keep == keep:
            return  # itemChanged also fires for text/icon updates; only a real keep change is a decision
        self._decide(keeps={self.members[i].item: keep})

    def _member_clicked(self, item: QListWidgetItem | None) -> None:
        if item is None:
            return
        i = item.data(Qt.ItemDataRole.UserRole)
        if QApplication.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.set_b(i)
        else:
            self.set_a(i)

    def set_a(self, i: int) -> None:
        if 0 <= i < len(self.members) and i != self.a:
            if i == self.b:
                self.b = self.a
            self.a = i
            self._refresh_members()
            self._request_images()

    def set_b(self, i: int) -> None:
        if 0 <= i < len(self.members) and i != self.b:
            if i == self.a:
                self.a = self.b
            self.b = i
            self._refresh_members()
            self._request_images()

    # -- images --------------------------------------------------------------------------------------------------------

    def _request_thumbnail(self, path: str) -> None:
        if path in self.pending_loads:
            return
        self.pending_loads.add(path)

        def read(signals):
            return path, thumbnail(path, THUMB)

        self.pool.start(Job(read).connect(self._thumbnail_ready, lambda error, p=path: self._thumbnail_failed(p, error)))

    def _thumbnail_ready(self, result) -> None:
        path, image = result
        self.pending_loads.discard(path)
        self.thumbs.put(path, QPixmap.fromImage(image))
        self.member_list.blockSignals(True)  # setIcon emits itemChanged, which would look like a keep change
        try:
            for row in range(self.member_list.count()):
                item = self.member_list.item(row)
                if self.members and self._file(self.members[item.data(Qt.ItemDataRole.UserRole)]) == path:
                    pix = self.thumbs.get(path)
                    if pix is not None:
                        item.setIcon(QIcon(pix))
        finally:
            self.member_list.blockSignals(False)

    def _thumbnail_failed(self, path: str, error: str) -> None:
        self.pending_loads.discard(path)
        self.thumbs.put(path, QPixmap())
        self.message(f"Cannot read {path}: {error}")

    def _request_images(self) -> None:
        """Load A and B (cached or off-thread) and show them when both are in."""
        self.shown = None
        if not self.members:
            self.canvas.clear()
            return
        for path in (self._file(self.members[self.a]), self._file(self.members[self.b]) if self.b != self.a else None):
            if path is not None:
                self._load_image(path, self.pool)
        self._show_images()

    def _image_loaded(self, result) -> None:
        path, im, image = result
        self.loading.pop(path, None)
        self.images.put(path, (im, image))
        self._show_images()
        self._prefetch_diffs()

    def _image_failed(self, path: str, error: str) -> None:
        self.loading.pop(path, None)
        self.images.put(path, (None, QImage()))
        self.message(f"Cannot read {path}: {error}")
        self._show_images()

    def _show_images(self) -> None:
        """Show the current pair once both images are cached; a no-op until then and once it is on screen."""
        if not self.members:
            return
        pa = self._file(self.members[self.a])
        pb = self._file(self.members[self.b]) if self.b != self.a else None
        if self.shown == (pa, pb):
            return
        ca = self.images.get(pa)
        cb = self.images.get(pb) if pb else (None, None)
        if ca is None or (pb and cb is None):
            # Still loading, or evicted by prefetched images that arrived in between: ask again (a no-op while a
            # read is in flight).
            for path in (pa, pb):
                if path is not None:
                    self._load_image(path, self.pool)
            return
        self.shown = (pa, pb)
        self.canvas.set_images(ca[1], cb[1] if cb else None)
        if self.canvas.mode == "diff":
            self._request_diff()

    def _current_pair(self) -> tuple[str, str] | None:
        if not self.members or self.b == self.a:
            return None
        return self._file(self.members[self.a]), self._file(self.members[self.b])

    def _request_diff(self) -> None:
        """Show the current pair's diff: from the cache, or computed in the main pool."""
        pair = self._current_pair()
        if pair is None:
            self.canvas.set_diff(None)
            return
        cached = self.diffs.get(pair)
        if cached is not None:
            self.canvas.set_diff(*cached)
            return
        self._compute_diff(pair, self.pool)

    def _prefetch_diffs(self) -> None:
        """In diff mode, compute the diffs of the prefetched pairs whose images are both in: a diff of a large
        pair costs a visible fraction of a second, the same as a cold read."""
        if self.canvas.mode != "diff":
            return
        for pa, pb in self.prefetch_pairs:
            if pb is not None:
                self._compute_diff((pa, pb), self.prefetch_pool)

    def _compute_diff(self, pair: tuple[str, str], pool: QThreadPool) -> None:
        if pair in self.diffs or pair in self.diffing:
            return
        ca, cb = self.images.get(pair[0]), self.images.get(pair[1])
        if ca is None or cb is None or ca[0] is None or cb[0] is None:
            return  # images not loaded (yet), or unreadable
        self.diffing.add(pair)
        a_im, b_im = ca[0], cb[0]

        def compute(signals):
            return diff_images(a_im, b_im)

        pool.start(
            Job(compute).connect(lambda images: self._diff_ready(pair, images), lambda error: self._diff_failed(pair, error))
        )

    def _diff_ready(self, pair: tuple[str, str], images) -> None:
        self.diffing.discard(pair)
        self.diffs.put(pair, images)
        if self.canvas.mode == "diff" and self._current_pair() == pair:
            self.canvas.set_diff(*images)

    def _diff_failed(self, pair: tuple[str, str], error: str) -> None:
        self.diffing.discard(pair)
        self.message(f"Diff failed: {error}")

    def _zoom_changed(self, state: str) -> None:
        for name, action in self.zoom_actions.items():
            action.setChecked(name == state)

    def _mode_changed(self, mode: str) -> None:
        self.mode_actions[mode].setChecked(True)
        if mode == "diff":
            self._request_diff()
            self._prefetch_diffs()

    # -- decisions -----------------------------------------------------------------------------------------------------

    def _decide(self, **kwargs) -> bool:
        if self.current is None:
            return False
        try:
            self.review.decide(self.current.id, **kwargs)
        except ValueError as e:
            self.message(str(e))
            self._refresh_members()  # a refused keep change: the check box goes back
            return False
        self._after_change()
        return True

    def _after_change(self) -> None:
        assert self.current is not None
        group = self.review.group(self.current.id)
        self.current = group
        self.members = self.review.members(group.id)
        self.exclusion_marks = self._exclusion_marks()
        self.groups_model.update_group(group)
        self._refresh_members()
        self._refresh_group_label()
        self._update_counts()
        self.note.blockSignals(True)
        self.note.setText(group.note)
        self.note.blockSignals(False)

    def toggle_keep_a(self) -> None:
        if self.members:
            m = self.members[self.a]
            self._decide(keeps={m.item: not m.keep})

    def keep_only_a(self) -> None:
        if self.members:
            self._decide(keeps={m.item: i == self.a for i, m in enumerate(self.members)})

    def keep_all(self) -> None:
        """Not duplicates after all: keep every member (Ctrl+A), which also takes back a discard."""
        if self.members:
            self._decide(keeps={m.item: True for m in self.members})

    def _policy_chosen(self, name: str) -> None:
        if name in self.policies:
            self.policy = self.policies[name]
            self.review.set_meta("policy", name)
            self.review.conn.commit()
            self.message(f"Policy pick (P) now uses '{name}'")

    def reset_policy(self) -> None:
        """Reset the current group's keeps to the policy's choice (Shift+P)."""
        if self.current is None:
            return
        try:
            self.review.reset_to_policy(self.current.id, self.policy)
        except ValueError as e:
            self.message(str(e))
            return
        self._after_change()

    def reset_pending_to_policy(self, *, confirm: bool = True) -> None:
        """Reset the keeps of every pending group to the policy's choice (P). Statuses stay pending; each group gets
        its own history step, so U still undoes it group by group."""
        n = self.review.counts()["pending"]
        if n == 0:
            self.message("No pending groups")
            return
        if confirm:
            answer = QMessageBox.question(
                self,
                "Policy pick",
                f"Reset the keeps of {n:,} pending group(s) to the choice of policy '{self.policy.name}'?\n\nDecided and skipped groups are not touched.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.Yes,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        changed = self.review.reset_pending_to_policy(self.policy)
        self.reload_groups(select_id=self.current.id if self.current else None)
        self.message(f"Reset {changed:,} pending group(s) to policy '{self.policy.name}'")

    def decide_and_next(self) -> None:
        if self.current is None:
            return
        if self._decide(status="decided"):
            self.navigate(1, pending_only=True)

    def discard_and_next(self) -> None:
        """Exclude every member of the group, keeping none (R); on a discarded group, take the mark back."""
        if self.current is None:
            return
        if self.current.status == "stale":
            self.message("A stale group cannot be discarded")
            return
        if self.current.discard:
            if self._decide(discard=False, status="pending"):
                self.message("No longer discarded; tick the members to keep")
            return
        try:
            self.review.discard(self.current.id)
        except ValueError as e:
            self.message(str(e))
            return
        self._after_change()
        self.message(f"Group {self.current.id} discarded: all {len(self.members)} images are excluded")
        self.navigate(1, pending_only=True)

    def cycle_status(self) -> None:
        if self.current is None or self.current.status == "stale":
            return
        cycle = ("pending", "decided", "skipped")
        self._decide(status=cycle[(cycle.index(self.current.status) + 1) % 3])

    def skip_and_next(self) -> None:
        if self.current is None:
            return
        if self._decide(status="skipped"):
            self.navigate(1, pending_only=True)

    def undo(self) -> None:
        if self.current is None:
            return
        try:
            if not self.review.undo(self.current.id):
                self.message("Nothing to undo for this group")
                return
        except ValueError as e:
            self.message(str(e))
            return
        self._after_change()

    def _note_edited(self) -> None:
        if self.current is not None and self.note.text() != self.current.note:
            self._decide(note=self.note.text())

    # -- keys ----------------------------------------------------------------------------------------------------------

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt API
        if (
            event.type() not in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease)
            or QApplication.activeWindow() is not self.window()
            or not self.isVisible()
        ):
            return super().eventFilter(obj, event)
        widget = QApplication.focusWidget()
        while widget is not None:
            if isinstance(widget, (QPlainTextEdit, QTextEdit, QLineEdit, QAbstractSpinBox)):
                if event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Escape:
                    self.canvas.left.setFocus()
                    return True
                return super().eventFilter(obj, event)
            widget = widget.parentWidget()
        key = event.key()
        mods = event.modifiers()
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        plain = mods in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier, Qt.KeyboardModifier.KeypadModifier)
        if key == Qt.Key.Key_Space and plain:
            if not event.isAutoRepeat():
                self.canvas.set_flipped(event.type() == QEvent.Type.KeyPress)
            return True
        if event.type() == QEvent.Type.KeyPress and key == Qt.Key.Key_A and mods == Qt.KeyboardModifier.ControlModifier:
            self.keep_all()
            return True
        if event.type() != QEvent.Type.KeyPress or not plain:
            return super().eventFilter(obj, event)
        if key == Qt.Key.Key_Z:
            self.navigate(-1, pending_only=shift)
        elif key == Qt.Key.Key_X:
            self.navigate(1, pending_only=shift)
        elif Qt.Key.Key_1 <= key <= Qt.Key.Key_9 or (shift and key in _SHIFTED_DIGITS):
            n = _SHIFTED_DIGITS.get(key, key - Qt.Key.Key_1 + 1)
            (self.set_b if shift else self.set_a)(n - 1)
        elif key == Qt.Key.Key_D:
            self.canvas.cycle_mode()
        elif key == Qt.Key.Key_K:
            self.keep_only_a() if shift else self.toggle_keep_a()
        elif key == Qt.Key.Key_P:
            self.reset_policy() if shift else self.reset_pending_to_policy()
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.decide_and_next()
        elif key == Qt.Key.Key_C:
            if not event.isAutoRepeat():
                self.cycle_status()
        elif key == Qt.Key.Key_S:
            self.skip_and_next()
        elif key == Qt.Key.Key_R and not shift:
            self.discard_and_next()
        elif key == Qt.Key.Key_U:
            self.undo()
        elif key == Qt.Key.Key_F:
            self.note.setFocus()
            self.note.selectAll()
        elif key == Qt.Key.Key_Home:
            self.canvas.fit()
        elif key == Qt.Key.Key_0:
            self.canvas.actual_size()
        else:
            return super().eventFilter(obj, event)
        return True

    # -- misc ----------------------------------------------------------------------------------------------------------

    def message(self, text: str) -> None:
        self.message_label.setText(text)
        logger.info(text)

    def show_help(self) -> None:
        if not hasattr(self, "help_dialog"):
            self.help_dialog = QDialog(self)
            self.help_dialog.setWindowTitle("Help - Keyboard Shortcuts")
            self.help_dialog.resize(640, 640)
            layout = QVBoxLayout(self.help_dialog)
            browser = QTextBrowser()
            browser.setHtml(HELP_HTML)
            layout.addWidget(browser)
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
            buttons.rejected.connect(self.help_dialog.reject)
            layout.addWidget(buttons)
        self.help_dialog.show()
        self.help_dialog.raise_()
        self.help_dialog.activateWindow()

    def shutdown(self) -> None:
        """Stop background work; the window closes the review database."""
        QApplication.instance().removeEventFilter(self)
        for job in self.loading.values():
            job.cancel()
        self.pool.waitForDone()
        self.prefetch_pool.waitForDone()


_SHIFTED_DIGITS = {
    Qt.Key.Key_Exclam: 1,
    Qt.Key.Key_At: 2,
    Qt.Key.Key_NumberSign: 3,
    Qt.Key.Key_Dollar: 4,
    Qt.Key.Key_Percent: 5,
    Qt.Key.Key_AsciiCircum: 6,
    Qt.Key.Key_Ampersand: 7,
    Qt.Key.Key_Asterisk: 8,
    Qt.Key.Key_ParenLeft: 9,
}

HELP_HTML = """
<h2>Keyboard Shortcuts</h2>
<p>Single letters and Ctrl+A are ignored while the note field has focus; Esc returns to the canvas.</p>
<p>A group marked <b>≈</b> passed the pixel check: every pair differs by lossy compression only, so it starts decided.
The member panel shows each pair's result (≈ or ≠ and the largest local difference). The Show box can list only
those groups, or only the ones with pixel differences.</p>
<p>Nothing is moved from here. The images a decided group does not keep count as excluded: the editor marks them
and does not export them, and <code>picurate-project gc --trash-excluded</code> moves them out of the library. A person's decision in the
editor (force keep, force exclude) overrides a group's; the member panel shows it.</p>
<p>A group with fewer than two members left outside the trash (or in the project) has nothing to compare: it is
listed only under Show → in the trash, where its trashed members are shown from the trash.</p>
<p>A group marked <b>∅</b> keeps nothing: every keep is unticked. It cannot be decided, since that is as often a slip
as an intent. To exclude every member on purpose, discard it with <b>R</b>; it is then marked <b>✕</b>.
Show → keeps nothing / discarded lists either kind.</p>
<h3>Groups</h3>
<table cellspacing="6">
<tr><td><b>Z / X</b>, wheel, Alt+Left / Right</td><td>Previous / next group</td></tr>
<tr><td><b>Shift+Z / Shift+X</b></td><td>Previous / next <i>pending</i> group</td></tr>
<tr><td><b>Enter</b></td><td>Mark decided and go to the next pending group</td></tr>
<tr><td><b>S</b></td><td>Skip and go to the next pending group</td></tr>
<tr><td><b>R</b></td><td>Discard the whole group: every member is excluded, keeping none; R again takes it back</td></tr>
<tr><td><b>C</b></td><td>Cycle pending → decided → skipped</td></tr>
<tr><td><b>U</b></td><td>Undo the last change of this group</td></tr>
<tr><td><b>F</b></td><td>Edit the note</td></tr>
</table>
<h3>Members</h3>
<table cellspacing="6">
<tr><td><b>1-9</b></td><td>Show member n as A (click does the same)</td></tr>
<tr><td><b>Shift+1-9</b></td><td>Show member n as B (Shift+click)</td></tr>
<tr><td><b>K</b></td><td>Toggle keep on A</td></tr>
<tr><td><b>Shift+K</b></td><td>Keep only A</td></tr>
<tr><td><b>Ctrl+A</b></td><td>Keep every member (not duplicates after all); Enter then decides it</td></tr>
<tr><td><b>P</b></td><td>Reset the keeps of <i>all pending groups</i> to the selected policy's choice (asks first)</td></tr>
<tr><td><b>Shift+P</b></td><td>Reset this group's keeps to the policy's choice</td></tr>
</table>
<h3>Canvas</h3>
<table cellspacing="6">
<tr><td><b>D</b></td><td>Cycle side by side → flip → diff</td></tr>
<tr><td><b>Space</b> (hold)</td><td>Flip mode: show B instead of A. Diff mode: hide the dimmed original, differences on black</td></tr>
<tr><td><b>Ctrl+wheel</b></td><td>Zoom both views</td></tr>
<tr><td><b>Space+drag</b>, middle drag</td><td>Pan</td></tr>
<tr><td><b>Home / 0</b></td><td>Fit / 100%</td></tr>
</table>
<p>Decisions are written to the review database immediately. Re-matching from the CLI keeps the decisions of groups
whose membership did not change; a new group that shares members with one you changed starts pending with its keeps.</p>
"""
