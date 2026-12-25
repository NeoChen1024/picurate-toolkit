"""Dataset projects: a directory that references external images and owns everything derived from them.

``project.json`` holds the settings and the source folders with how they were imported, so that a sync can find
new, changed and vanished images. ``project.sqlite`` holds the items (one per imported
image) and the human decisions about them, stored per field: a current-state table, and a history in which every
change belongs to an operation and records the value before and after it, so that one editing session or one batch
decision can be rolled back as a unit, and old history can be pruned without breaking that. A field without a row has its default (for the caption: the derived one). Source images and their caption
files are only ever read here (``picurate tag export`` writes caption files when asked). The project keeps no content hash: an import only stats the files. Once the images are
encoded for deduplication, export and relink check them against the content hashes in ``embeddings.sqlite``.

Other stages write only their own files in the project directory (``embeddings.sqlite``, ``review.sqlite``,
``tags.sqlite``); the project reads them and combines them with the human decisions (:meth:`Project.state`, and
:mod:`picurate.project.captions` for the captions).

``gc --trash-excluded`` moves excluded images into ``trash/`` in the project, as an operation whose ``trashed``
field changes roll back like any other (the rollback moves the files back). The field is written before a file is
moved; :meth:`Project.reconcile_trash` finishes moves an interruption left halfway.

An item is identified by ``(source_id, relative path)`` (see :mod:`picurate.common.images`); a project's
``source_id`` is 256 random bits created when a source folder is first imported.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import shutil
import sqlite3
import threading
import time
from collections.abc import Callable, Collection, Iterable, Sequence
from pathlib import Path

from ..common.images import STANDALONE_SOURCE, item_id  # noqa: F401 - re-exported for callers/tests
from ..dedupe.review import SCHEMA_VERSION as REVIEW_SCHEMA
from ..dedupe.review import losers
from . import captions as tag_captions
from . import sources as _sources
from . import status as _status
from . import trash as _trash
from .storage import (  # noqa: F401 - re-exported for callers/tests
    ARTIFACT_DIRS,
    COMMIT_EVERY,
    DEFAULTS,
    EMBEDDINGS,
    EXTENSIONS,
    ITEM_COLUMNS,
    LOCKS,
    MOVE_TYPES,
    REVIEW,
    REVIEW_STATUSES,
    SCHEMA,
    SCHEMA_VERSION,
    TRASH,
    TRASHED,
    atomic_json,
    check_image_size,
    move_file,
    new_source_id,
    safe_relative,
    validate_source,
)

logger = logging.getLogger(__name__)


class Project:
    """A project directory. Safe to use from one worker thread at a time besides the GUI thread."""

    def __init__(self, directory, create: bool = False):
        self.directory = Path(directory).expanduser().resolve()
        config = self.directory / "project.json"
        database = self.directory / "project.sqlite"
        if create:
            if self.directory.exists() and any(self.directory.iterdir()):
                raise ValueError("Choose an empty directory for a new project")
            self.directory.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(database) as db:
                db.executescript(SCHEMA)
            db.close()
            atomic_json(
                config,
                {
                    "schema_version": SCHEMA_VERSION,
                    "project_id": os.urandom(32).hex(),
                    "sources": {},
                    "format": "PNG",
                    "spaces": True,
                    "escape": False,
                },
            )
        if not config.exists():
            raise ValueError("No project.json found. Create a project with New Project, then import images.")
        self.settings = json.loads(config.read_text(encoding="utf-8"))
        if self.settings.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"Unsupported project version {self.settings.get('schema_version')!r}; it was left untouched.")
        if not database.exists():
            raise ValueError(f"{database} is missing")
        self._lock = threading.RLock()
        self._lock_files = {}
        self._lock_counts: dict[str, int] = {}
        self.db = sqlite3.connect(database, check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.execute("PRAGMA synchronous = NORMAL")
        self.sources = {bytes.fromhex(key): Path(value["path"]) for key, value in self.settings["sources"].items()}
        # How each source was imported: directory (else single files), recursive, include_hidden, captions.
        self.source_modes = {
            bytes.fromhex(key): {k: v for k, v in value.items() if k != "path"} for key, value in self.settings["sources"].items()
        }
        self.items = {}
        for row in self.db.execute(f"SELECT {', '.join(ITEM_COLUMNS)} FROM items ORDER BY rowid"):
            self.items[row[0]] = self._item(row)
        self.trashed = {row[0] for row in self.db.execute("SELECT item FROM state WHERE field = ?", (TRASHED,))}
        for name in ("masks", "patches", "output"):
            (self.directory / name).mkdir(parents=True, exist_ok=True)
        # Recover an interrupted directory swap without discarding the prior export.
        backup = self.directory / ".output-previous"
        if backup.exists():
            output = self.directory / "output"
            if not any(output.iterdir()):
                output.rmdir()
                backup.rename(output)
            else:
                shutil.rmtree(backup)

    @staticmethod
    def _item(row) -> dict:
        safe_relative(row[2])
        safe_relative(row[7])
        return dict(zip(ITEM_COLUMNS, row))

    def reload_from_disk(self) -> None:
        """Re-read ``project.json``, source modes, items, and trash state after an external/subprocess update."""
        with self._lock:
            self.settings = json.loads((self.directory / "project.json").read_text(encoding="utf-8"))
            self.sources = {bytes.fromhex(key): Path(value["path"]) for key, value in self.settings["sources"].items()}
            self.source_modes = {
                bytes.fromhex(key): {k: v for k, v in value.items() if k != "path"}
                for key, value in self.settings["sources"].items()
            }
            self.items = {}
            for row in self.db.execute(f"SELECT {', '.join(ITEM_COLUMNS)} FROM items ORDER BY rowid"):
                self.items[row[0]] = self._item(row)
            self.trashed = {row[0] for row in self.db.execute("SELECT item FROM state WHERE field = ?", (TRASHED,))}

    def lock(self, name: str = "project") -> None:
        """Hold the project's decisions (``project``) or its review database (``review``) for one writer. Re-entrant
        within the same process via reference counting. The OS releases the lock when the process ends."""
        if name in self._lock_files:
            self._lock_counts[name] = self._lock_counts.get(name, 1) + 1
            return
        stream = open(self.directory / f"{name}.lock", "a")
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            stream.close()
            raise ValueError(LOCKS[name]) from None
        self._lock_files[name] = stream
        self._lock_counts[name] = 1

    def unlock(self, name: str, *, force: bool = False) -> None:
        if name not in self._lock_files:
            return
        remaining = 0 if force else self._lock_counts.get(name, 1) - 1
        if remaining > 0:
            self._lock_counts[name] = remaining
            return
        self._lock_counts.pop(name, None)
        stream = self._lock_files.pop(name, None)
        if stream is not None:
            stream.close()

    def close(self) -> None:
        for name in list(self._lock_files):
            self.unlock(name, force=True)
        self.db.close()

    def save_settings(self) -> None:
        with self._lock:
            self.settings["sources"] = {
                key.hex(): {"path": str(value), **self.source_modes[key]} for key, value in self.sources.items()
            }
            cfg_path = self.directory / "project.json"
            merged = dict(self.settings)
            if cfg_path.is_file():
                try:
                    on_disk = json.loads(cfg_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    on_disk = {}
                if isinstance(on_disk, dict) and "backend" in on_disk and "backend" not in self.settings:
                    merged["backend"] = on_disk["backend"]
                    self.settings["backend"] = on_disk["backend"]
            atomic_json(cfg_path, merged)

    def source_path(self, item: bytes) -> Path:
        """Where the image is now: in its source folder, or in the project's trash."""
        return self.trash_path(item) if item in self.trashed else self.original_path(item)

    def original_path(self, item: bytes) -> Path:
        row = self.items[item]
        return self.sources[row["source_id"]] / safe_relative(row["path"])

    # Source import, sync, mount checks, and relink (delegated to sources.py).

    def _is_source_mounted(self, source_id: bytes) -> bool:
        return _sources.is_source_mounted(self, source_id)

    def _insert_items(self, rows: list[tuple]) -> None:
        _sources.insert_items(self, rows)

    def import_images(
        self,
        paths: Iterable,
        *,
        captions: bool = True,
        recursive: bool = False,
        include_hidden: bool = False,
        filters: Sequence[tuple[str, str]] = (),
        progress: Callable[[int, int], None] = lambda done, total: None,
    ) -> tuple[int, int]:
        """Import the images in directories (with ``recursive``, also in their subdirectories) and individual files.
        Returns ``(imported, skipped)``."""
        return _sources.import_images(
            self,
            paths,
            captions=captions,
            recursive=recursive,
            include_hidden=include_hidden,
            filters=filters,
            progress=progress,
        )

    def sync(self, progress: Callable[[int, int], None] = lambda done, total: None) -> dict:
        """Bring the project up to date with its source folders."""
        return _sources.sync_project(self, progress=progress)

    def relink(self, source_id: bytes, root) -> None:
        """Point a source folder elsewhere after verifying file sizes and content hashes."""
        _sources.relink_source(self, source_id, root)

    # Human decisions.

    def derived_caption(self, item: bytes) -> str:
        """The caption of an item no person edited: imported and tag captions combined (see
        :mod:`picurate.project.captions`)."""
        generated, options, combine = tag_captions.generated_captions(self.directory / tag_captions.TAGS, [item])
        return tag_captions.combine(self.items[item]["caption"], generated.get(item), combine, options.separator)[0]

    def _decisions(self, items: Collection[bytes] | None = None) -> dict[bytes, dict]:
        """``{item: {field: value}}`` of the stored decisions, of every item or of ``items`` only."""
        query, args = "SELECT item, field, value FROM state", ()
        if items is not None:
            items = list(items)
            if not items:
                return {}
            query += f" WHERE item IN ({','.join('?' * len(items))})"
            args = tuple(items)
        decisions: dict[bytes, dict] = {}
        with self._lock:
            for key, field, value in self.db.execute(query, args):
                decisions.setdefault(key, {})[field] = json.loads(value)
        return decisions

    def _review_losers(self, items: Collection[bytes] | None = None) -> dict[bytes, tuple[int, list[bytes]]]:
        path = self.directory / REVIEW
        if not path.exists():
            return {}
        conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
        try:
            version = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
            if version is None or version[0] != REVIEW_SCHEMA:
                logger.warning("%s has another schema version; its decisions are ignored until matching runs again", path)
                return {}
            return losers(conn, items)
        finally:
            conn.close()

    def human_excluded(self) -> set[bytes]:
        """Items a person excluded (force exclude); they take no part in matching."""
        return {item for item, fields in self._decisions().items() if (fields.get("exclusion") or {}).get("decision") == "exclude"}

    def _state(self, item: bytes, decisions: dict, captions: tuple | None) -> dict:
        """``captions`` is what :func:`~picurate.project.captions.generated_captions` returned, or None to leave the
        caption out (``caption`` is then missing, so such a state cannot be saved)."""
        row = self.items[item]
        state = {
            "item_id": item,
            "image": row["path"],
            "source": {"size": row["size"], "mtime_ns": row["mtime_ns"]},
            **{field: json.loads(json.dumps(default)) for field, default in DEFAULTS.items()},
            **decisions,
        }
        if captions is None:
            del state["caption"]
            return state
        generated, options, combine = captions
        state["caption_source"], state["tags_stale"] = "human", False
        if state["caption"] is None:
            tags = generated.get(item)
            state["caption"], state["caption_source"] = tag_captions.combine(row["caption"], tags, combine, options.separator)
            state["tags_stale"] = state["caption_source"] in ("tags", "combined") and tag_captions.stale(tags, row["mtime_ns"])
        return state

    @staticmethod
    def _human_exclusion(fields: dict) -> str | None:
        return (fields.get("exclusion") or {}).get("decision")

    def _combine_exclusion(self, state: dict, losers_map: dict, decisions: dict | None = None) -> None:
        """Excluded: in the trash; else the human decision (force keep / force exclude) if any, else a loser of a
        decided duplicate group, unless a person excluded every copy the group keeps."""
        human = self._human_exclusion(state)
        state["excluded_by"] = None
        state["trashed"] = state["item_id"] in self.trashed
        if state["trashed"]:
            state["excluded_by"] = {"by": "trash"}
        elif human == "exclude":
            state["excluded_by"] = {"by": "human", "reason": state["exclusion"].get("reason", "")}
        elif human is None and state["item_id"] in losers_map:
            group, kept = losers_map[state["item_id"]]
            if decisions is None:
                decisions = self._decisions(kept)
            if not kept or any(
                k in self.items
                and k not in self.trashed
                and not self.items[k]["missing"]
                and self._human_exclusion(decisions.get(k, {})) != "exclude"
                for k in kept
            ):
                state["excluded_by"] = {"by": "dedupe", "group": group, "kept": [k.hex() for k in kept]}
        state["excluded"] = state["excluded_by"] is not None

    def update_exclusion(self, state: dict) -> None:
        """Recompute ``excluded`` and ``excluded_by`` after ``state["exclusion"]`` changed."""
        self._combine_exclusion(state, self._review_losers([state["item_id"]]))

    def _captions(self, items: Collection[bytes] | None = None) -> tuple:
        return tag_captions.generated_captions(self.directory / tag_captions.TAGS, items)

    def state(self, item: bytes) -> dict:
        """The effective state of an item: its decisions over the defaults, derived caption, and exclusion status."""
        state = self._state(item, self._decisions([item]).get(item, {}), self._captions([item]))
        self._combine_exclusion(state, self._review_losers([item]))
        return state

    def exclusions(self, items: Collection[bytes]) -> dict[bytes, dict]:
        """The :meth:`state` of each of ``items`` (unknown ones left out) without the caption."""
        items = [item for item in items if item in self.items]
        decisions = self._decisions(items)
        losers_map = self._review_losers(items)
        states = {item: self._state(item, decisions.get(item, {}), None) for item in items}
        for state in states.values():
            self._combine_exclusion(state, losers_map)
        return states

    def states(self, captions: bool = True) -> list[dict]:
        """Every item's :meth:`state`; without ``captions``, leaving out caption rendering."""
        decisions = self._decisions()
        losers_map = self._review_losers()
        generated = self._captions() if captions else None
        states = [self._state(item, decisions.get(item, {}), generated) for item in self.items]
        for state in states:
            self._combine_exclusion(state, losers_map, decisions)
        return states

    def begin_op(self, kind: str, description: str = "") -> int:
        with self._lock:
            cursor = self.db.execute("INSERT INTO ops (at, kind, description) VALUES (?, ?, ?)", (time.time(), kind, description))
            assert cursor.lastrowid is not None
            return cursor.lastrowid

    def save(self, state: dict, op: int) -> list[str]:
        """Store the fields of ``state`` that differ from what is stored, as part of operation ``op``."""
        item = state["item_id"]
        if item not in self.items:
            raise ValueError("Cannot save an unknown item")
        changed = []
        with self._lock:
            self.db.execute("BEGIN")
            try:
                for field, default in DEFAULTS.items():
                    value = state[field]
                    if field == "caption" and value == self.derived_caption(item):
                        value = None
                    encoded = None if value == default else json.dumps(value, ensure_ascii=False)
                    if self._write(item, field, encoded, op):
                        changed.append(field)
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise
        return changed

    def exclude(self, reasons: dict[bytes, str], kind: str, description: str) -> tuple[int | None, int]:
        """Force exclude each item of ``reasons`` with its reason, as one operation."""
        with self._lock:
            self.db.execute("BEGIN")
            try:
                op = self.begin_op(kind, description)
                count = 0
                for item, reason in reasons.items():
                    if item in self.items and self._stored(item, "exclusion") is None:
                        encoded = json.dumps({"decision": "exclude", "reason": reason}, ensure_ascii=False)
                        count += self._write(item, "exclusion", encoded, op)
                if not count:
                    self.db.execute("DELETE FROM ops WHERE id = ?", (op,))
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise
        return (op if count else None), count

    def set_exclusions(
        self,
        items: Sequence[bytes],
        decision: str | None,
        *,
        reason: str = "",
        kind: str = "culling",
        description: str | None = None,
    ) -> tuple[int | None, int]:
        """Set or clear the human ``exclusion`` decision for ``items`` in one atomic undoable operation."""
        if decision not in ("exclude", "keep", None):
            raise ValueError(f"Invalid exclusion decision: {decision!r}")
        encoded = None if decision is None else json.dumps({"decision": decision, "reason": reason}, ensure_ascii=False)
        with self._lock:
            self.db.execute("BEGIN")
            try:
                op = self.begin_op(kind, description)
                count = 0
                for item in items:
                    if item in self.items:
                        count += self._write(item, "exclusion", encoded, op)
                if not count:
                    self.db.execute("DELETE FROM ops WHERE id = ?", (op,))
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise
        return (op if count else None), count

    def _stored(self, item: bytes, field: str) -> str | None:
        row = self.db.execute("SELECT value FROM state WHERE item = ? AND field = ?", (item, field)).fetchone()
        return None if row is None else row[0]

    def _write(self, item: bytes, field: str, encoded: str | None, op: int) -> bool:
        """Set one field to ``encoded`` (JSON, ``None`` for the default) as part of ``op``, inside the caller's
        transaction. Returns whether it changed."""
        before = self._stored(item, field)
        if encoded == before:
            return False
        if encoded is None:
            self.db.execute("DELETE FROM state WHERE item = ? AND field = ?", (item, field))
        else:
            self.db.execute("INSERT OR REPLACE INTO state VALUES (?, ?, ?, ?)", (item, field, encoded, op))
        if field == TRASHED:
            (self.trashed.add if encoded is not None else self.trashed.discard)(item)
        last = self.db.execute(
            "SELECT seq, op, previous FROM history WHERE item = ? AND field = ? ORDER BY seq DESC LIMIT 1", (item, field)
        ).fetchone()
        if last is not None and last[1] == op:
            if encoded == last[2]:  # back where the operation started: it did not change this field after all
                self.db.execute("DELETE FROM history WHERE seq = ?", (last[0],))
            else:
                self.db.execute("UPDATE history SET value = ? WHERE seq = ?", (encoded, last[0]))
        else:
            self.db.execute(
                "INSERT INTO history (op, item, field, previous, value) VALUES (?, ?, ?, ?, ?)", (op, item, field, before, encoded)
            )
        return True

    # Operations: listing, rollback, item removal.

    def ops(self, limit: int | None = None) -> list[dict]:
        """The most recent operations first, with the number of field changes each still has in the history."""
        rows = self.db.execute(
            "SELECT o.id, o.at, o.kind, o.description, COUNT(h.seq) FROM ops o LEFT JOIN history h ON h.op = o.id"
            " GROUP BY o.id ORDER BY o.id DESC" + (" LIMIT ?" if limit is not None else ""),
            () if limit is None else (limit,),
        )
        return [dict(zip(("id", "at", "kind", "description", "changes"), row)) for row in rows]

    def rollback(self, op: int) -> tuple[int, list[tuple[bytes, str]], int, int]:
        """Restore every field ``op`` changed to its value before ``op``, as a new operation."""
        with self._lock:
            row = self.db.execute("SELECT kind, description FROM ops WHERE id = ?", (op,)).fetchone()
            if row is None:
                raise ValueError(f"No operation {op}")
            changes = self.db.execute(
                "SELECT item, field, previous, value FROM history WHERE op = ? ORDER BY seq", (op,)
            ).fetchall()
            if not changes:
                raise ValueError(f"Operation {op} has no changes left in the history")
            touches_trash = any(field == TRASHED for _, field, _, _ in changes)
            if touches_trash:
                self.reconcile_trash()
            retrash_guard: tuple[dict[bytes, dict], dict[bytes, tuple[float, bytes]], set[tuple[int, int]]] | None = None
            if any(field == TRASHED and before is not None for _, field, before, _ in changes):
                all_states = self.states(captions=False)
                retrash_guard = (
                    {st["item_id"]: st for st in all_states},
                    self.content_hashes(),
                    _trash.active_kept_inodes(self, all_states),
                )
            self.db.execute("BEGIN")
            try:
                new = self.begin_op("rollback", f"rollback of {op} ({row[0]}{': ' + row[1] if row[1] else ''})")
                skipped = []
                restored = 0
                mounted: dict[bytes, bool] = {}
                for item, field, before, value in changes:
                    if self._stored(item, field) != value or (
                        field == TRASHED and not self._can_untrash(item, before, mounted, retrash_guard)
                    ):
                        skipped.append((item, field))
                    elif self._write(item, field, before, new):
                        restored += 1
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                self.trashed = {r[0] for r in self.db.execute("SELECT item FROM state WHERE field = ?", (TRASHED,))}
                raise
            moved = self.reconcile_trash() if touches_trash else 0
        return new, skipped, restored, moved

    def _can_untrash(
        self,
        item: bytes,
        before: str | None,
        mounted: dict[bytes, bool],
        retrash_guard: tuple[dict[bytes, dict], dict[bytes, tuple[float, bytes]], set[tuple[int, int]]] | None = None,
    ) -> bool:
        """Whether a rollback can set ``trashed`` back to ``before``. ``mounted`` caches the answer per source folder
        for one rollback."""
        if item not in self.items:
            return False
        if before is not None:  # rolling back a rollback: into the trash again
            if retrash_guard is None:
                all_states = self.states(captions=False)
                retrash_guard = (
                    {st["item_id"]: st for st in all_states},
                    self.content_hashes(),
                    _trash.active_kept_inodes(self, all_states),
                )
            states_by_id, hashes, protected_inodes = retrash_guard
            return _trash.can_retrash_on_rollback(
                self,
                item,
                states_by_id.get(item),
                hashes=hashes,
                protected_inodes=protected_inodes,
            )
        source_id = self.items[item]["source_id"]
        return (
            _trash.source_mounted(self, source_id, mounted)
            and self.trash_path(item).exists()
            and not self.original_path(item).exists()
        )

    def remove_items(self, items: Iterable[bytes]) -> None:
        """Forget items with their decisions and history (the image no longer exists)."""
        items = list(items)
        with self._lock:
            self.db.execute("BEGIN")
            try:
                for table, column in (("state", "item"), ("history", "item"), ("items", "id")):
                    self.db.executemany(f"DELETE FROM {table} WHERE {column} = ?", [(item,) for item in items])
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise
        for item in items:
            self.items.pop(item, None)
            self.trashed.discard(item)

    # Trash and garbage collection (delegated to trash.py).

    def _source_trash_dir(self, source_id: bytes) -> Path:
        return _trash.source_trash_dir(self, source_id)

    def trash_path(self, item: bytes) -> Path:
        return _trash.trash_path(self, item)

    def _caption_paths(self, item: bytes, sidecars: dict[bytes, bytes]) -> tuple[Path, Path] | None:
        return _trash.caption_paths(self, item, sidecars)

    def _active_caption_users(self, sidecars: dict[bytes, bytes]) -> dict[Path, set[bytes]]:
        return _trash.active_caption_users(self, sidecars)

    def _move_caption(
        self,
        item: bytes,
        inside: bool,
        sidecars: dict[bytes, bytes],
        active_users: dict[Path, set[bytes]] | None = None,
    ) -> None:
        _trash.move_caption(self, item, inside, sidecars, active_users)

    def reconcile_trash(self) -> int:
        return _trash.reconcile_trash(self)

    def trash_candidates(self, move_type: str = "all") -> list[dict]:
        return _trash.trash_candidates(self, move_type=move_type)

    def preview_trash_captions(self, candidates: Sequence[dict]) -> list[tuple[Path, Path]]:
        return _trash.preview_trash_captions(self, candidates)

    def trash_excluded(self, move_type: str = "all", progress: Callable[[int, int], None] = lambda done, total: None) -> int:
        return _trash.trash_excluded(self, move_type=move_type, progress=progress)

    def trash_gone(self) -> list[bytes]:
        return _trash.trash_gone(self)

    def artifacts_in_use(self) -> set[str]:
        return _trash.artifacts_in_use(self)

    def gc(self, *, keep_revisions: int | None = None, older_than: float | None = None, dry_run: bool = False) -> dict:
        return _trash.gc_project(self, keep_revisions=keep_revisions, older_than=older_than, dry_run=dry_run)

    # Read-only cross-stage inspection (delegated to status.py).

    def content_hashes(self) -> dict[bytes, tuple[float, bytes]]:
        return _status.content_hashes(self)

    def export_snapshot(self, states, fmt: str) -> dict:
        return _status.export_snapshot(self, states, fmt)

    def status_summary(self) -> dict:
        return _status.status_summary(self)
