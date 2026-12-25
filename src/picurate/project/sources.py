"""Source registration, image import, filesystem sync, mount checks, and relinking for dataset projects."""

from __future__ import annotations

import logging
import stat as stat_mod
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from ..common.images import PathFilter, file_digest, item_id, list_directory_relative
from .storage import COMMIT_EVERY, EXTENSIONS, ITEM_COLUMNS, TRASH, new_source_id

if TYPE_CHECKING:
    from .project import Project

logger = logging.getLogger(__name__)


def is_source_mounted(project: Project, source_id: bytes) -> bool:
    """Whether the directory at ``project.sources[source_id]`` is the recorded source folder, and not the empty mount
    point of an unmounted filesystem or another filesystem mounted at its path.

    The device number recorded at import answers without a look at the images. The kernel assigns it when a
    filesystem is mounted, so the same filesystem can come back with another number. Then one recorded image at its
    place with its recorded size and mtime identifies the folder. With another device number and no such image the
    source is unavailable until it is imported again or relinked, which records the number anew."""
    source_root = project.sources.get(source_id)
    if source_root is None or not source_root.is_dir():
        return False
    try:
        cur_dev = int(source_root.stat().st_dev)
    except OSError:
        return False
    recorded_dev = project.source_modes.get(source_id, {}).get("root_dev")
    if recorded_dev is not None and cur_dev == int(recorded_dev):
        return True
    rows = (row for item, row in project.items.items() if row["source_id"] == source_id and item not in project.trashed)
    if recorded_dev is None:
        # A project file without a recorded device number: an image at its place is all there is to go by.
        active_paths = [source_root / row["path"] for row in rows if not row["missing"]]
        return not active_paths or any(p.exists() for p in active_paths)
    for row in rows:
        try:
            st = (source_root / row["path"]).stat()
        except OSError:
            continue
        if (st.st_size, st.st_mtime_ns) == (row["size"], row["mtime_ns"]):
            return True
    return False


class KnownFiles:
    """The files of the project's images by ``(st_dev, st_ino)``, and the targets of those that are symlinks: what an
    import compares a new path with, so that a second name of an image (hard link, bind mount, symlink) is not
    imported as another image. The scan stats every image once. It runs when the first new path asks, so an import
    that finds nothing new does not pay for it, and a sync shares one scan between its source folders."""

    def __init__(self, project: Project):
        self.project = project
        self.inodes: set[tuple[int, int]] | None = None
        self.symlink_targets: set[Path] = set()

    def scan(self) -> set[tuple[int, int]]:
        if self.inodes is None:
            self.inodes = set()
            project = self.project
            for item, row in project.items.items():
                if item in project.trashed or row["missing"]:
                    continue
                orig = project.sources[row["source_id"]] / row["path"]
                try:
                    ost = orig.stat()
                    if stat_mod.S_ISREG(ost.st_mode):
                        self.inodes.add((ost.st_dev, ost.st_ino))
                except OSError:
                    pass
                if orig.is_symlink():
                    try:
                        self.symlink_targets.add(orig.resolve(strict=True))
                    except OSError:
                        pass
        return self.inodes


def insert_items(project: Project, rows: list[tuple]) -> None:
    if not rows:
        return
    with project._lock:
        project.db.execute("BEGIN")
        try:
            project.db.executemany(
                f"INSERT INTO items ({', '.join(ITEM_COLUMNS)}) VALUES ({', '.join('?' * len(ITEM_COLUMNS))})", rows
            )
            project.db.execute("COMMIT")
        except BaseException:
            project.db.execute("ROLLBACK")
            raise
        for row in rows:
            project.items[row[0]] = project._item(row)


def import_images(
    project: Project,
    paths: Iterable,
    *,
    captions: bool = True,
    recursive: bool = False,
    include_hidden: bool = False,
    filters: Sequence[tuple[str, str]] = (),
    progress: Callable[[int, int], None] = lambda done, total: None,
    known_files: KnownFiles | None = None,
) -> tuple[int, int]:
    """Import images from directories and individual files into ``project``. ``known_files`` lets several imports of
    one run share the scan of the project's files."""
    known = set(project.items)
    names = {row["output_stem"].casefold() for row in project.items.values()}
    candidates = []
    pre_statted: dict[Path, tuple[int, int]] = {}
    new_sources = {}  # recorded once an image is actually imported from them
    modes = {}
    filters_list = [list(rule) for rule in filters]
    path_filter = PathFilter(filters_list)
    try:
        import picurate_native as _native_fs
    except ImportError:
        _native_fs = None
    for entry in paths:
        entry = Path(entry).expanduser().resolve()
        root = entry if entry.is_dir() else entry.parent
        if entry.is_dir():
            if _native_fs is not None and not path_filter and hasattr(_native_fs, "list_image_files"):
                listed = _native_fs.list_image_files(
                    str(entry),
                    recursive=recursive,
                    include_hidden=include_hidden,
                    extensions=list(EXTENSIONS),
                )
                files = []
                for rel_name, f_size, f_mtime_ns in listed:
                    p = entry / rel_name
                    files.append(p)
                    pre_statted[p] = (f_size, f_mtime_ns)
            else:
                listing = list_directory_relative(
                    str(entry), recursive=recursive, include_hidden=include_hidden, path_filter=path_filter
                )
                files = sorted(entry / name for name in listing)
        else:
            files = [entry]
        known_sources = {**project.sources, **{key: value for value, key in new_sources.items()}}
        source_id = next((key for key, value in known_sources.items() if value == root), None)
        if source_id is None:
            source_id = new_sources[root] = new_source_id()
        old = modes.get(source_id) or project.source_modes.get(source_id) or {}
        directory = entry.is_dir()
        try:
            root_dev = root.stat().st_dev
        except OSError:
            root_dev = old.get("root_dev")
        mode_entry = {
            "directory": old.get("directory", False) or directory,
            "recursive": old.get("recursive", False) or (directory and recursive),
            "include_hidden": old.get("include_hidden", False) or (directory and include_hidden),
            "captions": captions,
            "filters": filters_list if directory else old.get("filters", []),
        }
        if root_dev is not None:
            mode_entry["root_dev"] = int(root_dev)
        modes[source_id] = mode_entry
        candidates += [(root, source_id, path) for path in files if path.suffix.lower() in EXTENSIONS]

    # Import real files before symlinks so intra-batch symlinks targeting a sibling file resolve to an already-known item.
    candidates.sort(key=lambda entry_tuple: entry_tuple[2].is_symlink())
    if known_files is None:
        known_files = KnownFiles(project)

    def present(path: Path, file_inode: tuple[int, int]) -> bool:
        if any(
            path.is_relative_to(root) and item_id(sid, path.relative_to(root).as_posix()) in known
            for sid, root in project.sources.items()
        ):
            return True
        if file_inode in known_files.scan():
            return True
        if path in known_files.symlink_targets:
            return True
        if path.is_symlink():
            try:
                target = path.resolve(strict=True)
            except OSError:
                return False
            if target in known_files.symlink_targets:
                return True
            return any(
                target.is_relative_to(root.resolve()) and item_id(sid, target.relative_to(root.resolve()).as_posix()) in known
                for sid, root in project.sources.items()
            )
        return False

    imported = skipped = 0
    rows = []
    for done, (root, source_id, path) in enumerate(candidates):
        progress(done, len(candidates))
        # Never ingest generated artifacts from this project or non-regular files.
        if path.is_relative_to(project.directory):
            continue
        try:
            file_stat = path.stat()
        except OSError:
            continue
        if not stat_mod.S_ISREG(file_stat.st_mode):
            continue
        file_inode = (file_stat.st_dev, file_stat.st_ino)
        if present(path, file_inode):
            skipped += 1
            continue
        relative = path.relative_to(root).as_posix()
        try:
            relative.encode("utf-8")
        except UnicodeEncodeError:
            logger.warning("Skipping non-UTF-8 path inside %s: %r", root, relative)
            continue
        if path.is_symlink():
            try:
                known_files.symlink_targets.add(path.resolve(strict=True))
            except OSError:
                pass
        identifier = item_id(source_id, relative)
        stem = str(Path(relative).with_suffix(""))
        if stem.casefold() in names:
            stem += "__" + identifier.hex()[:12]
        while stem.casefold() in names:
            stem += "_"
        caption = caption_path = None
        # A directory or a special file with the name of a caption file is not a caption.
        if captions and (candidate := path.with_suffix(".txt")).is_file():
            try:
                caption = candidate.read_text(encoding="utf-8-sig")
            except UnicodeDecodeError as error:
                raise ValueError(f"Caption is not UTF-8: {candidate}") from error
            except OSError as error:
                raise ValueError(f"Cannot read caption {candidate}: {error.strerror or error}") from error
            caption_path = candidate.relative_to(root).as_posix()
        if source_id not in project.sources:
            # Publishing a source folder before its items is safe if interrupted.
            project.sources[source_id] = root
            project.source_modes[source_id] = modes[source_id]
            project.save_settings()
        cached_stat = pre_statted.get(path)
        if cached_stat is not None:
            f_size, f_mtime_ns = cached_stat
        else:
            f_size, f_mtime_ns = file_stat.st_size, file_stat.st_mtime_ns
        rows.append((identifier, source_id, relative, f_size, f_mtime_ns, caption, caption_path, stem, 0))
        names.add(stem.casefold())
        known.add(identifier)
        known_files.scan().add(file_inode)
        imported += 1
        if len(rows) == COMMIT_EVERY:
            insert_items(project, rows)
            rows = []
    insert_items(project, rows)
    changed = {key: mode for key, mode in modes.items() if key in project.sources and project.source_modes.get(key) != mode}
    if changed:
        project.source_modes.update(changed)
        project.save_settings()
    progress(len(candidates), len(candidates))
    return imported, skipped


def sync_project(project: Project, progress: Callable[[int, int], None] = lambda done, total: None) -> dict:
    """Bring ``project`` up to date with its source folders."""
    counts = {"added": 0, "changed": 0, "missing": 0, "back": 0}
    unavailable = {key for key in project.sources if not is_source_mounted(project, key)}
    updates = []
    items_snapshot = list(project.items.items())
    active_items = [
        (key, row, str(project.sources[row["source_id"]] / row["path"]))
        for key, row in items_snapshot
        if row["source_id"] not in unavailable and key not in project.trashed
    ]
    try:
        import picurate_native as _native_fs
    except ImportError:
        _native_fs = None
    if _native_fs is not None and active_items and hasattr(_native_fs, "stat_paths"):
        stat_results = _native_fs.stat_paths([full for _, _, full in active_items])
        for done, ((key, row, _), st) in enumerate(zip(active_items, stat_results)):
            progress(done, len(items_snapshot))
            if st is None:
                if not row["missing"]:
                    counts["missing"] += 1
                    updates.append((row["size"], row["mtime_ns"], 1, key))
                continue
            f_size, f_mtime_ns = st
            if row["missing"]:
                counts["back"] += 1
                if (f_size, f_mtime_ns) != (row["size"], row["mtime_ns"]):
                    counts["changed"] += 1
            elif (f_size, f_mtime_ns) != (row["size"], row["mtime_ns"]):
                counts["changed"] += 1
            else:
                continue
            updates.append((f_size, f_mtime_ns, 0, key))
    else:
        for done, (key, row) in enumerate(items_snapshot):
            progress(done, len(items_snapshot))
            if row["source_id"] in unavailable or key in project.trashed:
                continue
            try:
                stat = (project.sources[row["source_id"]] / row["path"]).stat()
            except OSError:
                if not row["missing"]:
                    counts["missing"] += 1
                    updates.append((row["size"], row["mtime_ns"], 1, key))
                continue
            if row["missing"]:
                counts["back"] += 1
                if (stat.st_size, stat.st_mtime_ns) != (row["size"], row["mtime_ns"]):
                    counts["changed"] += 1
            elif (stat.st_size, stat.st_mtime_ns) != (row["size"], row["mtime_ns"]):
                counts["changed"] += 1
            else:
                continue
            updates.append((stat.st_size, stat.st_mtime_ns, 0, key))
    with project._lock:
        project.db.execute("BEGIN")
        try:
            project.db.executemany("UPDATE items SET size = ?, mtime_ns = ?, missing = ? WHERE id = ?", updates)
            project.db.execute("COMMIT")
        except BaseException:
            project.db.execute("ROLLBACK")
            raise
    for size, mtime_ns, missing, key in updates:
        project.items[key].update(size=size, mtime_ns=mtime_ns, missing=missing)
    known_files = KnownFiles(project)
    for key, mode in list(project.source_modes.items()):
        if mode["directory"] and key not in unavailable:
            added, _ = import_images(
                project,
                [project.sources[key]],
                captions=mode["captions"],
                recursive=mode["recursive"],
                include_hidden=mode["include_hidden"],
                filters=mode["filters"],
                known_files=known_files,
            )
            counts["added"] += added
    progress(len(project.items), len(project.items))
    return {
        **counts,
        "unavailable": [project.sources[key] for key in unavailable],
        "trash_gone": [project.trash_path(item) for item in project.trash_gone()],
    }


def relink_source(project: Project, source_id: bytes, root) -> None:
    """Point a source folder elsewhere after verifying file sizes and content hashes."""
    root = Path(root).expanduser().resolve()
    hashes = project.content_hashes()
    found = 0
    has_active = False
    for item, row in project.items.items():
        if row["source_id"] == source_id and item not in project.trashed:
            if not row["missing"]:
                has_active = True
            path = root / row["path"]
            if path.is_file() and path.stat().st_size == row["size"]:
                if item in hashes and file_digest(path) != hashes[item][1]:
                    raise ValueError(f"Source image with other contents than when it was encoded: {path}")
                found += 1
            elif path.exists() or not row["missing"]:
                raise ValueError(f"Missing or different source image: {path}")
    if not found and (has_active or not root.is_dir()):
        raise ValueError(f"None of the source's images are in {root}")
    old_trash = project._source_trash_dir(source_id)
    project.sources[source_id] = root
    try:
        project.source_modes.setdefault(source_id, {})["root_dev"] = int(root.stat().st_dev)
    except OSError:
        project.source_modes.setdefault(source_id, {}).pop("root_dev", None)
    new_trash = project.directory / TRASH / f"{root.name}-{source_id.hex()[:8]}"
    if old_trash != new_trash and old_trash.exists() and not new_trash.exists():
        old_trash.rename(new_trash)
    project.save_settings()
