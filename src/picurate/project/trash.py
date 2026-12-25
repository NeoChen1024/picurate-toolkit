"""Trash reconciliation, excluded-file trashing, caption sidecar moves, and history/artifact GC."""

from __future__ import annotations

import json
import logging
import os
import stat as stat_mod
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from ..common.images import file_digest, item_id
from . import captions as tag_captions
from .storage import ARTIFACT_DIRS, MOVE_TYPES, TRASH, TRASHED, move_file, safe_relative

if TYPE_CHECKING:
    from .project import Project

logger = logging.getLogger(__name__)


def source_trash_dir(project: Project, source_id: bytes) -> Path:
    suffix = f"-{source_id.hex()[:8]}"
    preferred = project.directory / TRASH / f"{project.sources[source_id].name}{suffix}"
    if preferred.is_dir():
        return preferred
    trash_root = project.directory / TRASH
    if trash_root.is_dir():
        for entry in trash_root.iterdir():
            if entry.is_dir() and entry.name.endswith(suffix):
                return entry
    return preferred


def trash_path(project: Project, item: bytes) -> Path:
    """``trash/<source folder name>-<first 8 hex digits of its ID>/<path>``."""
    row = project.items[item]
    return source_trash_dir(project, row["source_id"]) / safe_relative(row["path"])


def caption_paths(project: Project, item: bytes, sidecars: dict[bytes, bytes]) -> tuple[Path, Path] | None:
    """The image's caption file in the source folder and its place in the trash, which it follows the image to:
    the imported one, or else the same-stem .txt ``picurate tag export`` wrote (``sidecars``: their digests)."""
    row = project.items[item]
    if row["caption_path"] is not None:
        relative = safe_relative(row["caption_path"])
    elif item in sidecars:
        relative = safe_relative(row["path"]).with_suffix(".txt")
    else:
        return None
    source = row["source_id"]
    return (
        project.sources[source] / relative,
        source_trash_dir(project, source) / relative,
    )


def active_caption_users(project: Project, sidecars: dict[bytes, bytes]) -> dict[Path, set[bytes]]:
    """Map each source caption file to the set of non-trashed, non-missing items sharing it."""
    users: dict[Path, set[bytes]] = {}
    for item, row in project.items.items():
        if item in project.trashed or row["missing"]:
            continue
        captions = caption_paths(project, item, sidecars)
        if captions is not None:
            users.setdefault(captions[0], set()).add(item)
    return users


def move_caption(
    project: Project,
    item: bytes,
    inside: bool,
    sidecars: dict[bytes, bytes],
    active_users: dict[Path, set[bytes]] | None = None,
) -> None:
    """Move the image's caption file into the trash (``inside``) or out of it, if it is only at the other place.
    A caption file shared with another non-trashed item stays in the source folder; a caption file export wrote
    moves only while it is unchanged since."""
    captions = caption_paths(project, item, sidecars)
    if captions is None:
        return
    source, target = captions if inside else captions[::-1]
    if inside:
        if active_users is None:
            active_users = active_caption_users(project, sidecars)
        if active_users.get(source):
            return
    if not source.exists() or target.exists():
        return
    if project.items[item]["caption_path"] is None and file_digest(source) != sidecars[item]:
        return
    move_file(source, target)


def matches_recorded_stat(project: Project, item: bytes, path: Path) -> bool:
    try:
        st = path.lstat()
    except OSError:
        return False
    row = project.items[item]
    return (st.st_size, st.st_mtime_ns) == (row["size"], row["mtime_ns"])


def in_trash_directory(project: Project) -> set[bytes]:
    """Items with a file in the trash, found by walking the trash rather than statting every item."""
    found = set()
    for source in project.sources:
        directory = source_trash_dir(project, source)
        for parent, _, files in os.walk(directory):
            for name in files:
                relative = (Path(parent) / name).relative_to(directory).as_posix()
                if (item := item_id(source, relative)) in project.items:
                    found.add(item)
    return found


def source_mounted(project: Project, source_id: bytes, cache: dict[bytes, bool]) -> bool:
    """:meth:`Project._is_source_mounted`, asked once per source folder for the run that owns ``cache``."""
    if source_id not in cache:
        cache[source_id] = project._is_source_mounted(source_id)
    return cache[source_id]


def reconcile_trash(project: Project) -> int:
    """Move every image (and its caption file) to where its ``trashed`` field says it is, when it is only at the other
    place: finishes the moves of an interrupted trash run or rollback. Returns the number of images moved."""
    moved = 0
    sidecars = tag_captions.sidecar_digests(project.directory / tag_captions.TAGS)
    active_users = active_caption_users(project, sidecars)
    hashes: dict[bytes, tuple[float, bytes]] | None = None
    refused_modified: list[tuple[bytes, Path]] = []
    mounted: dict[bytes, bool] = {}
    candidates = set(project.trashed) | in_trash_directory(project)
    for item in candidates:
        if item not in project.items:
            continue
        row = project.items[item]
        inside = item in project.trashed
        source, target = (project.original_path(item), project.trash_path(item))
        if not inside:
            source, target = target, source
        if source.exists() and not target.exists():
            if inside:
                if not matches_recorded_stat(project, item, source):
                    logger.warning(
                        "Leaving %s in place and clearing trashed state: trashed copy %s is gone and source file changed since trashing",
                        source,
                        target,
                    )
                    refused_modified.append((item, source))
                    continue
                if hashes is None:
                    hashes = project.content_hashes()
                if item in hashes and not source.is_symlink() and file_digest(source) != hashes[item][1]:
                    logger.warning(
                        "Leaving %s in place and clearing trashed state: trashed copy %s is gone and source contents differ from encoded digest",
                        source,
                        target,
                    )
                    refused_modified.append((item, source))
                    continue
            elif not source_mounted(project, row["source_id"], mounted):
                logger.warning(
                    "Source folder %s is unavailable or unmounted; deferring restore of %s from trash",
                    project.sources[row["source_id"]],
                    source,
                )
                continue
            move_file(source, target)
            moved += 1
        move_caption(project, item, inside, sidecars, active_users)
    if refused_modified:
        with project._lock:
            project.db.execute("BEGIN")
            try:
                op = project.begin_op("reconcile", f"kept {len(refused_modified)} modified source image(s) out of trash")
                cleared = 0
                for item, src_path in refused_modified:
                    cleared += int(project._write(item, TRASHED, None, op))
                    try:
                        lst = src_path.lstat()
                        project.db.execute(
                            "UPDATE items SET size = ?, mtime_ns = ?, missing = 0 WHERE id = ?",
                            (lst.st_size, lst.st_mtime_ns, item),
                        )
                        project.items[item].update(size=lst.st_size, mtime_ns=lst.st_mtime_ns, missing=0)
                    except OSError:
                        pass
                if not cleared:
                    project.db.execute("DELETE FROM ops WHERE id = ?", (op,))
                project.db.execute("COMMIT")
            except BaseException:
                project.db.execute("ROLLBACK")
                project.trashed = {r[0] for r in project.db.execute("SELECT item FROM state WHERE field = ?", (TRASHED,))}
                raise
    if moved:
        logger.warning("Finished %d moves into or out of the trash that an interrupted run left undone", moved)
    return moved


def has_live_kept_copy(
    project: Project,
    state: dict,
    *,
    hashes: dict[bytes, tuple[float, bytes]] | None = None,
    loser_inode: tuple[int, int] | None = None,
) -> bool:
    by = state.get("excluded_by")
    if not by or by.get("by") != "dedupe":
        return True
    kept_hexes = by.get("kept") or []
    if not kept_hexes:
        return True  # reviewer explicitly marked the whole group discard
    if hashes is None:
        hashes = project.content_hashes()
    if loser_inode is None:
        try:
            lst = project.original_path(state["item_id"]).stat()
            loser_inode = (lst.st_dev, lst.st_ino)
        except OSError:
            loser_inode = None
    for kh in kept_hexes:
        k = bytes.fromhex(kh)
        if k not in project.items or k in project.trashed or project.items[k]["missing"]:
            continue
        k_path = project.original_path(k)
        try:
            kst = k_path.stat()
        except OSError:
            continue
        if not stat_mod.S_ISREG(kst.st_mode):
            continue
        if loser_inode is not None and (kst.st_dev, kst.st_ino) == loser_inode:
            continue
        row = project.items[k]
        if (kst.st_size, kst.st_mtime_ns) != (row["size"], row["mtime_ns"]):
            continue
        # The group was matched from the embedding of this file. Without that row, or once the file is newer than
        # it, nothing ties the file on disk to the picture the group kept.
        if k not in hashes or abs(kst.st_mtime - hashes[k][0]) > 1e-3:
            continue
        return True
    return False


def changed_since_recorded(
    project: Project,
    state: dict,
    path: Path,
    target_st: os.stat_result,
    hashes: dict[bytes, tuple[float, bytes]],
) -> bool:
    """Whether the file at ``path`` is no longer the file its exclusion was decided on. The file must have the size
    and mtime that the project records. A duplicate loser was matched from its row in ``embeddings.sqlite``, so it
    also needs that row, with the mtime of the file. The contents are not read."""
    item = state["item_id"]
    if not matches_recorded_stat(project, item, path):
        return True
    if state["excluded_by"]["by"] != "dedupe":
        return False
    return item not in hashes or abs(target_st.st_mtime - hashes[item][0]) > 1e-3


def can_retrash_on_rollback(
    project: Project,
    item: bytes,
    state: dict | None,
    *,
    hashes: dict[bytes, tuple[float, bytes]],
    protected_inodes: set[tuple[int, int]],
) -> bool:
    """Whether a rollback that sets ``trashed`` back on ``item`` passes the same safety guards as
    :func:`trash_excluded` (still excluded, verified kept copy, not sharing an inode with an active item)."""
    if state is None or not state["excluded"] or (state.get("excluded_by") or {}).get("by") not in ("dedupe", "human"):
        logger.warning(
            "Not moving %s back to trash on rollback: item is no longer excluded",
            project.original_path(item),
        )
        return False
    orig = project.original_path(item)
    tp = project.trash_path(item)
    if tp.exists() and not orig.exists():
        return True
    if not orig.is_file():
        return False
    if not matches_recorded_stat(project, item, orig):
        logger.warning(
            "Not moving %s back to trash on rollback: source file changed since import or the last sync",
            orig,
        )
        return False
    try:
        target_st = orig.stat()
    except OSError:
        return False
    loser_inode = (target_st.st_dev, target_st.st_ino)
    if not has_live_kept_copy(project, state, hashes=hashes, loser_inode=loser_inode):
        logger.warning(
            "Not moving duplicate %s back to trash on rollback: no kept copy on disk is verified as the file that was encoded "
            "(run 'picurate project sync' and 'picurate dedupe run')",
            orig,
        )
        return False
    if not orig.is_symlink() and loser_inode in protected_inodes:
        logger.warning(
            "Not moving %s back to trash on rollback: an active item in the project shares the same file on disk",
            orig,
        )
        return False
    if item in hashes and not orig.is_symlink() and file_digest(orig) != hashes[item][1]:
        logger.warning(
            "Not moving %s back to trash on rollback: source contents differ from encoded digest",
            orig,
        )
        return False
    return True


def active_kept_inodes(project: Project, states: Sequence[dict]) -> set[tuple[int, int]]:
    inodes: set[tuple[int, int]] = set()
    for st in states:
        item = st["item_id"]
        if st["excluded"] or project.items[item]["missing"]:
            continue
        orig = project.original_path(item)
        try:
            tst = orig.stat()
            if stat_mod.S_ISREG(tst.st_mode):
                inodes.add((tst.st_dev, tst.st_ino))
        except OSError:
            pass
    return inodes


_CHANGED_MESSAGE = (
    "Not trashing %s: the file is not verified as the file that was excluded (its size or mtime differs from the "
    "project's record or from its embeddings row; run 'picurate project sync' and 'picurate dedupe run')"
)


def trash_candidates(project: Project, move_type: str = "all") -> list[dict]:
    """States of the excluded images ``gc --trash-excluded`` would move."""
    if move_type not in MOVE_TYPES:
        raise ValueError(f"Unknown move type {move_type!r}")
    wanted = {"dedupe", "human"} if move_type == "all" else {move_type}
    all_states = project.states(captions=False)
    protected_inodes = active_kept_inodes(project, all_states)
    hashes = project.content_hashes()
    out: list[dict] = []
    unverified = 0
    for state in all_states:
        if not state["excluded"] or state["excluded_by"]["by"] not in wanted:
            continue
        item = state["item_id"]
        orig = project.original_path(item)
        if not orig.is_file():
            continue
        try:
            target_st = orig.stat()
        except OSError:
            continue
        loser_inode = (target_st.st_dev, target_st.st_ino)
        if not has_live_kept_copy(project, state, hashes=hashes, loser_inode=loser_inode):
            unverified += 1
            if hashes:
                logger.warning(
                    "Not trashing duplicate %s: no kept copy on disk is verified as the file that was encoded "
                    "(run 'picurate project sync' and 'picurate dedupe run')",
                    orig,
                )
            continue
        if not orig.is_symlink() and loser_inode in protected_inodes:
            logger.warning("Not trashing %s: an active item in the project shares the same file on disk", orig)
            continue
        if changed_since_recorded(project, state, orig, target_st, hashes):
            logger.warning(_CHANGED_MESSAGE, orig)
            continue
        out.append(state)
    if unverified and not hashes:
        logger.warning(
            "Not trashing %d duplicates: the project has no embeddings to verify their kept copies with (run 'picurate dedupe run')",
            unverified,
        )
    return out


def preview_trash_captions(project: Project, candidates: Sequence[dict]) -> list[tuple[Path, Path]]:
    """Caption moves ``trash_excluded`` would perform for ``candidates`` (honoring shared-caption protection)."""
    will_trash = project.trashed | {st["item_id"] for st in candidates}
    sidecars = tag_captions.sidecar_digests(project.directory / tag_captions.TAGS)
    still_active: set[Path] = set()
    for item, row in project.items.items():
        if item in will_trash or row["missing"]:
            continue
        captions = caption_paths(project, item, sidecars)
        if captions is not None:
            still_active.add(captions[0])
    moves: list[tuple[Path, Path]] = []
    seen_src: set[Path] = set()
    for st in candidates:
        item = st["item_id"]
        captions = caption_paths(project, item, sidecars)
        if captions is None:
            continue
        src, dst = captions
        if src in still_active or src in seen_src or not src.exists() or dst.exists():
            continue
        if project.items[item]["caption_path"] is None and file_digest(src) != sidecars[item]:
            continue
        seen_src.add(src)
        moves.append((src, dst))
    return moves


def trash_excluded(
    project: Project,
    move_type: str = "all",
    progress: Callable[[int, int], None] = lambda done, total: None,
) -> int:
    """Move the :func:`trash_candidates` into the project's trash as one undoable operation."""
    reconcile_trash(project)
    candidates = trash_candidates(project, move_type)
    if not candidates:
        return 0
    sidecars = tag_captions.sidecar_digests(project.directory / tag_captions.TAGS)
    active_users = active_caption_users(project, sidecars)
    hashes = project.content_hashes()
    protected_inodes = active_kept_inodes(project, project.states(captions=False))
    op = project.begin_op("trash", f"{len(candidates)} excluded images ({move_type})")
    for done, state in enumerate(candidates):
        progress(done, len(candidates))
        item = state["item_id"]
        orig = project.original_path(item)
        try:
            target_st = orig.stat()
        except OSError as error:
            logger.error("Cannot stat %s before moving to the trash: %s", orig, error)
            continue
        loser_inode = (target_st.st_dev, target_st.st_ino)
        if not has_live_kept_copy(project, state, hashes=hashes, loser_inode=loser_inode):
            logger.warning("Not trashing duplicate %s: no kept copy on disk is verified as the file that was encoded", orig)
            continue
        if not orig.is_symlink() and loser_inode in protected_inodes:
            logger.warning("Not trashing %s: an active item in the project shares the same file on disk", orig)
            continue
        if changed_since_recorded(project, state, orig, target_st, hashes):
            logger.warning(_CHANGED_MESSAGE, orig)
            continue
        with project._lock:
            project.db.execute("BEGIN")
            try:
                project._write(item, TRASHED, "true", op)
                project.db.execute("COMMIT")
            except BaseException:
                project.db.execute("ROLLBACK")
                project.trashed.discard(item)
                raise
        captions = caption_paths(project, item, sidecars)
        if captions is not None and captions[0] in active_users:
            active_users[captions[0]].discard(item)
        try:
            move_file(orig, project.trash_path(item))
        except OSError as error:
            logger.error("Cannot move %s to the trash: %s", orig, error)
            if captions is not None and not project.items[item]["missing"]:
                active_users.setdefault(captions[0], set()).add(item)
            with project._lock:
                project.db.execute("BEGIN")
                try:
                    project._write(item, TRASHED, None, op)  # back where the operation started: no history entry
                    project.db.execute("COMMIT")
                except BaseException:
                    project.db.execute("ROLLBACK")
                    raise
            continue
        move_caption(project, item, True, sidecars, active_users)
    progress(len(candidates), len(candidates))
    return op


def trash_gone(project: Project) -> list[bytes]:
    """Trashed items whose file was removed from the trash by hand (and has no file left at its original path in
    its available mounted source folder)."""
    mounted: dict[bytes, bool] = {}
    return [
        item
        for item in project.trashed
        if not project.trash_path(item).exists()
        and source_mounted(project, project.items[item]["source_id"], mounted)
        and not project.original_path(item).exists()
    ]


def artifacts_in_use(project: Project) -> set[str]:
    """Project-relative paths of the LaMa masks and patches that the current state or the history refers to."""
    used = set()
    rows = project.db.execute(
        "SELECT value FROM state WHERE field = 'fills' UNION ALL"
        " SELECT previous FROM history WHERE field = 'fills' UNION ALL SELECT value FROM history WHERE field = 'fills'"
    )
    for (encoded,) in rows:
        for fill in json.loads(encoded) if encoded else []:
            used.update(fill[key] for key in ("mask", "patch") if key in fill)
    return used


def gc_project(
    project: Project,
    *,
    keep_revisions: int | None = None,
    older_than: float | None = None,
    dry_run: bool = False,
) -> dict:
    """Prune old history entries, empty operations, unreferenced LaMa artifacts, and hand-removed trash items."""
    gone = trash_gone(project)
    removed = [project.trash_path(item) for item in gone]
    if gone and not dry_run:
        project.remove_items(gone)
    conditions, args = [], []
    if keep_revisions is not None:
        conditions.append("(SELECT COUNT(*) FROM history n WHERE n.item = h.item AND n.field = h.field AND n.seq > h.seq) >= ?")
        args.append(keep_revisions)
    if older_than is not None:
        conditions.append("(SELECT at FROM ops WHERE id = h.op) < ?")
        args.append(time.time() - older_than)
    prune = "SELECT seq FROM history h WHERE " + (" AND ".join(conditions) if conditions else "0")
    empty_ops = "SELECT id FROM ops WHERE id NOT IN (SELECT op FROM history) AND id NOT IN (SELECT op FROM state)"
    with project._lock:
        project.db.execute("BEGIN")
        try:
            entries = project.db.execute(f"SELECT COUNT(*) FROM ({prune})", args).fetchone()[0]
            project.db.execute(f"DELETE FROM history WHERE seq IN ({prune})", args)
            ops = [row[0] for row in project.db.execute(empty_ops)]
            project.db.execute(f"DELETE FROM ops WHERE id IN ({empty_ops})")
            used = artifacts_in_use(project)
            project.db.execute("ROLLBACK" if dry_run else "COMMIT")
        except BaseException:
            project.db.execute("ROLLBACK")
            raise
    artifacts = sorted(
        path
        for name in ARTIFACT_DIRS
        for file in (project.directory / name).iterdir()
        if file.is_file() and (path := f"{name}/{file.name}") not in used
    )
    if not dry_run:
        for path in artifacts:
            (project.directory / path).unlink()
        project.db.execute("VACUUM")
    return {"entries": entries, "ops": ops, "artifacts": artifacts, "removed": removed}
