"""Project schema, constants, atomic JSON I/O, and filesystem safety helpers."""

from __future__ import annotations

import errno
import json
import os
import shutil
from pathlib import Path

from ..common.images import STANDALONE_SOURCE

SCHEMA_VERSION = 5
# What a project imports, and what an export refuses to overwrite: static formats a training pipeline reads.
EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
REVIEW_STATUSES = ("unreviewed", "approved", "skip")
# Human decision fields and their defaults. The caption's default is the derived caption, see Project.state.
# image_size: the (EXIF-oriented) size the crop and fills were made on; a source of another size refuses them.
DEFAULTS = {"caption": None, "crop": None, "fills": [], "image_size": None, "review_status": "unreviewed", "exclusion": None}
COMMIT_EVERY = 1000
ITEM_COLUMNS = ("id", "source_id", "path", "size", "mtime_ns", "caption", "caption_path", "output_stem", "missing")
ARTIFACT_DIRS = ("masks", "patches")
TRASH = "trash"
TRASHED = "trashed"  # history field of gc --trash-excluded: "true" while the image is in the trash, else no row
MOVE_TYPES = ("dedupe", "human", "all")
EMBEDDINGS = "embeddings.sqlite"  # written by picurate dedupe; only read here, for the content hashes
REVIEW = "review.sqlite"  # written by picurate dedupe and the curation GUI; only read here, for the exclusions
LOCKS = {
    "project": "The project is open in another editor",
    "review": "The review database is in use (the GUI or a 'picurate dedupe' run)",
    "tags": "The tag database is in use by another 'picurate tag' command",
}

SCHEMA = """
CREATE TABLE items (
    id BLOB PRIMARY KEY,
    source_id BLOB NOT NULL,
    path TEXT NOT NULL,             -- relative to the source folder, '/'-separated
    size INTEGER NOT NULL,          -- as of the import or the last sync
    mtime_ns INTEGER NOT NULL,
    caption TEXT,                   -- imported from caption_path, NULL if there was none
    caption_path TEXT,
    output_stem TEXT NOT NULL,
    missing INTEGER NOT NULL DEFAULT 0  -- not found by the last sync
);
CREATE TABLE ops (
    id INTEGER PRIMARY KEY,
    at REAL NOT NULL,
    kind TEXT NOT NULL,             -- edit, rollback, ...
    description TEXT
);
CREATE TABLE state (
    item BLOB NOT NULL,
    field TEXT NOT NULL,
    value TEXT NOT NULL,            -- JSON
    op INTEGER NOT NULL,
    PRIMARY KEY (item, field)
) WITHOUT ROWID;
CREATE TABLE history (
    seq INTEGER PRIMARY KEY,
    op INTEGER NOT NULL,
    item BLOB NOT NULL,
    field TEXT NOT NULL,
    previous TEXT,                  -- JSON before the operation; NULL = the default
    value TEXT                      -- JSON after it; NULL = the default
);
CREATE INDEX history_item ON history (item, field, seq);
CREATE INDEX history_op ON history (op);
"""


def new_source_id() -> bytes:
    while (value := os.urandom(32)) == STANDALONE_SOURCE:
        pass
    return value


def safe_relative(value) -> Path:
    path = Path(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"Invalid project-relative path: {value}")
    return path


def atomic_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def move_file(source: Path, target: Path) -> None:
    """Move a file, also across filesystems, without ever leaving neither copy complete: a cross-device move copies
    to a temporary name next to the target, checks the size, renames it into place and only then removes the
    source. Refuses to replace an existing target."""
    if target.exists():
        raise FileExistsError(errno.EEXIST, "Target exists", str(target))
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(source, target)
        return
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
    temporary = target.with_name(f".{target.name}.picurate-partial")
    shutil.copy2(source, temporary)
    if temporary.stat().st_size != source.stat().st_size:
        temporary.unlink()
        raise OSError(f"Copy of {source} is incomplete")
    os.replace(temporary, target)
    source.unlink()


def validate_source(path, state: dict) -> str | None:
    """Raise if the source image is missing; return a warning if its size or mtime differs from the recorded one.
    Whether the edits still fit is decided by the image size (see :func:`check_image_size`)."""
    try:
        stat = Path(path).stat()
    except OSError as error:
        raise ValueError(f"Source image missing: {path}") from error
    if (stat.st_size, stat.st_mtime_ns) != (state["source"]["size"], state["source"]["mtime_ns"]):
        return f"Source file changed since import or the last sync: {path}"
    return None


def check_image_size(size: tuple[int, int], state: dict) -> None:
    """Refuse edits made on an image of another size than ``size``."""
    recorded = state.get("image_size")
    if recorded is not None and list(size) != list(recorded):
        raise ValueError(
            f"The source image is now {size[0]}×{size[1]}, but its crop and fills were made on {recorded[0]}×{recorded[1]}"
        )
