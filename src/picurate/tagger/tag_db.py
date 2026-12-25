"""SQLite store of tagger scores, so captions can be rendered again (other style, thresholds, filters) without the GPU.

Layout:

* ``meta``: key/value. The binding (model id with revision, dtype, score floor) is checked on open, like the embedding
  database's model id: scores of a different model, precision or floor are never mixed into one file. The checkpoint's
  per-category thresholds are kept too, so exporting needs neither the model nor the network.
* ``tags``: the model's vocabulary, ``id`` = output index, Danbooru name, category (general/character/copyright/
  artist/meta/rating).
* ``images``: one row per tagged image: the item ID with the source ID and relative path it was derived from (see
  :mod:`picurate.common.images`), and the same file metadata as the embedding database (mtime, size, width, height,
  format). The integer ``id`` keeps the score rows small.
* ``scores``: ``(image_id, tag_id, prob)`` for every tag scoring at least the floor, plus all rating tags (the rating is
  an argmax). Small rows, so ``WITHOUT ROWID``; ``(tag_id, prob)`` is indexed for "which images have tag X" queries.
* ``sidecars``: the BLAKE3 of the caption ``export`` last wrote next to each image, so the next export knows the file
  is its own and may replace it.

The caption options (``picurate tag configure``) are kept in ``meta`` as ``caption_options``; they are not part of the
binding and survive a rebind. The project reads the database (:mod:`picurate.project.captions`) without writing it.

Each batch is written in one transaction (image rows and their scores together), so an interrupted update leaves only
complete images behind and the next update, comparing mtimes, carries on where it stopped. A file of another schema
version, or with scores of another image decode policy, is refused on every open; ``picurate tag update
--force-update`` rebuilds it.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..common.images import DECODE_POLICY_WHITE255, ImageRecord
from .captions import Vocabulary

SCHEMA_VERSION = "3"
default_score_floor = 0.05

_META = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""
_SCHEMA = """
CREATE TABLE IF NOT EXISTS tags (
    id       INTEGER PRIMARY KEY,
    name     TEXT NOT NULL UNIQUE,
    category TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS images (
    id        INTEGER PRIMARY KEY,
    item      BLOB NOT NULL UNIQUE,
    source_id BLOB NOT NULL,
    path      TEXT NOT NULL,
    mtime  REAL NOT NULL,
    size   INTEGER NOT NULL,
    width  INTEGER NOT NULL,
    height INTEGER NOT NULL,
    format TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS scores (
    image_id INTEGER NOT NULL REFERENCES images (id) ON DELETE CASCADE,
    tag_id   INTEGER NOT NULL REFERENCES tags (id),
    prob     REAL NOT NULL,
    PRIMARY KEY (image_id, tag_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS scores_tag ON scores (tag_id, prob);
CREATE TABLE IF NOT EXISTS sidecars (
    item   BLOB PRIMARY KEY,
    digest BLOB NOT NULL
) WITHOUT ROWID;
"""

# Keys that must match for scores to be comparable.
_BINDING_KEYS = ("schema_version", "model_id", "dtype", "score_floor", "decode_policy")
CAPTION_OPTIONS = "caption_options"
# The one remedy for a database this version cannot use. Every command that opens the database shows it, so it names
# the command, not an option of the command that happens to run.
_REBUILD_HINT = "Run 'picurate tag update --force-update' on the project to re-tag everything."


class TagDBMismatchError(RuntimeError):
    """The database holds scores of a different model, precision, floor, decode policy or schema than requested."""


@dataclass(frozen=True, slots=True)
class Binding:
    model_id: str
    dtype: str
    score_floor: float
    decode_policy: str = DECODE_POLICY_WHITE255

    def as_meta(self) -> dict[str, str]:
        return {
            "schema_version": SCHEMA_VERSION,
            "model_id": self.model_id,
            "dtype": self.dtype,
            "score_floor": repr(self.score_floor),
            "decode_policy": self.decode_policy,
        }


class TagDB:
    def __init__(self, path: str, *, create: bool = True, rebuild: bool = False, readonly: bool = False):
        """Open ``path`` (created unless ``create`` is false or ``readonly``). A file whose scores this version of the
        tool cannot use (another schema version or image decode policy) raises :class:`TagDBMismatchError`, read-only
        or not. ``rebuild`` opens it for ``--force-update`` instead: another schema version is emptied here, and
        :meth:`bind` drops the scores of another decode policy. The caption options are kept in both cases."""
        if (readonly or not create) and not os.path.exists(path):
            raise FileNotFoundError(f"Tag database {path} does not exist")
        self.path = path
        if readonly:
            self.conn = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
            self._refuse_unusable()
            return
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.execute("PRAGMA synchronous = NORMAL")
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(_META)
        if not rebuild:
            self._refuse_unusable()
        elif self.get_meta("schema_version") not in (None, SCHEMA_VERSION):
            for table in ("scores", "images", "tags", "sidecars"):
                self.conn.execute(f"DROP TABLE IF EXISTS {table}")
            self.conn.execute("DELETE FROM meta WHERE key != ?", (CAPTION_OPTIONS,))
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    def _refuse_unusable(self) -> None:
        """Close and raise if the stored scores cannot be used by this version of the tool. This is the part of the
        binding that is known without a model; :meth:`bind` compares the rest against the model that tags."""
        why = None
        version = self.get_meta("schema_version")
        if version not in (None, SCHEMA_VERSION):
            why = f"uses schema version {version}, but this version of the tool needs {SCHEMA_VERSION}"
        elif self.get_meta("model_id") is not None and self.get_meta("decode_policy") != DECODE_POLICY_WHITE255:
            # A bound database without image rows holds no scores of the other policy: nothing can be misread.
            if self.conn.execute("SELECT 1 FROM images LIMIT 1").fetchone() is not None:
                policy = self.get_meta("decode_policy") or "legacy (pre-canonical RGB8)"
                why = f"was tagged with image decode policy {policy!r}, not {DECODE_POLICY_WHITE255!r}"
        if why is not None:
            self.conn.close()
            raise TagDBMismatchError(f"Tag database {self.path} {why}. {_REBUILD_HINT}")

    def __enter__(self) -> TagDB:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()

    # -- meta / binding --------------------------------------------------------------------------------------------

    def get_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else row[0]

    def _set_meta(self, items: dict[str, str]) -> None:
        self.conn.executemany("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", items.items())

    @property
    def score_floor(self) -> float | None:
        value = self.get_meta("score_floor")
        return None if value is None else float(value)

    def bind(self, binding: Binding, vocab: Vocabulary, *, reset_on_mismatch: bool = False) -> None:
        """Bind a fresh database to ``binding`` and store the vocabulary; check an existing one against it.

        On a mismatch, ``reset_on_mismatch`` drops every row and rebinds (``--force-update``); otherwise it raises.
        """
        wanted = binding.as_meta()
        current = {k: self.get_meta(k) for k in _BINDING_KEYS}
        if current["model_id"] is not None:
            diff = {k: (current[k], wanted[k]) for k in _BINDING_KEYS if current[k] != wanted[k]}
            if not diff:
                return
            if not reset_on_mismatch:
                why = "; ".join(f"{k} is {have!r}, {want!r} requested" for k, (have, want) in diff.items())
                raise TagDBMismatchError(f"Tag database {self.path}: {why}. {_REBUILD_HINT}")
        with self.conn:
            self.conn.execute("DELETE FROM scores")
            self.conn.execute("DELETE FROM images")
            self.conn.execute("DELETE FROM tags")
            self.conn.execute("DELETE FROM meta WHERE key != ?", (CAPTION_OPTIONS,))
            category = {i: cat for cat, sl in vocab.slices.items() for i in range(sl.start, sl.stop)}
            self.conn.executemany(
                "INSERT INTO tags (id, name, category) VALUES (?, ?, ?)", ((i, t, category[i]) for i, t in enumerate(vocab.tags))
            )
            self._set_meta({**wanted, "category_thresholds": json.dumps(vocab.thresholds)})

    def caption_options(self) -> dict | None:
        """What ``picurate tag configure`` recorded: ``{"options": CaptionOptions JSON, "combine": mode}``."""
        value = self.get_meta(CAPTION_OPTIONS)
        return None if value is None else json.loads(value)

    def set_caption_options(self, value: dict) -> None:
        with self.conn:
            self._set_meta({CAPTION_OPTIONS: json.dumps(value, ensure_ascii=False)})

    def binding_key(self) -> tuple:
        return tuple(self.get_meta(k) for k in _BINDING_KEYS)

    def vocabulary(self) -> Vocabulary:
        """The stored vocabulary in the checkpoint-config shape ``Vocabulary`` reads."""
        rows = self.conn.execute("SELECT id, name, category FROM tags ORDER BY id").fetchall()
        if not rows:
            raise RuntimeError(f"Tag database {self.path} is empty; run 'picurate tag update' first.")
        split: list[list] = []
        for i, (tag_id, _, cat) in enumerate(rows):
            if tag_id != i:
                raise RuntimeError(f"Tag database {self.path}: tag ids are not contiguous; it is corrupt.")
            if split and split[-1][0] == cat:
                split[-1][1] += 1
            else:
                split.append([cat, 1])
        thresholds = json.loads(self.get_meta("category_thresholds") or "{}")
        return Vocabulary.from_config({"tags": [r[1] for r in rows], "tags_split": split, "category_best_threshold": thresholds})

    # -- images ----------------------------------------------------------------------------------------------------

    def __len__(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]

    def load_index(self) -> dict[bytes, float]:
        """``{item_id: mtime}`` of every tagged image."""
        return dict(self.conn.execute("SELECT item, mtime FROM images"))

    def store(self, rows: Iterable[tuple[ImageRecord, np.ndarray]], vocab: Vocabulary) -> None:
        """Replace the scores of these images with ``probs`` (one full output vector each), in one transaction."""
        floor = self.score_floor
        if floor is None:
            raise RuntimeError("Database is not bound to a model")
        floor_cmp = np.float32(floor)
        rating = np.zeros(len(vocab.tags), dtype=bool)
        rating[vocab.slices["rating"]] = True
        with self.conn:
            for rec, probs in rows:
                self.conn.execute("DELETE FROM images WHERE item = ?", (rec.id,))
                cur = self.conn.execute(
                    "INSERT INTO images (item, source_id, path, mtime, size, width, height, format) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (rec.id, rec.source_id, rec.path, float(rec.mtime), int(rec.size), int(rec.width), int(rec.height), rec.format),
                )
                th = floor_cmp if probs.dtype == np.float32 else floor
                idx = np.flatnonzero((probs >= th) | rating)
                self.conn.executemany(
                    "INSERT INTO scores (image_id, tag_id, prob) VALUES (?, ?, ?)",
                    ((cur.lastrowid, int(i), float(probs[i])) for i in idx),
                )

    def delete(self, ids: Sequence[bytes]) -> None:
        with self.conn:
            self.conn.executemany("DELETE FROM images WHERE item = ?", ((i,) for i in ids))
            self.conn.executemany("DELETE FROM sidecars WHERE item = ?", ((i,) for i in ids))

    def scores(self, items: Collection[bytes] | None, num_tags: int) -> Iterator[tuple[ImageRecord, np.ndarray]]:
        """The scores of ``items`` (None: every image) as dense vectors; many items in one pass over the scores."""
        columns = "id, path, mtime, size, width, height, format, source_id, item"
        if items is not None and len(items) <= 1000:
            for item in items:
                row = self.conn.execute(f"SELECT {columns} FROM images WHERE item = ?", (item,)).fetchone()
                if row is not None:
                    probs = np.zeros(num_tags, dtype=np.float32)
                    for tag_id, prob in self.conn.execute("SELECT tag_id, prob FROM scores WHERE image_id = ?", (row[0],)):
                        probs[tag_id] = prob
                    yield ImageRecord(*row[1:]), probs
            return
        records = {row[0]: ImageRecord(*row[1:]) for row in self.conn.execute(f"SELECT {columns} FROM images")}
        current, probs = None, None
        for image_id, tag_id, prob in self.conn.execute("SELECT image_id, tag_id, prob FROM scores ORDER BY image_id"):
            if image_id != current:
                if current is not None and (items is None or records[current].id in items):
                    yield records[current], probs
                current, probs = image_id, np.zeros(num_tags, dtype=np.float32)
            probs[tag_id] = prob
        if current is not None and (items is None or records[current].id in items):
            yield records[current], probs

    def tag_scores(self, tag_id: int) -> list[tuple[bytes, float]]:
        """``(item, probability)`` of the images whose score for one tag reached the floor (the others scored less)."""
        return self.conn.execute(
            "SELECT i.item, s.prob FROM scores s JOIN images i ON i.id = s.image_id WHERE s.tag_id = ?", (tag_id,)
        ).fetchall()

    def sidecars(self) -> dict[bytes, bytes]:
        """``{item: BLAKE3 of the caption export last wrote next to it}``."""
        return dict(self.conn.execute("SELECT item, digest FROM sidecars"))

    def record_sidecars(self, rows: Iterable[tuple[bytes, bytes]]) -> None:
        with self.conn:
            self.conn.executemany("INSERT OR REPLACE INTO sidecars (item, digest) VALUES (?, ?)", rows)
