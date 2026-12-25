"""Read-only cross-stage inspection for dataset projects (content hashes, export snapshots, status summaries)."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING

from ..common.images import DECODE_POLICY_GREY128
from ..dedupe.db_store import SCHEMA_VERSION as EMBEDDING_SCHEMA
from . import captions as tag_captions
from .storage import EMBEDDINGS, REVIEW, REVIEW_STATUSES

if TYPE_CHECKING:
    from .project import Project

logger = logging.getLogger(__name__)


def content_hashes(project: Project) -> dict[bytes, tuple[float, bytes]]:
    """``{item: (mtime, BLAKE3)}`` as of encoding, from the project's embedding database; empty without one."""
    path = project.directory / EMBEDDINGS
    if not path.exists():
        return {}
    conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        version = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        if version is None or version[0] != EMBEDDING_SCHEMA:
            logger.warning("%s has another schema version; source images are not checked against it", path)
            return {}
        return {row[0]: (row[1], row[2]) for row in conn.execute("SELECT id, mtime, blake3 FROM embeddings")}
    finally:
        conn.close()


def export_snapshot(project: Project, states, fmt: str) -> dict:
    hashes = content_hashes(project)
    return {
        "project_id": project.settings["project_id"],
        "format": fmt,
        "items": [
            {
                "state": {**state, "item_id": state["item_id"].hex()},
                "source_path": str(project.source_path(state["item_id"])),
                "output_stem": project.items[state["item_id"]]["output_stem"],
                "content": (
                    [hashes[state["item_id"]][0], hashes[state["item_id"]][1].hex()] if state["item_id"] in hashes else None
                ),
            }
            for state in states
        ],
    }


def status_summary(project: Project) -> dict:
    """Collect a complete read-only status snapshot of the project and its stage databases."""
    from ..common.config import effective_backend_config, load_project_backend_config
    from ..dedupe.review import ReviewDB
    from ..tagger.tag_db import TagDB, TagDBMismatchError

    states = project.states(captions=False)
    source_counts: dict[bytes, int] = {}
    for row in project.items.values():
        sid = row["source_id"]
        source_counts[sid] = source_counts.get(sid, 0) + 1

    sources = [
        {
            "id": sid.hex()[:12],
            "path": str(path),
            "exists": Path(path).exists(),
            "items": source_counts.get(sid, 0),
        }
        for sid, path in project.sources.items()
    ]

    total = len(project.items)
    missing = trashed = excluded_dedupe = excluded_human = active = 0
    review_counts = {k: 0 for k in REVIEW_STATUSES}
    active_ids: set[bytes] = set()
    for st in states:
        item = st["item_id"]
        if project.items[item]["missing"]:
            missing += 1
            continue
        by = st["excluded_by"]
        if by is not None:
            kind = by["by"]
            if kind == "trash":
                trashed += 1
            elif kind == "human":
                excluded_human += 1
            else:
                excluded_dedupe += 1
            continue
        active += 1
        active_ids.add(item)
        rs = st.get("review_status") or "unreviewed"
        review_counts[rs] = review_counts.get(rs, 0) + 1

    # Count from database state alone (excluded, not trashed, not missing) so status never stats source images
    # or reads embeddings.sqlite; on-disk kept-copy and inode guards run in `gc --trash-excluded`.
    trash_count = excluded_dedupe + excluded_human

    # Embeddings database summary
    emb_info = None
    emb_path = project.directory / EMBEDDINGS
    if emb_path.exists():
        conn = sqlite3.connect(f"{emb_path.as_uri()}?mode=ro", uri=True)
        try:
            meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
            encoded_ids = (
                {row[0] for row in conn.execute("SELECT id FROM embeddings")}
                if meta.get("schema_version") == EMBEDDING_SCHEMA
                else set()
            )
            policy_ok = len(encoded_ids) == 0 or meta.get("decode_policy") == DECODE_POLICY_GREY128
            schema_ok = meta.get("schema_version") == EMBEDDING_SCHEMA and policy_ok
            if schema_ok:
                act_enc = len(active_ids & encoded_ids)
                emb_info = {
                    "model_id": meta.get("model_id"),
                    "dim": int(meta["dim"]) if meta.get("dim") else None,
                    "dtype": meta.get("dtype"),
                    "encoder_dtype": meta.get("encoder_dtype"),
                    "decode_policy": meta.get("decode_policy"),
                    "rows": len(encoded_ids),
                    "active_encoded": act_enc,
                    "active_unencoded": len(active_ids) - act_enc,
                    "schema_mismatch": False,
                }
            else:
                # ``schema_mismatch`` says that the rows cannot be used as they are; ``mismatch`` names the cause.
                emb_info = {
                    "schema_mismatch": True,
                    "mismatch": "decode_policy" if meta.get("schema_version") == EMBEDDING_SCHEMA else "schema_version",
                    "schema_version": meta.get("schema_version"),
                    "decode_policy": meta.get("decode_policy"),
                    "expected_decode_policy": DECODE_POLICY_GREY128,
                }
        finally:
            conn.close()

    # Review database summary
    rev_info = None
    rev_path = project.directory / REVIEW
    if rev_path.exists():
        try:
            rev = ReviewDB(str(rev_path))
            try:
                rev_info = {
                    "model_id": rev.get_meta("model_id"),
                    "policy": rev.get_meta("policy"),
                    "review_threshold": rev.review_threshold,
                    "auto_threshold": rev.auto_threshold,
                    "pixel_check": rev.get_meta("pixel_check") or "off",
                    "counts": rev.counts(),
                    "excluded": rev.excluded_count(),
                    "schema_mismatch": False,
                }
            finally:
                rev.close()
        except ValueError as exc:
            rev_info = {"schema_mismatch": True, "error": str(exc)}

    # Tag database summary
    tag_info = None
    tag_path = project.directory / tag_captions.TAGS
    if tag_path.exists():
        try:
            tdb = TagDB(str(tag_path), readonly=True)
            try:
                tagged_ids = set(tdb.load_index())
                act_tag = len(active_ids & tagged_ids)
                opts, combine = tag_captions.settings(tdb)
                tag_info = {
                    "model_id": tdb.get_meta("model_id"),
                    "dtype": tdb.get_meta("dtype"),
                    "score_floor": tdb.score_floor,
                    "rows": len(tagged_ids),
                    "active_tagged": act_tag,
                    "active_untagged": len(active_ids) - act_tag,
                    "caption_style": opts.style,
                    "caption_combine": combine,
                    "schema_mismatch": False,
                }
            finally:
                tdb.close()
        except TagDBMismatchError as exc:
            tag_info = {"schema_mismatch": True, "error": str(exc)}

    ops_count = int(project.db.execute("SELECT COUNT(*) FROM ops").fetchone()[0])

    return {
        "directory": str(project.directory),
        "project_id": project.settings["project_id"],
        "sources": sources,
        "images": {
            "total": total,
            "active": active,
            "missing": missing,
            "trashed": trashed,
            "excluded_total": excluded_dedupe + excluded_human,
            "excluded_dedupe": excluded_dedupe,
            "excluded_human": excluded_human,
            "trash_candidates": trash_count,
            "review": review_counts,
        },
        "embeddings": emb_info,
        "review": rev_info,
        "tags": tag_info,
        "ops_count": ops_count,
        "backend": effective_backend_config(project.directory),
        "backend_override": load_project_backend_config(project.directory),
    }
