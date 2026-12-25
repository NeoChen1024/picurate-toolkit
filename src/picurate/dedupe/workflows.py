"""Deduplication workflow orchestration helpers shared by the ``picurate dedupe`` commands."""

from __future__ import annotations

import contextlib
import logging
import os
import stat as stat_mod
import tempfile
from collections.abc import Callable, Generator
from pathlib import Path

import click
import humanize
import numpy as np
import tqdm
from click.core import ParameterSource

from ..common.config import resolve_siglip_backend
from ..common.images import ImageRecord, Item, Roots, standalone_items, standalone_roots
from ..common.native_client import NativeDaemonError
from ..project.project import EMBEDDINGS, Project
from .db_store import EmbeddingDB, ModelMismatchError, load_database
from .dedupe import find_cross_pairs, move_to_trash
from .encoder import (
    ImageEncoder,
    NativeImageEncoder,
    NativeLocalImageEncoder,
    default_model_id,
    default_seq_len,
)
from .encoding_pipeline import update_database
from .keeping import PolicyError, load_policies
from .pixel_check import PixelVerdict, check_pairs
from .review import ReviewDB
from .similarity import DistanceIndex

logger = logging.getLogger(__name__)


def resolve_device(device: str | None, *, native_model_dir: str | None = None, native_endpoint: str | None = None) -> str:
    if device is not None:
        return device
    if native_model_dir or native_endpoint:
        return "cpu"
    import torch

    torch.set_float32_matmul_precision("highest")  # distance math must not silently use TF32
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_batch_size(
    batch_size: int | None,
    device: str,
    *,
    native_model_dir: str | None = None,
    native_endpoint: str | None = None,
) -> int:
    if batch_size is not None:
        return batch_size
    if not native_model_dir and not native_endpoint and device.startswith("cuda"):
        return 16
    return 4


def progress_factory(desc: str, unit: str) -> Callable[[int], Callable[[int], object]]:
    def factory(total: int) -> Callable[[int], object]:
        bar = tqdm.tqdm(total=total, desc=desc, unit=unit)
        return bar.update

    return factory


@contextlib.contextmanager
def progress_bar(total: int, desc: str, unit: str = "image") -> Generator[Callable[[int], object], None, None]:
    bar = tqdm.tqdm(total=total, desc=desc, unit=unit)
    try:
        yield bar.update
    finally:
        bar.close()


def resolve_backend_args(
    project_dir: str | None,
    *,
    device: str | None,
    batch_size: int | None,
    seq_len: int | None,
    native_model_dir: str | None,
    native_isa: str | None,
    native_endpoint: str | None,
    uses_matching_device: bool = True,
) -> tuple[str, int, int, str | None, str, str | None]:
    try:
        resolved = resolve_siglip_backend(
            project_dir,
            native_model_dir=native_model_dir,
            native_endpoint=native_endpoint,
            native_isa=native_isa,
            device=device,
            batch_size=batch_size,
            seq_len=seq_len,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    is_native = bool(resolved.native_model_dir or resolved.native_endpoint)
    ctx = click.get_current_context(silent=True)
    if is_native and ctx is not None:
        target_desc = (
            f"native daemon {resolved.native_endpoint}"
            if resolved.native_endpoint is not None
            else f"native model dir {resolved.native_model_dir}"
        )
        ignored: list[str] = []
        if ctx.get_parameter_source("compile_") == ParameterSource.COMMANDLINE:
            ignored.append("--compile")
        if ctx.get_parameter_source("device") == ParameterSource.COMMANDLINE:
            if not uses_matching_device:
                ignored.append("--device")
            elif device is not None and device != "cpu":
                logger.warning(
                    "Active image encoder is %s (CPU); --device %s applies only to similarity matching",
                    target_desc,
                    device,
                )
        if ignored:
            logger.warning(
                "Active image encoder is %s; ignoring PyTorch CLI option(s): %s "
                "(set backend mode to 'pytorch' or unset native backend config to run PyTorch)",
                target_desc,
                ", ".join(ignored),
            )

    eff_device = resolve_device(
        resolved.device, native_model_dir=resolved.native_model_dir, native_endpoint=resolved.native_endpoint
    )
    eff_batch = resolve_batch_size(
        resolved.batch_size, eff_device, native_model_dir=resolved.native_model_dir, native_endpoint=resolved.native_endpoint
    )
    return (
        eff_device,
        eff_batch,
        resolved.seq_len,
        resolved.native_model_dir,
        resolved.native_isa,
        resolved.native_endpoint,
    )


@contextlib.contextmanager
def open_encoder(
    model_id: str,
    device: str,
    dtype: str | None = None,
    *,
    compile_: bool = False,
    seq_len: int = default_seq_len,
    native_model_dir: str | None = None,
    native_isa: str = "auto",
    native_endpoint: str | None = None,
    clip_encoder_cls: Callable | None = None,
) -> Generator[ImageEncoder, None, None]:
    if native_model_dir and native_endpoint:
        raise click.ClickException("Specify only one of --native-model-dir or --native-endpoint, not both.")
    if native_model_dir:
        if model_id != default_model_id:
            raise click.ClickException(
                "--native-model-dir uses the packed SigLIP2 directory and cannot be combined with a custom --model-id."
            )
        if dtype is not None:
            raise click.ClickException(
                "--dtype does not apply with --native-model-dir (precision is fixed by the model directory)."
            )
        try:
            encoder: ImageEncoder = NativeLocalImageEncoder(native_model_dir, seq_len=seq_len, ram=True, isa=native_isa)
        except (ValueError, RuntimeError) as e:
            raise click.ClickException(str(e)) from e
    elif native_endpoint:
        if model_id != default_model_id:
            raise click.ClickException(
                "--native-endpoint uses the daemon's loaded SigLIP2 model and cannot be combined with a custom --model-id."
            )
        if dtype is not None:
            raise click.ClickException("--dtype does not apply with --native-endpoint (precision is fixed by the daemon).")
        try:
            encoder = NativeImageEncoder(native_endpoint, seq_len=seq_len)
        except (ValueError, NativeDaemonError) as e:
            raise click.ClickException(str(e)) from e
    else:
        import sys

        if clip_encoder_cls is None:
            from .encoder import CLIPImageEncoder as clip_encoder_cls
        if "torch" in sys.modules:
            sys.modules["torch"].set_float32_matmul_precision("highest")
        encoder = clip_encoder_cls(model_id=model_id, device=device, dtype=dtype, compile=compile_, seq_len=seq_len)
    try:
        yield encoder
    finally:
        encoder.close()


def open_project(project_dir: str) -> Project:
    try:
        proj = Project(project_dir)
    except ValueError as e:
        raise click.ClickException(str(e)) from e
    ctx = click.get_current_context(silent=True)
    if ctx is not None:
        ctx.call_on_close(proj.close)
    return proj


def lock_review(project: Project, *, check_only: bool = False) -> None:
    """Take the review database for this run; ``check_only`` fails early without holding it (through encoding)."""
    try:
        project.lock("review")
    except ValueError as e:
        raise click.ClickException(f"{e}; close it and run again") from e
    if check_only:
        project.unlock("review")


def project_scope(project: Project, *, include_trashed: bool = False) -> tuple[Roots, list[Item]]:
    """The project's roots and participating items (present and not human-excluded; optionally also trashed items)."""
    roots = {source: str(path) for source, path in project.sources.items()}
    human_out = project.human_excluded()
    items: list[Item] = []
    for item, row in project.items.items():
        if row["missing"] or item in human_out:
            continue
        if item in project.trashed:
            if include_trashed and project.trash_path(item).is_file():
                items.append(Item(item, row["source_id"], row["path"]))
            continue
        items.append(Item(item, row["source_id"], row["path"]))
    return roots, items


def embeddings_path(project: Project) -> str:
    return str(project.directory / EMBEDDINGS)


def update_project_embeddings(
    encoder: ImageEncoder,
    project: Project,
    *,
    force_update: bool,
    batch_size: int,
    workers: int | None,
    reuse_from: str | None = None,
    update_db_fn: Callable = update_database,
    embedding_db_cls: type[EmbeddingDB] = EmbeddingDB,
) -> None:
    """Encode the project's new and changed images into its embedding database."""
    roots, items = project_scope(project, include_trashed=False)
    emb_path = embeddings_path(project)
    logger.info("Updating %s", emb_path)
    try:
        update_db_fn(
            encoder,
            roots,
            items,
            emb_path,
            force_update=force_update,
            batch_size=batch_size,
            workers=workers,
            progress_factory=progress_factory("Encoding", "image"),
            reuse_from=reuse_from,
            keep_rows=project.items.keys(),
        )
        human_out = project.human_excluded()
        trashed_items = [
            Item(item, project.items[item]["source_id"], project.items[item]["path"])
            for item in project.trashed
            if item in project.items and item not in human_out and project.trash_path(item).is_file()
        ]
        if trashed_items:
            need_trashed = force_update
            if not need_trashed:
                with embedding_db_cls(emb_path) as db:
                    existing_idx = db.load_index()
                need_trashed = any(it.id not in existing_idx for it in trashed_items)
            if need_trashed:
                trash_roots = {sid: str(project._source_trash_dir(sid)) for sid in project.sources}
                update_db_fn(
                    encoder,
                    trash_roots,
                    trashed_items,
                    emb_path,
                    force_update=False,
                    clean_orphans=False,
                    batch_size=batch_size,
                    workers=workers,
                    progress_factory=progress_factory("Encoding trashed", "image"),
                    reuse_from=reuse_from,
                    keep_rows=project.items.keys(),
                )
    except NativeDaemonError as e:
        raise click.ClickException(f"{e}\nEmbeddings encoded so far were committed; rerun the command to resume.") from e
    except RuntimeError as e:
        raise click.ClickException(str(e)) from e


def same_dir(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return a == b


def dir_within(child: Path, ancestor: Path) -> bool:
    """True when ``child`` is ``ancestor`` or a descendant directory of ``ancestor``, comparing by inode."""
    for cur in (child, *child.parents):
        if same_dir(cur, ancestor):
            return True
    return False


def paths_overlap(a: Path, b: Path) -> bool:
    return dir_within(a, b) or dir_within(b, a)


def dir_overlaps_project_source(project: Project, target_dir: Path) -> Path | None:
    """Check whether recursive directory ``target_dir`` overlaps what any project source actually covers."""
    for sid, raw_root in project.sources.items():
        src_root = raw_root.expanduser().resolve()
        mode = project.source_modes.get(sid, {})
        if mode.get("directory", False):
            if mode.get("recursive", False):
                if paths_overlap(target_dir, src_root):
                    return src_root
            else:
                if dir_within(src_root, target_dir):
                    return src_root
        else:
            for item, row in project.items.items():
                if row["source_id"] != sid or item in project.trashed or row["missing"]:
                    continue
                orig = project.original_path(item)
                if dir_within(orig.parent, target_dir):
                    return orig
    return None


def validate_import_paths(project: Project, import_image_dir: str, trash_dir: str | None) -> str | None:
    """Guard ``dedupe import`` paths against overlapping the project or its sources; return relative trash prefix if nested."""
    import_root = Path(import_image_dir).expanduser().resolve()
    proj_root = project.directory
    if paths_overlap(import_root, proj_root):
        raise click.ClickException(f"--import-image-dir ({import_root}) must not overlap project directory ({proj_root}).")
    overlap_src = dir_overlaps_project_source(project, import_root)
    if overlap_src is not None:
        raise click.ClickException(
            f"--import-image-dir ({import_root}) overlaps project source ({overlap_src}); "
            "'dedupe import' compares external incoming folders against the project (use 'dedupe run' for project sources)."
        )
    if trash_dir is None:
        return None
    trash_root = Path(trash_dir).expanduser().resolve()
    if dir_within(import_root, trash_root):
        raise click.ClickException(f"--trash-dir ({trash_root}) must not equal or contain --import-image-dir ({import_root}).")
    if paths_overlap(trash_root, proj_root):
        raise click.ClickException(f"--trash-dir ({trash_root}) must not overlap project directory ({proj_root}).")
    overlap_trash = dir_overlaps_project_source(project, trash_root)
    if overlap_trash is not None:
        raise click.ClickException(f"--trash-dir ({trash_root}) must not overlap project source ({overlap_trash}).")
    if trash_root.is_relative_to(import_root):
        return trash_root.relative_to(import_root).as_posix()
    return None


def project_file_identities(project: Project) -> set[tuple[int, int]]:
    """``(st_dev, st_ino)`` of every image of the project that is in its source folder, excluded ones included."""
    identities: set[tuple[int, int]] = set()
    roots = {source: str(path) for source, path in project.sources.items()}
    for item, row in project.items.items():
        if item in project.trashed:
            continue
        try:
            st = os.stat(os.path.join(roots[row["source_id"]], row["path"]))
        except OSError:
            continue
        identities.add((st.st_dev, st.st_ino))
    return identities


def is_as_encoded(record: ImageRecord, roots: Roots) -> bool:
    """Whether the file of ``record`` is still a regular file with the size and mtime its embedding was made from."""
    try:
        st = os.stat(record.file(roots))
    except OSError:
        return False
    return stat_mod.S_ISREG(st.st_mode) and (st.st_size, st.st_mtime) == (record.size, record.mtime)


def update_dir_embeddings(
    encoder: ImageEncoder,
    image_dir: str,
    db: str,
    *,
    force_update: bool = False,
    include_hidden: bool,
    batch_size: int,
    workers: int | None,
    exclude_prefix: str | None = None,
    update_db_fn: Callable = update_database,
) -> None:
    logger.info("Updating %s from %s", db, image_dir)
    items = standalone_items(image_dir, include_hidden=include_hidden)
    if exclude_prefix:
        prefix_slash = exclude_prefix + "/"
        items = [it for it in items if it.path != exclude_prefix and not it.path.startswith(prefix_slash)]
    try:
        update_db_fn(
            encoder,
            standalone_roots(image_dir),
            items,
            db,
            force_update=force_update,
            batch_size=batch_size,
            workers=workers,
            progress_factory=progress_factory("Encoding", "image"),
        )
    except NativeDaemonError as e:
        raise click.ClickException(
            f"{e}\nEmbeddings encoded so far were committed; rerun with the same --import-db to resume."
        ) from e
    except RuntimeError as e:
        raise click.ClickException(str(e)) from e


def load_embeddings(db: str, *, load_db_fn: Callable = load_database) -> tuple[list[ImageRecord], np.ndarray]:
    try:
        return load_db_fn(db)
    except ModelMismatchError as e:
        raise click.ClickException(str(e)) from e


def load_index(
    db: str,
    device: str,
    what: str = "database",
    only: set[bytes] | None = None,
    *,
    load_db_fn: Callable = load_database,
) -> tuple[list[ImageRecord], DistanceIndex]:
    """Load ``db`` onto ``device``; ``only`` keeps the rows of these item IDs."""
    records, embeddings = load_embeddings(db, load_db_fn=load_db_fn)
    if only is not None:
        rows = [i for i, r in enumerate(records) if r.id in only]
        records, embeddings = [records[i] for i in rows], embeddings[rows]
    if not records:
        raise click.ClickException(f"No entries in the {what} {db}. Run an update first.")
    index = DistanceIndex(embeddings, device)
    logger.info(
        "Loaded %s: %d images, dim %d, %s on %s (%s)",
        what,
        index.n,
        index.dim,
        humanize.naturalsize(index.nbytes, binary=True),
        device,
        index.backend_name(),
    )
    return records, index


def open_review(path) -> ReviewDB:
    try:
        return ReviewDB(str(path))
    except ValueError as e:
        raise click.ClickException(str(e)) from e


def run_pixel_check(
    pairs: list[tuple[str, str]],
    workers: int | None,
    buffer_mib: int,
    *,
    check_pairs_fn: Callable = check_pairs,
) -> list[PixelVerdict]:
    with progress_bar(len(pairs), "Pixel check", "pair") as progress:
        return check_pairs_fn(pairs, workers=workers, buffer_bytes=buffer_mib << 20, progress=progress)


def log_blocked(label_a: str, label_b: str, verdict: PixelVerdict) -> None:
    logger.info('Not a duplicate by pixels: "%s" and "%s": %s', label_a, label_b, verdict.describe())


def load_policy(name: str, config: str | None):
    try:
        policies = load_policies(config)
    except (PolicyError, OSError) as e:
        raise click.ClickException(f"Cannot load keeping policies: {e}") from e
    if name not in policies:
        raise click.ClickException(f"Unknown keeping policy {name!r}. Available: {', '.join(sorted(policies))}")
    return policies[name]


def review_pixel_check(
    review: ReviewDB,
    edges: list[tuple[int, int, float]],
    records: list[ImageRecord],
    project: Project,
    workers: int | None,
    buffer_mib: int,
    *,
    check_pairs_fn: Callable = check_pairs,
) -> dict[tuple[int, int], PixelVerdict]:
    """Pixel verdicts for every edge, reusing the review database's results for pairs whose files are unchanged."""
    cached = review.pixel_cache()
    out: dict[tuple[int, int], PixelVerdict] = {}
    todo: list[tuple[int, int]] = []
    for i, j, _ in edges:
        a, b = records[i], records[j]
        hit = cached.get((a.id, b.id))
        if hit is not None and hit[1] == (a.mtime, a.size, b.mtime, b.size):
            out[(i, j)] = hit[0]
        else:
            todo.append((i, j))
    logger.info("Pixel check: %d pairs to compare, %d unchanged since the last run", len(todo), len(edges) - len(todo))
    if todo:
        verdicts = run_pixel_check(
            [(str(project.source_path(records[i].id)), str(project.source_path(records[j].id))) for i, j in todo],
            workers,
            buffer_mib,
            check_pairs_fn=check_pairs_fn,
        )
        out.update(zip(todo, verdicts))
    same = sum(1 for v in out.values() if v.same)
    logger.info("Pixel check: %d of %d pairs differ by compression only", same, len(out))
    return out


def run_dedupe_import(
    project: Project,
    *,
    import_image_dir: str,
    import_db: str | None,
    trash_dir: str | None,
    dry_run: bool,
    include_hidden: bool,
    model_id: str,
    device: str,
    dtype: str | None = None,
    compile_: bool,
    seq_len: int,
    native_model_dir: str | None,
    native_isa: str,
    native_endpoint: str | None,
    batch_size: int,
    workers: int | None,
    force_update: bool,
    skip_update: bool,
    threshold: float,
    pixel_check: bool,
    pixel_buffer: int,
    clip_encoder_cls: Callable | None = None,
    update_db_fn: Callable = update_database,
    load_db_fn: Callable = load_database,
    embedding_db_cls: type[EmbeddingDB] = EmbeddingDB,
    check_pairs_fn: Callable = check_pairs,
) -> None:
    """Compare an external incoming image folder against ``project`` and optionally move duplicates to ``trash_dir``."""
    exclude_trash_rel = validate_import_paths(project, import_image_dir, trash_dir)
    proj_emb_path = embeddings_path(project)

    with contextlib.ExitStack() as stack:
        if import_db is None:
            import_db = str(Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="picurate-import-"))) / "import.sqlite")
        with open_encoder(
            model_id,
            device,
            dtype,
            compile_=compile_,
            seq_len=seq_len,
            native_model_dir=native_model_dir,
            native_isa=native_isa,
            native_endpoint=native_endpoint,
            clip_encoder_cls=clip_encoder_cls,
        ) as encoder:
            if skip_update:
                enc_model_id = getattr(encoder, "model_id", None)
                if os.path.exists(proj_emb_path) and isinstance(enc_model_id, str):
                    with embedding_db_cls(proj_emb_path) as proj_db:
                        try:
                            proj_db.ensure_model(
                                enc_model_id,
                                encoder_dtype=getattr(encoder, "encoder_dtype", None),
                                reset_on_mismatch=False,
                            )
                        except ModelMismatchError as e:
                            raise click.ClickException(str(e)) from e
            else:
                update_project_embeddings(
                    encoder,
                    project,
                    force_update=force_update,
                    batch_size=batch_size,
                    workers=workers,
                    update_db_fn=update_db_fn,
                    embedding_db_cls=embedding_db_cls,
                )
            update_dir_embeddings(
                encoder,
                import_image_dir,
                import_db,
                force_update=force_update,
                include_hidden=include_hidden,
                batch_size=batch_size,
                workers=workers,
                exclude_prefix=exclude_trash_rel,
                update_db_fn=update_db_fn,
            )
        if os.path.exists(proj_emb_path) and os.path.exists(import_db):
            with embedding_db_cls(proj_emb_path) as proj_db, embedding_db_cls(import_db) as imp_db:
                if (
                    proj_db.model_id is not None
                    and imp_db.model_id is not None
                    and (
                        proj_db.model_id != imp_db.model_id
                        or proj_db.decode_policy != imp_db.decode_policy
                        or proj_db.encoder_dtype != imp_db.encoder_dtype
                    )
                ):
                    raise click.ClickException(
                        f"Project database ({proj_db.model_id}, {proj_db.encoder_dtype}, {proj_db.decode_policy}) does not match "
                        f"import database ({imp_db.model_id}, {imp_db.encoder_dtype}, {imp_db.decode_policy})."
                    )
        roots, items = project_scope(project, include_trashed=False)
        excluded = {state["item_id"] for state in project.states(captions=False) if state["excluded"]}
        base_records, base_index = load_index(
            proj_emb_path, device, "project database", only={item.id for item in items} - excluded, load_db_fn=load_db_fn
        )
        import_records, import_index = load_index(import_db, device, "import database", load_db_fn=load_db_fn)

    if exclude_trash_rel:
        prefix_slash = exclude_trash_rel + "/"
        keep_rows = [
            idx for idx, r in enumerate(import_records) if r.path != exclude_trash_rel and not r.path.startswith(prefix_slash)
        ]
        if len(keep_rows) != len(import_records):
            import_index.release()
            all_recs, all_embs = load_embeddings(import_db, load_db_fn=load_db_fn)
            import_records = [all_recs[idx] for idx in keep_rows]
            if not import_records:
                raise click.ClickException(f"No entries outside --trash-dir in import database {import_db}.")
            import_index = DistanceIndex(all_embs[keep_rows], device)

    base_paths = [r.path for r in base_records]
    import_paths = [r.path for r in import_records]
    with progress_bar(import_index.n, "Matching") as progress:
        pairs = find_cross_pairs(import_paths, import_index, base_paths, base_index, threshold, progress)
    base_index.release()
    import_index.release()
    import_roots = standalone_roots(import_image_dir)
    if pairs:
        # A second name of a project image (bind mount, hard link, symlinked parent directory) is not an incoming copy.
        # Moving it would take the image out of its source folder, whichever project image it matched.
        project_files = project_file_identities(project)
        aliases: set[int] = set()
        for i in sorted({i for i, _, _ in pairs}):
            imp_file = import_records[i].file(import_roots)
            try:
                st = os.stat(imp_file)
            except OSError:
                continue
            if not os.path.islink(imp_file) and (st.st_dev, st.st_ino) in project_files:
                logger.warning('Ignoring "%s": it is the same file on disk as an image of the project', imp_file)
                aliases.add(i)
        pairs = [pair for pair in pairs if pair[0] not in aliases]
    if pixel_check and pairs:
        verdicts = run_pixel_check(
            [(import_records[i].file(import_roots), base_records[j].file(roots)) for i, j, _ in pairs],
            workers,
            pixel_buffer,
            check_pairs_fn=check_pairs_fn,
        )
        for (i, j, _), v in zip(pairs, verdicts):
            if not v.same:
                log_blocked(import_paths[i], f"project: {base_records[j].file(roots)}", v)
        logger.info(
            "Pixel check: %d of %d matched pairs differ by more than compression and do not count",
            sum(1 for v in verdicts if not v.same),
            len(verdicts),
        )
        pairs = [p for p, v in zip(pairs, verdicts) if v.same]
    elif pairs:
        # Without the pixel check nothing has read the project's copy: it counts only while it is the file its
        # embedding was made from.
        unverified = [(i, j) for i, j, _ in pairs if not is_as_encoded(base_records[j], roots)]
        for i, j in unverified:
            logger.warning(
                'Not counting "%s" as already in the project: "%s" is missing or changed since it was encoded',
                import_paths[i],
                base_records[j].file(roots),
            )
        dropped = set(unverified)
        pairs = [pair for pair in pairs if (pair[0], pair[1]) not in dropped]
    hits: dict[int, list[int]] = {}
    for i, j, _ in pairs:
        hits.setdefault(i, []).append(j)

    moved = 0
    for i in sorted(hits):
        reason = f"already in the project as {base_records[hits[i][0]].file(roots)}"
        if trash_dir is None:
            logger.info('"%s" is %s', import_records[i].file(import_roots), reason)
        elif move_to_trash(import_image_dir, import_paths[i], trash_dir, dry_run=dry_run, reason=reason):
            moved += 1
    logger.info(
        "Done: %d import images, %d already in the project (%d matches)%s%s",
        import_index.n,
        len(hits),
        sum(len(v) for v in hits.values()),
        f", {moved} files moved" if trash_dir is not None else "",
        " (dry run, nothing moved)" if dry_run else "",
    )
