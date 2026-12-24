"""Command line interface: ``picurate-dedupe <subcommand>``."""

from __future__ import annotations

import contextlib
import logging
import os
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
from ..common.log import setup_logging
from ..common.native_client import (
    ENV_NATIVE_ENDPOINT,
    ENV_NATIVE_ISA,
    ENV_NATIVE_MODEL_DIR,
    NATIVE_ISA_CHOICES,
    NativeDaemonError,
)
from ..project.project import EMBEDDINGS, REVIEW, Project
from .calibrate import VARIANTS, calibrate, default_variants, report
from .db_store import EmbeddingDB, ModelMismatchError, load_database
from .dedupe import find_cross_pairs, find_duplicate_edges, group_edges, move_to_trash
from .encoder import (
    ImageEncoder,
    NativeImageEncoder,
    NativeLocalImageEncoder,
    default_model_id,
    default_seq_len,
    precision_choices,
)
from .encoding_pipeline import update_database
from .keeping import PolicyError, load_policies
from .pixel_check import PixelVerdict, check_pairs, default_buffer_mib
from .review import ReviewDB, store_matches
from .similarity import DistanceIndex, default_euclidean_distance_threshold, euclidean_distance

logger = logging.getLogger(__name__)


def __getattr__(name: str):
    if name == "CLIPImageEncoder":
        from .encoder import CLIPImageEncoder

        return CLIPImageEncoder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _resolve_device(device: str | None, *, native_model_dir: str | None = None, native_endpoint: str | None = None) -> str:
    if device is not None:
        return device
    if native_model_dir or native_endpoint:
        return "cpu"
    import torch

    torch.set_float32_matmul_precision("highest")  # distance math must not silently use TF32
    return "cuda" if torch.cuda.is_available() else "cpu"


def _resolve_batch_size(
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


# -- shared options --------------------------------------------------------------------------------------------------


def _options(*decorators: Callable) -> Callable:
    def apply(f: Callable) -> Callable:
        for d in reversed(decorators):
            f = d(f)
        return f

    return apply


model_options = _options(
    click.option(
        "--model-id",
        "-m",
        default=default_model_id,
        show_default=True,
        help="The image tower: the SigLIP2 so400m NaFlex checkpoint by name, or the path of a clip-train export file.",
    ),
    click.option(
        "--device",
        "-c",
        default=None,
        help="Device to run the model and the matching on (default: cpu for native backends, otherwise cuda when available else cpu).",
    ),
    click.option(
        "--compile",
        "compile_",
        is_flag=True,
        help="torch.compile the transformer blocks (dynamic shapes, a few seconds of warm-up).",
    ),
    click.option(
        "--seq-len",
        type=int,
        default=None,
        help=f"Patch budget per image (16x16 patches, aspect ratio kept; default {default_seq_len} or config). Part of the model identity a DB is bound to.",
    ),
    click.option(
        "--native-model-dir",
        type=click.Path(exists=True, file_okay=False),
        default=None,
        help="Encode images in-process with picurate_native using a packed SigLIP2 model directory "
        f"(overrides ${ENV_NATIVE_MODEL_DIR} and config). Binds embeddings.sqlite to :native-fp32 or :native-w8a8.",
    ),
    click.option(
        "--native-isa",
        type=click.Choice(NATIVE_ISA_CHOICES, case_sensitive=False),
        default=None,
        help=f"SIMD ISA for --native-model-dir (default: auto, or ${ENV_NATIVE_ISA} / config).",
    ),
    click.option(
        "--native-endpoint",
        default=None,
        help="Encode images through a running 'picurate-cpu serve' daemon (http://host:port or unix:///path/to.sock; "
        f"overrides ${ENV_NATIVE_ENDPOINT} and config). Binds embeddings.sqlite to the daemon's precision (:native-fp32 or :native-w8a8).",
    ),
)

update_options = _options(
    click.option(
        "--batch-size",
        "-b",
        type=click.IntRange(1),
        default=None,
        help="Images per model forward pass (default: 16 on CUDA, 4 on CPU / native).",
    ),
    click.option(
        "--workers",
        "-j",
        type=int,
        default=None,
        help="Image decoder processes, 2x this many reads are kept in flight (default: number of CPUs; raise it on network/slow storage). "
        "Independent of --batch-size. Also the number of pixel-check processes and of calibrate's variant synthesizers.",
    ),
    click.option(
        "--force-update",
        "-f",
        is_flag=True,
        help="Re-encode every image, ignoring modification times. Also rebinds the DB to --model-id.",
    ),
    click.option("--skip-update", is_flag=True, help="Do not touch the embedding database, only match what is already in it."),
)

threshold_option = click.option(
    "--threshold",
    "-t",
    type=float,
    default=default_euclidean_distance_threshold,
    show_default=True,
    help="Euclidean distance at or below which two images count as duplicates (lower = stricter).",
)

pixel_options = _options(
    click.option(
        "--pixel-check/--no-pixel-check",
        default=True,
        show_default=True,
        help="Compare the pixels of every matched pair and only treat it as a duplicate when the two differ by lossy compression alone "
        "(not by a signature, an edit, a revision). Only ever blocks matches; in review mode it also decides which groups start decided.",
    ),
    click.option(
        "--pixel-buffer",
        type=click.IntRange(64),
        default=default_buffer_mib,
        show_default=True,
        help="MiB of decoded images the pixel check keeps across all its processes, so an image shared by several pairs is decoded once.",
    ),
)

project_arg = click.argument("project_dir", type=click.Path(exists=True, file_okay=False))


# -- helpers ---------------------------------------------------------------------------------------------------------


def _progress_factory(desc: str, unit: str) -> Callable[[int], Callable[[int], object]]:
    def factory(total: int) -> Callable[[int], object]:
        bar = tqdm.tqdm(total=total, desc=desc, unit=unit)
        return bar.update

    return factory


@contextlib.contextmanager
def _progress(total: int, desc: str, unit: str = "image") -> Generator[Callable[[int], object], None, None]:
    bar = tqdm.tqdm(total=total, desc=desc, unit=unit)
    try:
        yield bar.update
    finally:
        bar.close()


@contextlib.contextmanager
def _encoder(
    model_id: str,
    device: str,
    dtype: str | None = None,
    *,
    compile_: bool = False,
    seq_len: int = default_seq_len,
    native_model_dir: str | None = None,
    native_isa: str = "auto",
    native_endpoint: str | None = None,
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

        cls = globals().get("CLIPImageEncoder") or __getattr__("CLIPImageEncoder")
        if "torch" in sys.modules:
            sys.modules["torch"].set_float32_matmul_precision("highest")
        encoder = cls(model_id=model_id, device=device, dtype=dtype, compile=compile_, seq_len=seq_len)
    try:
        yield encoder
    finally:
        encoder.close()


def _project(project_dir: str) -> Project:
    try:
        proj = Project(project_dir)
    except ValueError as e:
        raise click.ClickException(str(e)) from e
    ctx = click.get_current_context(silent=True)
    if ctx is not None:
        ctx.call_on_close(proj.close)
    return proj


def _lock_review(project: Project, *, check_only: bool = False) -> None:
    """Take the review database for this run; ``check_only`` fails early without holding it (through encoding)."""
    try:
        project.lock("review")
    except ValueError as e:
        raise click.ClickException(f"{e}; close it and run again") from e
    if check_only:
        project.unlock("review")


def _scope(project: Project, *, include_trashed: bool = False) -> tuple[Roots, list[Item]]:
    """The project's roots, and the items taking part: present (not marked missing by the last sync) and not excluded
    by a person. With ``include_trashed``, trashed items whose file is still in ``trash/`` also take part so duplicate
    group membership never shifts or goes stale when a subset of losers is moved to the trash."""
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


def _embeddings(project: Project) -> str:
    return str(project.directory / EMBEDDINGS)


def _update_project(
    encoder: ImageEncoder,
    project: Project,
    *,
    force_update: bool,
    batch_size: int,
    workers: int | None,
    reuse_from: str | None = None,
) -> None:
    """Encode the project's new and changed images into its embedding database. Rows of items still in the project
    are kept even when they take no part now (missing, excluded by a person); rows of removed items are dropped."""
    roots, items = _scope(project, include_trashed=False)
    emb_path = _embeddings(project)
    logger.info("Updating %s", emb_path)
    try:
        update_database(
            encoder,
            roots,
            items,
            emb_path,
            force_update=force_update,
            batch_size=batch_size,
            workers=workers,
            progress_factory=_progress_factory("Encoding", "image"),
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
                with EmbeddingDB(emb_path) as db:
                    existing_idx = db.load_index()
                need_trashed = any(it.id not in existing_idx for it in trashed_items)
            if need_trashed:
                trash_roots = {sid: str(project._source_trash_dir(sid)) for sid in project.sources}
                update_database(
                    encoder,
                    trash_roots,
                    trashed_items,
                    emb_path,
                    force_update=False,
                    clean_orphans=False,
                    batch_size=batch_size,
                    workers=workers,
                    progress_factory=_progress_factory("Encoding trashed", "image"),
                    reuse_from=reuse_from,
                    keep_rows=project.items.keys(),
                )
    except NativeDaemonError as e:
        raise click.ClickException(f"{e}\nEmbeddings encoded so far were committed; rerun the command to resume.") from e
    except RuntimeError as e:
        raise click.ClickException(str(e)) from e


def _same_dir(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return a == b


def _dir_within(child: Path, ancestor: Path) -> bool:
    """True when ``child`` is ``ancestor`` or a descendant directory of ``ancestor``, comparing by inode (`PD-03`)."""
    for cur in (child, *child.parents):
        if _same_dir(cur, ancestor):
            return True
    return False


def _paths_overlap(a: Path, b: Path) -> bool:
    return _dir_within(a, b) or _dir_within(b, a)


def _dir_overlaps_project_source(project: Project, target_dir: Path) -> Path | None:
    """Check whether recursive directory ``target_dir`` overlaps what any project source actually covers (`PD-03`, `PD-15`)."""
    for sid, raw_root in project.sources.items():
        src_root = raw_root.expanduser().resolve()
        mode = project.source_modes.get(sid, {})
        if mode.get("directory", False):
            if mode.get("recursive", False):
                if _paths_overlap(target_dir, src_root):
                    return src_root
            else:
                if _dir_within(src_root, target_dir):
                    return src_root
        else:
            for item, row in project.items.items():
                if row["source_id"] != sid or item in project.trashed or row["missing"]:
                    continue
                orig = project.original_path(item)
                if _dir_within(orig.parent, target_dir):
                    return orig
    return None


def _update_dir(
    encoder: ImageEncoder,
    image_dir: str,
    db: str,
    *,
    include_hidden: bool,
    batch_size: int,
    workers: int | None,
    exclude_prefix: str | None = None,
) -> None:
    logger.info("Updating %s from %s", db, image_dir)
    items = standalone_items(image_dir, include_hidden=include_hidden)
    if exclude_prefix:
        prefix_slash = exclude_prefix + "/"
        items = [it for it in items if it.path != exclude_prefix and not it.path.startswith(prefix_slash)]
    try:
        update_database(
            encoder,
            standalone_roots(image_dir),
            items,
            db,
            batch_size=batch_size,
            workers=workers,
            progress_factory=_progress_factory("Encoding", "image"),
        )
    except NativeDaemonError as e:
        raise click.ClickException(
            f"{e}\nEmbeddings encoded so far were committed; rerun with the same --import-db to resume."
        ) from e
    except RuntimeError as e:
        raise click.ClickException(str(e)) from e


def _load(db: str) -> tuple[list[ImageRecord], np.ndarray]:
    try:
        return load_database(db)
    except ModelMismatchError as e:
        raise click.ClickException(str(e)) from e


def _load_index(
    db: str, device: str, what: str = "database", only: set[bytes] | None = None
) -> tuple[list[ImageRecord], DistanceIndex]:
    """Load ``db`` onto ``device``; ``only`` keeps the rows of these item IDs."""
    records, embeddings = _load(db)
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


def _review(path) -> ReviewDB:
    try:
        return ReviewDB(str(path))
    except ValueError as e:
        raise click.ClickException(str(e)) from e


def _pixel_check(pairs: list[tuple[str, str]], workers: int | None, buffer_mib: int) -> list[PixelVerdict]:
    with _progress(len(pairs), "Pixel check", "pair") as progress:
        return check_pairs(pairs, workers=workers, buffer_bytes=buffer_mib << 20, progress=progress)


def _log_blocked(label_a: str, label_b: str, verdict: PixelVerdict) -> None:
    logger.info('Not a duplicate by pixels: "%s" and "%s": %s', label_a, label_b, verdict.describe())


def _policy(name: str, config: str | None):
    try:
        policies = load_policies(config)
    except (PolicyError, OSError) as e:
        raise click.ClickException(f"Cannot load keeping policies: {e}") from e
    if name not in policies:
        raise click.ClickException(f"Unknown keeping policy {name!r}. Available: {', '.join(sorted(policies))}")
    return policies[name]


# -- commands --------------------------------------------------------------------------------------------------------


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--verbose", "-v", is_flag=True, help="Debug logging.")
def cli(verbose: bool) -> None:
    """Image deduplication by CLIP embedding similarity, on a project (see 'picurate project')."""
    setup_logging(verbose)


def _resolve_backend_args(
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

    eff_device = _resolve_device(
        resolved.device, native_model_dir=resolved.native_model_dir, native_endpoint=resolved.native_endpoint
    )
    eff_batch = _resolve_batch_size(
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


@cli.command("run")
@project_arg
@model_options
@update_options
@threshold_option
@click.option(
    "--review-threshold",
    type=float,
    default=None,
    help="Match at this looser distance; groups beyond what starts decided wait for review in the GUI "
    "(default: --threshold, so only the groups decided automatically are stored).",
)
@click.option(
    "--keeping-logic",
    "-k",
    default="highest-quality",
    show_default=True,
    help="Which copy of a duplicate group to keep (a policy name).",
)
@click.option(
    "--keeping-config",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="TOML file adding/overriding keeping policies.",
)
@pixel_options
def dedupe(
    project_dir: str,
    model_id: str,
    device: str | None,
    compile_: bool,
    seq_len: int | None,
    native_model_dir: str | None,
    native_isa: str | None,
    native_endpoint: str | None,
    batch_size: int | None,
    workers: int | None,
    force_update: bool,
    skip_update: bool,
    threshold: float,
    review_threshold: float | None,
    keeping_logic: str,
    keeping_config: str | None,
    pixel_check: bool,
    pixel_buffer: int,
) -> None:
    """Find duplicate groups among the images of the project at PROJECT_DIR.

    New and changed images are encoded into the project's embeddings.sqlite, and the groups go to its review.sqlite.
    Groups whose every pair differs by compression alone (with --no-pixel-check: lie within --threshold) start decided,
    keeping the policy's winner; the others, and groups holding several pages of one work (a policy's variants
    pattern), wait for review in the GUI. The images a decided group does not keep count as excluded: the editor does
    not export them. Nothing is moved here. Images a person excluded take no part; run 'picurate project sync' first to
    pick up new files.
    """
    device, batch_size, seq_len, native_model_dir, native_isa, native_endpoint = _resolve_backend_args(
        project_dir,
        device=device,
        batch_size=batch_size,
        seq_len=seq_len,
        native_model_dir=native_model_dir,
        native_isa=native_isa,
        native_endpoint=native_endpoint,
    )
    ctx = click.get_current_context(silent=True)
    explicit_keeping_logic = ctx is not None and ctx.get_parameter_source("keeping_logic") != ParameterSource.DEFAULT
    if review_threshold is None:
        review_threshold = threshold
    elif review_threshold < threshold:
        raise click.ClickException(f"--review-threshold ({review_threshold}) must be at least --threshold ({threshold}).")
    project = _project(project_dir)
    _lock_review(project, check_only=True)
    review_path = project.directory / REVIEW
    if review_path.exists():
        with _review(review_path) as existing_rev:  # refuse another schema version before encoding
            recorded_policy = existing_rev.get_meta("policy")
        if not explicit_keeping_logic and recorded_policy:
            keeping_logic = recorded_policy
            logger.info("Using recorded keeping policy %r from %s (pass -k to change it)", keeping_logic, review_path)
    policy = _policy(keeping_logic, keeping_config)  # validate before spending time on encoding
    if not skip_update:
        with _encoder(
            model_id,
            device,
            compile_=compile_,
            seq_len=seq_len,
            native_model_dir=native_model_dir,
            native_isa=native_isa,
            native_endpoint=native_endpoint,
        ) as encoder:
            _update_project(encoder, project, force_update=force_update, batch_size=batch_size, workers=workers)
    _lock_review(project)
    _, items = _scope(project, include_trashed=True)
    records, index = _load_index(_embeddings(project), device, only={item.id for item in items})
    with _progress(index.n, "Matching") as progress:
        edges = find_duplicate_edges([r.path for r in records], index, review_threshold, progress)
    index.release()
    with EmbeddingDB(_embeddings(project)) as store, _review(review_path) as review:
        try:
            review.begin_session(
                project_id=project.settings["project_id"],
                model_id=store.model_id or "",
                review_threshold=review_threshold,
                auto_threshold=threshold,
                policy=policy.name,
            )
        except ValueError as e:
            raise click.ClickException(str(e)) from e
        review.set_meta("pixel_check", "on" if pixel_check else "off")
        pixel = _review_pixel_check(review, edges, records, project, workers, pixel_buffer) if pixel_check else None
        stats = store_matches(
            review,
            group_edges(index.n, edges),
            records,
            policy,
            threshold,
            pixel,
            preserved_absent=project.trashed,
            trashed_items=project.trashed,
        )
        counts = review.counts()
        excluded = review.excluded_count()
    rule = "every pair is same-resolution compression only" if pixel_check else f"within {threshold:g}"
    keeps_note = f", {stats.keeps_changed} had keeps updated" if stats.keeps_changed else ""
    logger.info(
        "%s: %d groups this run (%d new, %d of them start decided because %s, %d took over the keeps of a changed group; "
        "%d seen before, of which %d untouched ones were re-decided, %d reopened%s), %d went stale; now %d pending, "
        "%d decided, %d skipped; %d images excluded as duplicates",
        review_path,
        stats.new + stats.kept,
        stats.new,
        stats.predecided,
        rule,
        stats.carried,
        stats.kept,
        stats.redecided,
        stats.reopened,
        keeps_note,
        stats.stale,
        counts["pending"],
        counts["decided"],
        counts["skipped"],
        excluded,
    )


def _review_pixel_check(
    review: ReviewDB,
    edges: list[tuple[int, int, float]],
    records: list[ImageRecord],
    project: Project,
    workers: int | None,
    buffer_mib: int,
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
        verdicts = _pixel_check(
            [(str(project.source_path(records[i].id)), str(project.source_path(records[j].id))) for i, j in todo],
            workers,
            buffer_mib,
        )
        out.update(zip(todo, verdicts))
    same = sum(1 for v in out.values() if v.same)
    logger.info("Pixel check: %d of %d pairs differ by compression only", same, len(out))
    return out


@cli.command("import")
@click.option(
    "--import-image-dir",
    "-i",
    type=click.Path(exists=True, file_okay=False),
    required=True,
    help="Directory of new images, before they are added to the library.",
)
@project_arg
@click.option(
    "--import-db",
    type=click.Path(dir_okay=False),
    default=None,
    help="Embedding database for --import-image-dir, kept for the next run or for update-db --reuse-from "
    "(default: a temporary one).",
)
@click.option(
    "--trash-dir",
    type=click.Path(file_okay=False),
    default=None,
    help="Move new images already in the project here (mirroring their relative paths). Omit to only report.",
)
@click.option("--dry-run", "-n", is_flag=True, help="Report what would be moved without moving.")
@click.option("--include-hidden", is_flag=True, help="Also include hidden (dot) files and directories of the import directory.")
@model_options
@update_options
@threshold_option
@pixel_options
def dedupe_import(
    import_image_dir: str,
    project_dir: str,
    import_db: str | None,
    trash_dir: str | None,
    dry_run: bool,
    include_hidden: bool,
    model_id: str,
    device: str | None,
    compile_: bool,
    seq_len: int | None,
    native_model_dir: str | None,
    native_isa: str | None,
    native_endpoint: str | None,
    batch_size: int | None,
    workers: int | None,
    force_update: bool,
    skip_update: bool,
    threshold: float,
    pixel_check: bool,
    pixel_buffer: int,
) -> None:
    """Find the images of a new directory that the project at PROJECT_DIR already has, and move them to --trash-dir.

    The project's images that are excluded (by a person or as duplicates) do not count. Duplicates within the import
    directory are not looked for. The project's embeddings are brought up to date first unless --skip-update.
    """
    device, batch_size, seq_len, native_model_dir, native_isa, native_endpoint = _resolve_backend_args(
        project_dir,
        device=device,
        batch_size=batch_size,
        seq_len=seq_len,
        native_model_dir=native_model_dir,
        native_isa=native_isa,
        native_endpoint=native_endpoint,
    )
    project = _project(project_dir)
    import_root = Path(import_image_dir).expanduser().resolve()
    proj_root = project.directory
    if _paths_overlap(import_root, proj_root):
        raise click.ClickException(f"--import-image-dir ({import_root}) must not overlap project directory ({proj_root}).")
    overlap_src = _dir_overlaps_project_source(project, import_root)
    if overlap_src is not None:
        raise click.ClickException(
            f"--import-image-dir ({import_root}) overlaps project source ({overlap_src}); "
            "'dedupe import' compares external incoming folders against the project (use 'dedupe run' for project sources)."
        )
    exclude_trash_rel: str | None = None
    if trash_dir is not None:
        trash_root = Path(trash_dir).expanduser().resolve()
        if _dir_within(import_root, trash_root):
            raise click.ClickException(f"--trash-dir ({trash_root}) must not equal or contain --import-image-dir ({import_root}).")
        if _paths_overlap(trash_root, proj_root):
            raise click.ClickException(f"--trash-dir ({trash_root}) must not overlap project directory ({proj_root}).")
        overlap_trash = _dir_overlaps_project_source(project, trash_root)
        if overlap_trash is not None:
            raise click.ClickException(f"--trash-dir ({trash_root}) must not overlap project source ({overlap_trash}).")
        if trash_root.is_relative_to(import_root):
            exclude_trash_rel = trash_root.relative_to(import_root).as_posix()

    proj_emb_path = _embeddings(project)

    with contextlib.ExitStack() as stack:
        if import_db is None:
            import_db = str(Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="picurate-import-"))) / "import.sqlite")
        with _encoder(
            model_id,
            device,
            compile_=compile_,
            seq_len=seq_len,
            native_model_dir=native_model_dir,
            native_isa=native_isa,
            native_endpoint=native_endpoint,
        ) as encoder:
            if skip_update:
                enc_model_id = getattr(encoder, "model_id", None)
                if os.path.exists(proj_emb_path) and isinstance(enc_model_id, str):
                    with EmbeddingDB(proj_emb_path) as proj_db:
                        try:
                            proj_db.ensure_model(
                                enc_model_id,
                                encoder_dtype=getattr(encoder, "encoder_dtype", None),
                                reset_on_mismatch=False,
                            )
                        except ModelMismatchError as e:
                            raise click.ClickException(str(e)) from e
            else:
                _update_project(encoder, project, force_update=force_update, batch_size=batch_size, workers=workers)
            _update_dir(
                encoder,
                import_image_dir,
                import_db,
                include_hidden=include_hidden,
                batch_size=batch_size,
                workers=workers,
                exclude_prefix=exclude_trash_rel,
            )
        if os.path.exists(proj_emb_path) and os.path.exists(import_db):
            with EmbeddingDB(proj_emb_path) as proj_db, EmbeddingDB(import_db) as imp_db:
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
        roots, items = _scope(project, include_trashed=False)
        excluded = {state["item_id"] for state in project.states(captions=False) if state["excluded"]}
        base_records, base_index = _load_index(
            proj_emb_path, device, "project database", only={item.id for item in items} - excluded
        )
        import_records, import_index = _load_index(import_db, device, "import database")
    if exclude_trash_rel:
        prefix_slash = exclude_trash_rel + "/"
        keep_rows = [
            idx for idx, r in enumerate(import_records) if r.path != exclude_trash_rel and not r.path.startswith(prefix_slash)
        ]
        if len(keep_rows) != len(import_records):
            imp_embs = (
                np.asarray([import_index.embeddings[idx] for idx in keep_rows]) if hasattr(import_index, "embeddings") else None
            )
            import_index.release()
            all_recs, all_embs = _load(import_db)
            import_records = [all_recs[idx] for idx in keep_rows]
            if not import_records:
                raise click.ClickException(f"No entries outside --trash-dir in import database {import_db}.")
            import_index = DistanceIndex(all_embs[keep_rows], device)
            del imp_embs
    base_paths = [r.path for r in base_records]
    import_paths = [r.path for r in import_records]
    with _progress(import_index.n, "Matching") as progress:
        pairs = find_cross_pairs(import_paths, import_index, base_paths, base_index, threshold, progress)
    base_index.release()
    import_index.release()
    import_roots = standalone_roots(import_image_dir)
    # Guard against bind-mounted, hardlinked, or parent-symlinked aliases resolving to the exact same physical file (`PD-03`).
    safe_pairs: list[tuple[int, int, float]] = []
    for i, j, dist in pairs:
        imp_file = import_records[i].file(import_roots)
        base_file = base_records[j].file(roots)
        try:
            same_physical = not os.path.islink(imp_file) and os.path.samefile(imp_file, base_file)
        except OSError:
            same_physical = False
        if same_physical:
            logger.warning(
                'Ignoring self-match "%s" == "%s" (incoming path is the same physical file on disk as project source)',
                imp_file,
                base_file,
            )
            continue
        safe_pairs.append((i, j, dist))
    pairs = safe_pairs
    if pixel_check and pairs:
        verdicts = _pixel_check(
            [(import_records[i].file(import_roots), base_records[j].file(roots)) for i, j, _ in pairs], workers, pixel_buffer
        )
        for (i, j, _), v in zip(pairs, verdicts):
            if not v.same:
                _log_blocked(import_paths[i], f"project: {base_records[j].file(roots)}", v)
        logger.info(
            "Pixel check: %d of %d matched pairs differ by more than compression and do not count",
            sum(1 for v in verdicts if not v.same),
            len(verdicts),
        )
        pairs = [p for p, v in zip(pairs, verdicts) if v.same]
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


@cli.command("update-db")
@project_arg
@model_options
@update_options
@click.option(
    "--reuse-from",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Another database of the same model: images whose content (BLAKE3) it already holds are copied from it instead "
    "of encoded. Every new or changed image is read once more to hash it.",
)
def update_db(
    project_dir: str,
    model_id: str,
    device: str | None,
    compile_: bool,
    seq_len: int | None,
    native_model_dir: str | None,
    native_isa: str | None,
    native_endpoint: str | None,
    batch_size: int | None,
    workers: int | None,
    force_update: bool,
    skip_update: bool,
    reuse_from: str | None,
) -> None:
    """Only (re)encode the project's images into its embedding database, without matching."""
    device, batch_size, seq_len, native_model_dir, native_isa, native_endpoint = _resolve_backend_args(
        project_dir,
        device=device,
        batch_size=batch_size,
        seq_len=seq_len,
        native_model_dir=native_model_dir,
        native_isa=native_isa,
        native_endpoint=native_endpoint,
        uses_matching_device=False,
    )
    project = _project(project_dir)
    if not skip_update:
        with _encoder(
            model_id,
            device,
            compile_=compile_,
            seq_len=seq_len,
            native_model_dir=native_model_dir,
            native_isa=native_isa,
            native_endpoint=native_endpoint,
        ) as encoder:
            _update_project(
                encoder, project, force_update=force_update, batch_size=batch_size, workers=workers, reuse_from=reuse_from
            )
    records, embeddings = _load(_embeddings(project))
    logger.info("%s holds %d embeddings of shape %s", _embeddings(project), len(records), embeddings.shape[1:])


@cli.command("encode-test")
@model_options
@click.option(
    "--dtype",
    type=click.Choice(precision_choices, case_sensitive=False),
    default=None,
    help="Model precision (default: fp16 on CUDA, fp32 otherwise).",
)
@click.argument("image_paths", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False))
def encode_test(
    model_id: str,
    device: str | None,
    compile_: bool,
    seq_len: int | None,
    native_model_dir: str | None,
    native_isa: str | None,
    native_endpoint: str | None,
    dtype: str | None,
    image_paths: tuple[str, ...],
) -> None:
    """Encode a few images and print their pairwise distance matrix (for picking a threshold)."""
    import PIL.Image

    from ..common.images import ALPHA_BG_GREY128, load_canonical_rgb

    device, _, seq_len, native_model_dir, native_isa, native_endpoint = _resolve_backend_args(
        None,
        device=device,
        batch_size=None,
        seq_len=seq_len,
        native_model_dir=native_model_dir,
        native_isa=native_isa,
        native_endpoint=native_endpoint,
        uses_matching_device=False,
    )
    with _encoder(
        model_id,
        device,
        dtype,
        compile_=compile_,
        seq_len=seq_len,
        native_model_dir=native_model_dir,
        native_isa=native_isa,
        native_endpoint=native_endpoint,
    ) as encoder:
        images = []
        for p in image_paths:
            try:
                images.append(load_canonical_rgb(p, background=ALPHA_BG_GREY128))
            except (OSError, PIL.UnidentifiedImageError) as e:
                logger.warning("Skipping %s: %s", p, e)
        if not images:
            raise click.ClickException("No readable images given.")
        features = encoder.encode_pil_images(images)
    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    click.echo(f"Feature matrix shape: {features.shape}")
    click.echo("Euclidean distance matrix:")
    click.echo(euclidean_distance(features, features))


@cli.command("status")
@project_arg
def review_status(project_dir: str) -> None:
    """Print what the project's review database holds."""
    project = _project(project_dir)
    path = project.directory / REVIEW
    if not path.exists():
        raise click.ClickException(f"No review database at {path}. Run 'picurate dedupe run' first.")
    with _review(path) as review:
        counts = review.counts()
        click.echo(
            f"{path}: model {review.get_meta('model_id')}, review threshold {review.review_threshold}, auto threshold {review.auto_threshold}, policy {review.get_meta('policy')}"
        )
        pixel = review.pixel_counts()
        click.echo(f"  pixel check: {review.get_meta('pixel_check') or 'off'}")
        for status, n in counts.items():
            same = pixel.get((status, "same"), 0)
            different = pixel.get((status, "different"), 0)
            extra = f"  ({same} compression only, {different} with pixel differences)" if same or different else ""
            click.echo(f"  {status:8s} {n}{extra}")
        click.echo(f"  {review.excluded_count()} images excluded as duplicates")
        discarded = review.groups("decided", discarded=True)
        if discarded:
            click.echo(f"  {len(discarded)} decided groups are discarded whole (every member is excluded)")
        keepless = review.groups(("pending", "skipped"), keeps_nothing=True)
        if keepless:
            click.echo(
                f"  {len(keepless)} open groups keep nothing: {', '.join(str(g.id) for g in keepless[:20])}{' …' if len(keepless) > 20 else ''}"
            )


@cli.command("calibrate")
@project_arg
@model_options
@update_options
@click.option("--samples", "-s", type=int, default=200, show_default=True, help="Number of images to sample from the database.")
@click.option(
    "--seed",
    type=int,
    default=0,
    show_default=True,
    help="Sampling seed; the same seed on an unchanged directory picks the same images.",
)
@click.option(
    "--variants",
    default=",".join(default_variants),
    show_default=True,
    help=f"Comma-separated lossy copies to synthesize per sample. Available: {', '.join(VARIANTS)}.",
)
@click.option(
    "--threshold",
    "-t",
    "thresholds",
    type=float,
    multiple=True,
    help="Threshold(s) to evaluate against the distributions (default: the dedupe default).",
)
def calibrate_cmd(
    project_dir: str,
    model_id: str,
    device: str | None,
    compile_: bool,
    seq_len: int | None,
    native_model_dir: str | None,
    native_isa: str | None,
    native_endpoint: str | None,
    batch_size: int | None,
    workers: int | None,
    force_update: bool,
    skip_update: bool,
    samples: int,
    seed: int,
    variants: str,
    thresholds: tuple[float, ...],
) -> None:
    """Measure how far lossy copies and different images sit, and suggest a threshold.

    Samples images of the project at PROJECT_DIR from its embedding database, synthesizes variants (JPEG re-save, downscale, ...) and prints histograms of
    their distance to the stored embedding next to the distance to the nearest different image.
    """
    device, batch_size, seq_len, native_model_dir, native_isa, native_endpoint = _resolve_backend_args(
        project_dir,
        device=device,
        batch_size=batch_size,
        seq_len=seq_len,
        native_model_dir=native_model_dir,
        native_isa=native_isa,
        native_endpoint=native_endpoint,
    )
    variant_names = [v.strip() for v in variants.split(",") if v.strip()]
    unknown = [v for v in variant_names if v not in VARIANTS]
    if unknown:
        raise click.ClickException(f"Unknown variants {', '.join(unknown)}; available: {', '.join(VARIANTS)}")
    project = _project(project_dir)
    db = _embeddings(project)
    with _encoder(
        model_id,
        device,
        compile_=compile_,
        seq_len=seq_len,
        native_model_dir=native_model_dir,
        native_isa=native_isa,
        native_endpoint=native_endpoint,
    ) as encoder:
        if not skip_update:
            _update_project(encoder, project, force_update=force_update, batch_size=batch_size, workers=workers)
        with EmbeddingDB(db) as store:
            try:
                store.ensure_model(
                    encoder.model_id,
                    encoder_dtype=getattr(encoder, "encoder_dtype", None),
                    reset_on_mismatch=False,
                )
            except ModelMismatchError as e:
                raise click.ClickException(str(e)) from e
        roots, items = _scope(project, include_trashed=False)
        records, embeddings = _load(db)
        present = {item.id for item in items}
        rows = [i for i, r in enumerate(records) if r.id in present]
        records, embeddings = [records[i] for i in rows], embeddings[rows]
        if not records:
            raise click.ClickException(f"No entries in the database {db}. Run an update first.")
        index = DistanceIndex(embeddings, device)
        n = min(samples, len(records))
        with _progress(n, "Calibrating") as progress:
            result = calibrate(
                encoder,
                roots,
                records,
                embeddings,
                index,
                samples=samples,
                seed=seed,
                variants=variant_names,
                batch_size=batch_size,
                workers=workers,
                progress=progress,
            )
        index.release()
    for line in report(result, thresholds or (default_euclidean_distance_threshold,)):
        click.echo(line)


if __name__ == "__main__":
    cli()
