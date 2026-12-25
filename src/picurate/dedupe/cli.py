"""Command line interface: ``picurate dedupe <subcommand>``."""

from __future__ import annotations

import logging
from collections.abc import Callable

import click
import numpy as np
from click.core import ParameterSource

from ..common.log import setup_logging
from ..common.native_client import (
    ENV_NATIVE_ENDPOINT,
    ENV_NATIVE_ISA,
    ENV_NATIVE_MODEL_DIR,
    NATIVE_ISA_CHOICES,
)
from ..project.project import REVIEW
from .calibrate import VARIANTS, calibrate, default_variants, report
from .db_store import EmbeddingDB, ModelMismatchError, load_database
from .dedupe import find_duplicate_edges, group_edges
from .encoder import default_model_id, default_seq_len, precision_choices
from .encoding_pipeline import update_database
from .pixel_check import check_pairs, default_buffer_mib
from .review import store_matches
from .similarity import DistanceIndex, default_euclidean_distance_threshold, euclidean_distance
from .workflows import (
    embeddings_path,
    load_embeddings,
    load_index,
    load_policy,
    lock_review,
    open_encoder,
    open_project,
    open_review,
    progress_bar,
    project_scope,
    resolve_backend_args,
    review_pixel_check,
    run_dedupe_import,
    update_project_embeddings,
)

logger = logging.getLogger(__name__)


def __getattr__(name: str):
    if name == "CLIPImageEncoder":
        from .encoder import CLIPImageEncoder

        return CLIPImageEncoder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _clip_encoder_cls():
    return globals().get("CLIPImageEncoder") or __getattr__("CLIPImageEncoder")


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
        "--dtype",
        type=click.Choice(precision_choices, case_sensitive=False),
        default=None,
        help="Model precision for PyTorch encoding (default: fp16 on CUDA, fp32 otherwise).",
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
        f"(overrides ${ENV_NATIVE_MODEL_DIR} and config). Binds embeddings.sqlite to :native-fp32 or :native-w8a8+<isa>.",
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
        f"overrides ${ENV_NATIVE_ENDPOINT} and config). Binds embeddings.sqlite to the daemon's precision (:native-fp32 or :native-w8a8+<isa>).",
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


# -- commands --------------------------------------------------------------------------------------------------------


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--verbose", "-v", is_flag=True, help="Debug logging.")
def cli(verbose: bool) -> None:
    """Image deduplication by CLIP embedding similarity, on a project (see 'picurate project')."""
    setup_logging(verbose)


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
    dtype: str | None,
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
    device, batch_size, seq_len, native_model_dir, native_isa, native_endpoint = resolve_backend_args(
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
    project = open_project(project_dir)
    lock_review(project, check_only=True)
    review_path = project.directory / REVIEW
    if review_path.exists():
        with open_review(review_path) as existing_rev:  # refuse another schema version before encoding
            recorded_policy = existing_rev.get_meta("policy")
        if not explicit_keeping_logic and recorded_policy:
            keeping_logic = recorded_policy
            logger.info("Using recorded keeping policy %r from %s (pass -k to change it)", keeping_logic, review_path)
    policy = load_policy(keeping_logic, keeping_config)  # validate before spending time on encoding
    if not skip_update:
        with open_encoder(
            model_id,
            device,
            dtype,
            compile_=compile_,
            seq_len=seq_len,
            native_model_dir=native_model_dir,
            native_isa=native_isa,
            native_endpoint=native_endpoint,
            clip_encoder_cls=_clip_encoder_cls(),
        ) as encoder:
            update_project_embeddings(
                encoder,
                project,
                force_update=force_update,
                batch_size=batch_size,
                workers=workers,
                update_db_fn=update_database,
                embedding_db_cls=EmbeddingDB,
            )
    lock_review(project)
    _, items = project_scope(project, include_trashed=True)
    records, index = load_index(embeddings_path(project), device, only={item.id for item in items}, load_db_fn=load_database)
    with progress_bar(index.n, "Matching") as progress:
        edges = find_duplicate_edges([r.path for r in records], index, review_threshold, progress)
    index.release()
    with EmbeddingDB(embeddings_path(project)) as store, open_review(review_path) as review:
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
        pixel = (
            review_pixel_check(review, edges, records, project, workers, pixel_buffer, check_pairs_fn=check_pairs)
            if pixel_check
            else None
        )
        stats = store_matches(
            review,
            group_edges(index.n, edges),
            records,
            policy,
            threshold,
            pixel,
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
    dtype: str | None,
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
    --force-update also re-encodes the --import-db database. With --no-pixel-check, an image counts as already in the
    project only while the project's file has the size and mtime it was encoded with.
    """
    device, batch_size, seq_len, native_model_dir, native_isa, native_endpoint = resolve_backend_args(
        project_dir,
        device=device,
        batch_size=batch_size,
        seq_len=seq_len,
        native_model_dir=native_model_dir,
        native_isa=native_isa,
        native_endpoint=native_endpoint,
    )
    project = open_project(project_dir)
    run_dedupe_import(
        project,
        import_image_dir=import_image_dir,
        import_db=import_db,
        trash_dir=trash_dir,
        dry_run=dry_run,
        include_hidden=include_hidden,
        model_id=model_id,
        device=device,
        dtype=dtype,
        compile_=compile_,
        seq_len=seq_len,
        native_model_dir=native_model_dir,
        native_isa=native_isa,
        native_endpoint=native_endpoint,
        batch_size=batch_size,
        workers=workers,
        force_update=force_update,
        skip_update=skip_update,
        threshold=threshold,
        pixel_check=pixel_check,
        pixel_buffer=pixel_buffer,
        clip_encoder_cls=_clip_encoder_cls(),
        update_db_fn=update_database,
        load_db_fn=load_database,
        embedding_db_cls=EmbeddingDB,
        check_pairs_fn=check_pairs,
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
    dtype: str | None,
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
    device, batch_size, seq_len, native_model_dir, native_isa, native_endpoint = resolve_backend_args(
        project_dir,
        device=device,
        batch_size=batch_size,
        seq_len=seq_len,
        native_model_dir=native_model_dir,
        native_isa=native_isa,
        native_endpoint=native_endpoint,
        uses_matching_device=False,
    )
    project = open_project(project_dir)
    if not skip_update:
        with open_encoder(
            model_id,
            device,
            dtype,
            compile_=compile_,
            seq_len=seq_len,
            native_model_dir=native_model_dir,
            native_isa=native_isa,
            native_endpoint=native_endpoint,
            clip_encoder_cls=_clip_encoder_cls(),
        ) as encoder:
            update_project_embeddings(
                encoder,
                project,
                force_update=force_update,
                batch_size=batch_size,
                workers=workers,
                reuse_from=reuse_from,
                update_db_fn=update_database,
                embedding_db_cls=EmbeddingDB,
            )
    records, embeddings = load_embeddings(embeddings_path(project), load_db_fn=load_database)
    logger.info("%s holds %d embeddings of shape %s", embeddings_path(project), len(records), embeddings.shape[1:])


@cli.command("encode-test")
@model_options
@click.argument("image_paths", nargs=-1, required=True, type=click.Path(exists=True, dir_okay=False))
def encode_test(
    model_id: str,
    device: str | None,
    dtype: str | None,
    compile_: bool,
    seq_len: int | None,
    native_model_dir: str | None,
    native_isa: str | None,
    native_endpoint: str | None,
    image_paths: tuple[str, ...],
) -> None:
    """Encode a few images and print their pairwise distance matrix (for picking a threshold)."""
    import PIL.Image

    from ..common.images import ALPHA_BG_GREY128, load_canonical_rgb

    device, _, seq_len, native_model_dir, native_isa, native_endpoint = resolve_backend_args(
        None,
        device=device,
        batch_size=None,
        seq_len=seq_len,
        native_model_dir=native_model_dir,
        native_isa=native_isa,
        native_endpoint=native_endpoint,
        uses_matching_device=False,
    )
    with open_encoder(
        model_id,
        device,
        dtype,
        compile_=compile_,
        seq_len=seq_len,
        native_model_dir=native_model_dir,
        native_isa=native_isa,
        native_endpoint=native_endpoint,
        clip_encoder_cls=_clip_encoder_cls(),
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
    project = open_project(project_dir)
    path = project.directory / REVIEW
    if not path.exists():
        raise click.ClickException(f"No review database at {path}. Run 'picurate dedupe run' first.")
    with open_review(path) as review:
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
    dtype: str | None,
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
    device, batch_size, seq_len, native_model_dir, native_isa, native_endpoint = resolve_backend_args(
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
    project = open_project(project_dir)
    db = embeddings_path(project)
    with open_encoder(
        model_id,
        device,
        dtype,
        compile_=compile_,
        seq_len=seq_len,
        native_model_dir=native_model_dir,
        native_isa=native_isa,
        native_endpoint=native_endpoint,
        clip_encoder_cls=_clip_encoder_cls(),
    ) as encoder:
        if not skip_update:
            update_project_embeddings(
                encoder,
                project,
                force_update=force_update,
                batch_size=batch_size,
                workers=workers,
                update_db_fn=update_database,
                embedding_db_cls=EmbeddingDB,
            )
        with EmbeddingDB(db) as store:
            try:
                store.ensure_model(
                    encoder.model_id,
                    encoder_dtype=getattr(encoder, "encoder_dtype", None),
                    reset_on_mismatch=False,
                )
            except ModelMismatchError as e:
                raise click.ClickException(str(e)) from e
        roots, items = project_scope(project, include_trashed=False)
        records, embeddings = load_embeddings(db, load_db_fn=load_database)
        present = {item.id for item in items}
        rows = [i for i, r in enumerate(records) if r.id in present]
        records, embeddings = [records[i] for i in rows], embeddings[rows]
        if not records:
            raise click.ClickException(f"No entries in the database {db}. Run an update first.")
        index = DistanceIndex(embeddings, device)
        n = min(samples, len(records))
        with progress_bar(n, "Calibrating") as progress:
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
