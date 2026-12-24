"""Unified ``picurate`` CLI with strict two-level subcommand grouping:

* ``picurate project``: init, import, sync, status, history, rollback, gc
* ``picurate dedupe``:  run, update-db, import, calibrate, encode-test, status
* ``picurate tag``:     run, update, configure, export
* ``picurate gui``:     launch the desktop workspace
* ``picurate config``:  show, set, unset, path (global ~/.config/picurate/config.toml and project.json overrides)
"""

from __future__ import annotations

import json
import sys

import click

from .common.config import (
    BACKEND_KEYS,
    effective_backend_config,
    global_config_path,
    load_global_config,
    load_project_backend_config,
    set_backend_config,
)
from .common.log import setup_logging
from .common.native_client import NATIVE_ISA_CHOICES
from .dedupe.cli import cli as dedupe_group
from .project.cli import main as project_group
from .tagger.cli import cli as tag_group


@click.group(context_settings={"help_option_names": ["-h", "--help"], "max_content_width": 132})
def cli() -> None:
    """picurate-toolkit: deduplication, culling, tagging, and dataset editing for large image collections."""


cli.add_command(project_group, name="project")
cli.add_command(dedupe_group, name="dedupe")
cli.add_command(tag_group, name="tag")


@cli.group("config", context_settings={"help_option_names": ["-h", "--help"]})
def config_group() -> None:
    """View or update shared inference backend settings (global config.toml or per-project project.json)."""


@config_group.command("path")
def config_path() -> None:
    """Print the global configuration file path."""
    click.echo(str(global_config_path()))


@config_group.command("show")
@click.option(
    "--project",
    "project_dir",
    type=click.Path(exists=True, file_okay=False),
    default=None,
    help="Show effective merged config for this project (project.json overrides global config.toml).",
)
@click.option("--json", "as_json", is_flag=True, help="Print JSON output.")
def config_show(project_dir: str | None, as_json: bool) -> None:
    """Display global and (optionally) project-merged backend settings."""
    global_cfg = load_global_config()
    project_cfg = load_project_backend_config(project_dir) if project_dir else {}
    effective = effective_backend_config(project_dir)
    if as_json:
        payload = {
            "global_path": str(global_config_path()),
            "global": global_cfg.get("backend", {}),
            "project": project_cfg,
            "effective": effective,
        }
        click.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    click.echo(f"Global config: {global_config_path()}")
    if project_dir:
        click.echo(f"Project:       {project_dir}")
    click.echo("Effective backend settings:")
    for key in BACKEND_KEYS:
        val = effective.get(key)
        src = "project" if key in project_cfg else ("global" if key in global_cfg.get("backend", {}) else "default")
        display = "<unset>" if val is None else str(val)
        click.echo(f"  {key:<18} = {display}  ({src})")


@config_group.command("set")
@click.argument("key", type=click.Choice(BACKEND_KEYS))
@click.argument("value")
@click.option(
    "--project",
    "project_dir",
    type=click.Path(exists=True, file_okay=False),
    default=None,
    help="Write to this project's project.json instead of the global config.toml.",
)
def config_set(key: str, value: str, project_dir: str | None) -> None:
    """Set a shared backend configuration key (global or per-project)."""
    try:
        target = set_backend_config(key, value, project_dir=project_dir, lock_project=project_dir is not None)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Set {key} = {value} in {target}", err=True)


@config_group.command("unset")
@click.argument("key", type=click.Choice(BACKEND_KEYS))
@click.option(
    "--project",
    "project_dir",
    type=click.Path(exists=True, file_okay=False),
    default=None,
    help="Remove the override from this project's project.json instead of global config.toml.",
)
def config_unset(key: str, project_dir: str | None) -> None:
    """Remove a backend configuration key (falls back to global or built-in default)."""
    try:
        target = set_backend_config(key, None, project_dir=project_dir, lock_project=project_dir is not None)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Unset {key} in {target}", err=True)


@cli.command("gui")
@click.argument("project_dir", required=False, type=click.Path(exists=True, file_okay=False))
@click.option(
    "--workspace",
    "-w",
    type=click.Choice(("overview", "duplicates", "culling", "tagging", "editor")),
    default="overview",
    show_default=True,
    help="Initial workspace when opening PROJECT_DIR.",
)
@click.option(
    "--keeping-config",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="TOML file adding/overriding keeping policies.",
)
@click.option(
    "--prefetch",
    type=click.IntRange(0),
    default=3,
    show_default=True,
    help="Groups to prefetch ahead in Duplicates view.",
)
@click.option(
    "--native-model-dir", type=click.Path(exists=True, file_okay=False), default=None, help="Packed SigLIP2 model directory."
)
@click.option("--native-isa", type=click.Choice(NATIVE_ISA_CHOICES, case_sensitive=False), default=None, help="SIMD ISA override.")
@click.option("--native-endpoint", default=None, help="Running picurate-cpu serve endpoint (http:// or unix://).")
@click.option("--verbose", "-v", is_flag=True, help="Debug logging.")
def gui_cmd(
    project_dir: str | None,
    workspace: str,
    keeping_config: str | None,
    prefetch: int,
    native_model_dir: str | None,
    native_isa: str | None,
    native_endpoint: str | None,
    verbose: bool,
) -> None:
    """Launch the unified Picurate desktop workstation."""
    setup_logging(verbose)

    from PySide6.QtWidgets import QApplication

    from .dedupe.keeping import PolicyError, load_policies
    from .gui.theme import apply_dark_theme
    from .gui.window import PicurateWindow

    try:
        policies = load_policies(keeping_config)
    except (PolicyError, OSError) as exc:
        raise click.ClickException(f"Cannot load keeping policies: {exc}") from exc

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("picurate")
    apply_dark_theme(app)

    window = PicurateWindow(
        project_dir,
        policies=policies,
        prefetch=prefetch,
        native_model_dir=native_model_dir,
        native_isa=native_isa,
        native_endpoint=native_endpoint,
        initial_workspace=workspace,
    )
    window.show()
    sys.exit(app.exec())


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
