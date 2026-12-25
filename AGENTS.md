# picurate-toolkit — Agent guide

Deduplication, tagging and dataset editing for image collections of millions of files. Batch work happens on the
command line; a GUI exists only where a human has to look. The tools are separate commands until the workflow shows
how they should feed each other.

## Sources of truth

- [README](README.md): what the project is, the tools, installation and a quick start.
- [Deduplication](docs/dedupe.md), [curation](docs/curate.md), [tagging](docs/tagger.md),
  [projects](docs/project.md) and the [dataset editor](docs/dataset-editor.md): behavior, databases and project
  files, and the reasoning behind defaults.
- [TODO](docs/TODO.md): agreed future work.
- Each command's `--help` owns the complete option list.

## Documentation

- Describe current behavior and explicitly agreed plans; keep them apart. Give each topic one primary home and link
  to it elsewhere instead of repeating it.
- Keep what a user needs to use the tools and judge their results: database contents, matching and pixel-check rules,
  caption layouts, and the measured numbers that justify a default (threshold distances, memory per image,
  throughput order of magnitude). Leave out source walkthroughs and details that only restate the code.
- No decision histories, comparisons with previous versions or defaults, debugging notes, benchmark logs or test
  transcripts. Report validation evidence in the task response. Git history is the archive: remove superseded plans
  and stale references when behavior changes.
- No local paths, hostnames or detailed personal hardware. "An RTX 4080-class GPU" is enough context for a number.
- The README is written in the author's first-person voice, with opinions. Keep that personality; do not polish it
  into neutral product copy. Keep it short and move detail into `docs/`.

## Data safety

- Image collections and datasets are the user's originals. Tools only move files into a trash directory the user
  named; nothing is ever deleted, and dry runs move nothing. Never alter source images as a side effect.
- Never rewrite existing databases or caption files just to adopt a new default. Databases are bound to the model
  (and its settings) they were made with; a mismatch is refused unless the user forces a rebuild.
- Never scan the filesystem broadly (`find /`, recursive searches of the home directory): the machine has spinning
  disks. Search the repository or the directory the user named, and ask if something is not there.

## Scope

- Prefer clear computation and fast iteration over compatibility and speculative infrastructure. Do not keep
  obsolete interfaces alive for tests or for old project files unless asked.
- Defaults stay conservative: automatic actions only where they are safe; borderline cases go to a human (the curation
  GUI) instead of a looser default.
- Do not add provenance bundles, generic recovery frameworks or plugin systems without an explicit request. Keep the
  mechanisms the workflows need (resumable per-batch commits, model binding, undo in the review database).

## Language and style

- Project files are in English, including documentation and comments. Conversation with the user need not be.
- Python 3.11+, Black (132 columns) and isort (Black profile) per `pyproject.toml`.
- CLIs use Click. One command, `picurate`, is installed; each tool is a subcommand (`picurate dedupe`, `picurate tag`,
  `picurate project`, `picurate gui`). Progress uses tqdm, with logging routed through it
  (`picurate.common.log`); progress and diagnostics go to stderr.
- GUIs use PySide6 and live in the `gui` extra; command-line tools never import Qt.

## Code ownership and dependencies

- One import package, `picurate` under `src/`: `common` (image walking, the decode pipeline, logging, and in `qt`
  the background jobs the GUIs share), `project` (dataset projects and `picurate project`), `dedupe` (the CLI and its
  databases), `curate` (the curation GUI), `tagger` and `dataset_editor`. `src/clip_training` holds the separate CLIP
  fine-tuning scripts.
- Look in `picurate.common` before writing another image walker, loader or pipeline. Share mechanisms with identical
  semantics; keep each tool's policy in the tool.
- Runtime dependencies live in `pyproject.toml` with minimum versions only; heavy optional ones go in extras. No
  lockfile.
- Code imported from elsewhere (for example the author's scripts repository) names its origin in the commit
  message. Original code and documentation are GPL-3.0-or-later; keep third-party notices.

## Local toolchain and verification

- Use the repository-root `.venv`, managed by uv: `uv pip install --python .venv/bin/python -e '.[gui,dev]'`.
  Never fall back to the system Python or create other environments.
- Format with `.venv/bin/isort src tests && .venv/bin/black src tests`; the whole tree is kept formatted.
- Automated tests guard contracts whose breakage would go unnoticed or corrupt user data: which files move or stay
  put, database and precision bindings, resume and trash reconciliation after interruption, numerical and Python/Rust
  parity, caption layouts that must match other tools, and project files and export transactions. Avoid low-signal
  tests that merely restate option schemas or widget internals. Run the suite with
  `QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests`.
- Validate changes on real images and inspect the actual output (moved files, captions, database rows). A round trip
  through the same code is not independent evidence. Report what was actually checked.
