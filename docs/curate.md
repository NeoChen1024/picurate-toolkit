# Curation (`picurate gui`: Duplicates and Culling)

A single threshold cannot tell a lossy copy from an artist revision or the next page of a pixiv set. The unified
desktop workstation (`picurate gui`) hosts **Overview**, **Duplicates**, **Culling**, **Tagging**, and **Editor** in
one dark-themed window sharing a single project lock, with a non-blocking bottom task bar for running CLI workflows
(Sync, Dedupe, Dedupe-Import, Calibrate, Tag Update, Export, Trash/GC, Rollback). It needs the `gui` extra
(`uv pip install -e '.[gui]'`).

```shell
picurate dedupe run library --review-threshold 1.5   # stores groups, moves nothing
picurate gui library --workspace duplicates          # or omit --workspace to open Overview
```

Nothing is moved from here. The images a decided group does not keep count as excluded: the editor marks them and
does not export them, and [`picurate project gc --trash-excluded`](project.md#trash) (or the Overview Trash/GC action)
moves them out of the library. A person's decision (force keep or force exclude) overrides a group's.

## Duplicates

Group list on the left (surest first, a status badge per row), two linked image views in the middle (side by side,
flip while holding Space, or an amplified difference), members with thumbnails, source directories and keep
checkboxes on the right. Groups that passed the pixel check are marked ≈; the Show box filters by status, by pixel
result, and finds groups that keep nothing or are discarded. A group with fewer than two members left outside the
project's trash (after `gc --trash-excluded`) has nothing to compare: it is listed only under Show → in the trash,
with its trashed members shown from the trash. A group that took over the keeps of a group you had changed says so.

The keys you need most (F1 lists all of them):

| key | action |
|---|---|
| Z / X | previous / next group (Shift: next pending one) |
| 1-9, Shift+1-9 | show member n as A / as B |
| Space (hold), D | flip A/B; cycle side by side → flip → diff |
| K, Shift+K | toggle keep on A; keep only A |
| Ctrl+A | keep every member (not duplicates after all) |
| Enter | mark decided and go to the next pending group |
| R | discard the whole group (every member is excluded); R again takes it back |
| P, Shift+P | reset keeps of all pending groups / this group to the toolbar's policy |
| U | undo the last change of this group |

Single-letter keys and Ctrl+A never fire while a text field has focus. The window loads the next `--prefetch` groups (default
3) in the direction you are moving, diffs included in diff mode, so stepping through groups does not wait for the
disk.

Every decision is committed to the review database as it is made, with a per-group history for undo. A group can only
be decided while it keeps a member: excluding every member takes R on purpose, and a group whose keeps were all
unticked is flagged and excludes nothing.

## Culling

Browser-first visual triage over every image in the project. The contact sheet opens immediately showing active images
(switchable to all, excluded, human-excluded, force-kept, duplicate-excluded, or trashed) with top-bar filters for
folder/filename, file format, resolution/aspect ratio, and a thumbnail zoom slider (`Ctrl+Wheel` also zooms). Both the
left criteria panel and the right preview panel collapse for full-width browsing.

Criteria (optional, any number, each with its own threshold and `NOT` invert toggle):

* **Text query**: cosine similarity between SigLIP2's text embedding of the query (lowercased) and each image's
  stored embedding. Matching images score about 0.10-0.18 and the rest 0.02-0.06; the threshold starts at 0.12.
  Needs embeddings of the default model, `naflexvit_so400m_patch16_siglip.v2_webli` (including `:native-fp32` and
  `:native-w8a8+<isa>` databases built through [`picurate_native` or `picurate-cpu serve`](cpu-engine.md); a W8A8
  database needs a query engine of the same ISA tier, see [dedupe.md](dedupe.md#options-worth-knowing)). Backend defaults
  come from `~/.config/picurate/config.toml` and `project.json` (editable in Settings or `picurate config`).
* **Tag condition**: `tag`, `NOT tag`, or `tag >= probability`, from the tag scores in `tags.sqlite`. Without a
  probability, the tagger's F1-optimal category threshold is used.
* **Example image**: cosine similarity to the current image's stored embedding (`E`), or to external image files.
  Threshold starts at 0.90.

Selecting any criterion displays a 64-bin **score distribution histogram** above the threshold slider; drag directly
on the histogram or press `T` to align the threshold to the current image's score. Criteria combine with `Any (OR)` or
`All (AND)` and can filter the grid or sort it without hiding non-matches.

Instant left-hand triage writes each action atomically to `project.sqlite` with a multi-step `Ctrl+Z` undo stack:

* `Z` / `X` (or arrow keys): previous / next image
* `R` or `Delete`: exclude selected image(s) immediately
* `K`: force keep selected image(s)
* `U`: clear human exclusion decision
* `Ctrl+Z`: undo the last culling operation (rolls back in `project.sqlite`)
* `E`: add current image as similarity example; `T`: align threshold to current image; `F`: focus query box
* `Space` or double-click: toggle expanded full preview (`Esc` exits)
* `Ctrl+E`: jump straight to the current image in the **Editor** workspace
* **Exclude Visible (N)...**: batch-exclude every currently visible undecided image in one undoable operation after a
  single confirmation.

All single-letter shortcuts are disabled whenever focus is inside a text or numeric input.

Scores are computed on the CPU from the embeddings held in memory as FP16 (2.3 KiB per image). When
`picurate_native` is installed, row norms and cosine similarities run directly in Rust with `F16C` SIMD instructions
(~60 ms per 4-query batch over a million images on an 8-core desktop CPU) without importing PyTorch; otherwise
PyTorch converts cache-sized blocks on eight threads. Thresholds apply instantly. The GPU, when there is one, only
encodes query texts and example files.

## Review database

`review.sqlite` in the project, a file of its own so it survives `--force-update` rebuilding the embedding database
and stays fast with tens of thousands of groups. Members are [item IDs](project.md#sources-and-identity), stored with
the source ID and path they are derived from. A file of another schema version is refused: move it away and match
again.

```
meta      key, value                       schema_version, project_id, model_id, review_threshold, auto_threshold,
                                           policy, pixel_check, pixel_verdict_policy
groups    id, key, n, min_distance, max_distance, status, note, updated_at, pixel, touched, discard, carried_from
                                           key = BLAKE3 of the sorted member IDs; pixel = same / different / NULL;
                                           touched = changed by the reviewer; discard = exclude every member;
                                           carried_from = the changed group whose keeps it started with
members   group_id, item, source_id, path, keep, width, height, size, format, mtime, distance_to_winner
edges     group_id, item_a, item_b, distance, pixel, pixel_peak, pixel_mean
history   id, group_id, at, keep_json, status, note, discard      append-only; undo pops a group's last row
```

`pixel_verdict_policy` names the [decode policy](dedupe.md#how-it-works) of the stored pixel results. If another
policy is active, the next run with the pixel check drops all of them and compares every pair again.

`status` is `pending`, `decided`, `skipped` or `stale`. An item is excluded as a duplicate when a decided group does
not keep it, provided the group keeps a member or is discarded. `picurate dedupe import` results are not reviewable;
run `picurate dedupe run` (or launch Dedupe from the GUI Overview / Duplicates toolbar) to populate review groups.
