# Projects (`picurate project`)

A project is a directory that references images where they already are and owns everything derived from them:
captions, review status, edits and the exported dataset. Source images and their caption files are only ever read,
except that [`picurate tag export`](tagger.md#tagging-a-project) writes caption files next to them when asked.
For curating a training dataset the stages are meant to run in order on one project: import, deduplication and
[culling](curate.md#culling), optional batch tagging, then the [dataset editor](dataset-editor.md).

```shell
picurate project init my-dataset
picurate project import my-dataset -r ~/pictures/set-a ~/pictures/extra.png
picurate project sync my-dataset             # later: pick up new, changed and vanished images
picurate project status my-dataset           # overview of counts, embeddings, duplicates, tags, backend
picurate gui my-dataset
```

## Importing

* A directory contributes the images directly in it; with `-r` (the editor: *Include subfolders*) also those in its
  subdirectories. Hidden (dot) files and directories are skipped unless `--include-hidden`; single files can be given
  too. PNG, JPEG, WebP and BMP are imported; other files are ignored.
* `--include` / `--exclude` (the editor: rules typed one per line as `+ PATTERN` / `- PATTERN`) filter what is
  below a directory like rsync's: the first rule that matches decides, unmatched paths are imported, and an excluded
  directory is not descended into. A pattern without `/` matches a file or directory name; one with `/` or `**`
  matches the path relative to the imported directory, from its root when it starts with `/`. `*` stays within a
  name, `**` crosses directories, a trailing `/` matches directories only and `/***` a directory with everything in
  it. Only PNG files, in every subdirectory: `-r --include '*/' --include '*.png' --exclude '*'`. Single files given
  by name are not filtered.
* A same-stem UTF-8 `.txt` next to an image becomes its imported caption, unless `--no-captions`. The caption file
  is never changed, and later changes to it are not picked up. A directory with that name is not a caption file. A
  caption file that is not UTF-8 or cannot be read stops the import with an error.
* An image already in the project, through any source folder, symlink, hardlink, or bind mount with the same file
  identity `(st_dev, st_ino)`, is skipped and keeps its edits. To compare file identities, an import that finds a
  path not yet in the project stats every image of the project once. Importing a directory again only adds what is
  new; nothing appears without an import or a sync.
* Images are only statted (size, mtime), never read, so importing a large library over the network is quick. When
  `picurate_native` is installed, directory walking and sequential metadata statting (`list_image_files`,
  `stat_paths`) run in Rust without holding the GIL. Progress is committed every 1000 images; an interrupted import is
  resumed by running it again.

**Sync** brings a project up to date with its source folders, as they were imported: new images of an imported
directory are added (recursive, hidden and filtered as the last import of that directory was; a folder from which only single files were imported
gets nothing new), changed ones get their new size and mtime recorded, and vanished ones are marked missing until they
come back. A source folder that is [not available](#sources-and-identity) is skipped and listed rather than marked
missing. Captions and
decisions are kept. Images in the [trash](#trash) are not looked for in their source folders; one whose file was
deleted from the trash is listed for the next GC.
* Each image gets an output name from its path relative to the imported directory; names that collide (two sources
  with an `a/1.png`) get a suffix from the image's ID.

## Sources and identity

Every imported directory, or the directory of an imported file, is a source folder, recorded once an image is
imported from it. It gets a random 256-bit ID; an image is identified by its source ID and its path relative to the
source folder, and its item ID is derived from both (BLAKE3 in key-derivation mode, context `picurate item_id v1`,
over the source ID, a NUL byte and the path). The embedding, review and tag databases key everything by the item ID;
a standalone image directory has the all-zero source ID, so its databases use the same IDs.

**Relink Sources** in the editor points a source folder somewhere else after checking that every image is there with
its recorded file size and, for images in the project's `embeddings.sqlite`, the same content hash (images marked
missing may stay missing, but at least one must be found). Item IDs do not change. Relinking also renames any
`trash/<source>-<id>` directory to match the new folder name and records the device number of the new folder.

**Source availability.** A source folder can be on a filesystem that is not mounted. Its path is then an empty mount
point, or the place of another filesystem. `sync` skips a source folder that is not available and marks none of its
images missing. `rollback` and an interrupted trash move put no file into it. The tool decides in this order:

* If the path is not a directory, the source folder is not available.
* If the directory has the device number (`st_dev`) that the last import or relink recorded in `project.json`, the
  source folder is available.
* The system assigns device numbers when it mounts a filesystem, so the same filesystem can return with another
  number. If the number is different, the tool looks for one image of the source folder that is not in the trash and
  has its recorded size and mtime. If it finds one, the source folder is available. The next `sync` records the new
  number for an imported directory.
* If the number is different and no such image is there, the source folder is not available. If it is the correct
  folder, import it again with `picurate project import`, or relink it in the editor. Both record the new number.

If `project.json` has no recorded device number, the tool uses only the images. The source folder is then available
if one of its images that is not marked missing exists, or if it has no such image.

The project keeps no content hash of its own; once the images are encoded for deduplication, the BLAKE3 in
`embeddings.sqlite` is used. Export refuses a source whose contents differ while its mtime is still the one recorded
at encoding (damage or a swapped file) and only warns when the mtime changed too. A crop and fills record the image size they were made on: a source image of
another size keeps its caption and review status editable, but its image edits cannot be changed or exported, and its
thumbnail is marked `[!]`. Another file size or mtime alone only warns. LaMa repairs additionally refuse when the
pixels they were computed from changed ([dataset editor](dataset-editor.md#image-edits)).

## Decisions and history

What a person decides about an image is stored per field: the caption, the crop, the fills, the review status and
an exclusion (none, force keep or force exclude, with a reason). A field without a stored value has its default; for
the caption that is the derived one: the imported caption, combined with the one rendered from the tag scores as
[`picurate tag configure`](tagger.md#tagging-a-project) recorded. An unedited caption keeps following both, and saving
a caption equal to the derived one stores nothing. If the tools refuse the tag database
([score database](tagger.md#score-database-tagssqlite)), the derived caption has no tags and a warning says so. The
commands that write caption files stop on such a database.

The other stages write only their own files in the project directory, and reading the project combines them with
these decisions. An image is **excluded** when a person forced it out, or, with no human exclusion decision, when a
decided duplicate group in `review.sqlite` does not keep it ([deduplication](dedupe.md#what-takes-part)), unless a
person excluded every copy the group keeps; force keep overrides the group. Excluded images are not exported, and the editor marks them with what excluded them.

Every change belongs to an operation (in the editor: one visit to an image). The history keeps one entry per field
and operation with the value before and after it; a field that ends an operation where it started gets no entry.
Only one editor can have a project open at a time, and the commands below refuse to run while it is open.

```shell
picurate project history my-dataset            # recent operations: ID, time, kind, changes, image
picurate project rollback my-dataset 42        # undo operation 42
picurate project gc my-dataset --keep-revisions 3 --older-than 30d -n
picurate project gc my-dataset --trash-excluded --move-type dedupe -n
```

**Rollback** gives every field the operation changed its earlier value back, as a new operation (so a rollback can be
rolled back). A field changed again since is left alone and listed. Rolling back a trash operation moves its images
back into their source folders. If a rollback moves an image back into `trash/`, the tool runs the same checks as
`gc --trash-excluded`. If a check fails, the tool leaves the image in place and lists it as left alone.

**GC** prunes history entries beyond the newest `--keep-revisions` of their field and/or of operations older than
`--older-than` (with both, an entry must match both), then the operations left without entries, then the LaMa masks
and patches that neither the current decisions nor the remaining history refer to. Current decisions are never
touched; pruned operations can no longer be rolled back. Nothing is pruned automatically; `-n` lists first.
`--trash-excluded` alone is enough, and runs before any pruning.

## Trash

`gc --trash-excluded` moves excluded images from their source folders into the project's `trash/`, together with
their caption files (the imported file, or the file [`picurate tag export`](tagger.md#tagging-a-project) wrote if it
has not changed). `--move-type dedupe` moves only duplicate losers, `human` moves only human-excluded images, and
`all` (default) moves both. Files move to `trash/<source folder name>-<first 8 hex digits of its ID>/<path>` in one
operation. `rollback` moves them back when the source folder is [available](#sources-and-identity) and the original
path is still free.
Nothing is deleted; a move across filesystems copies to a temporary file, verifies the size, and renames before
removing the original.

Trash moves enforce file-identity checks before touching source folders:

* An excluded image moves only when its file has the size and mtime that the project records. A duplicate loser
  also needs its row in `embeddings.sqlite`, with the mtime of the file. If a check fails, the file stays. Run
  `picurate project sync` and `picurate dedupe run`, then run GC again. The contents of the file are not read.
* A duplicate loser moves only when its specific kept copy exists on disk as a distinct physical file, with the size
  and mtime that the project records and the mtime of its row in `embeddings.sqlite`. If `embeddings.sqlite` is
  absent or has no row for the kept copy, the loser stays. The contents of the kept copy are not read.
* If a file shares an inode `(st_dev, st_ino)` with an active kept item, the tool leaves the file in place.
* If another active image in the same folder shares the caption stem, the caption file stays in the source folder.

`picurate project status` and the GUI overview count excluded images from the database. They do not read the source
folders, so they do not say how many of these images GC can move. Run `gc --trash-excluded -n` to get that list.

An image in the trash stays in the project and counts as excluded; the editor hides it, while deduplication keeps
matching its `trash/` copy so duplicate groups do not split or shift. If you delete the file from `trash/` by hand,
the next GC removes the item with its decisions and history, and other stages drop its rows on their next update.
The project writes each image's `trashed` state before moving the file. If a run stops mid-move, the next
`gc --trash-excluded` or `rollback` reconciles the move, and if the source file changed in the meantime, the tool
leaves the modified file in place and clears `trashed`.

## Project directory

```
project.json        schema version, source folders (ID → path and how it was imported), optional backend overrides, export and completion settings
project.sqlite      items     one row per image: ID, source ID and relative path, size, mtime, the imported caption
                              and where it came from, output name, missing (as of the last sync)
                    state     the current decisions, one row per image and changed field (JSON)
                    history   every change: operation, image, field, previous and new value (NULL: the default)
                    ops       when each operation happened and what it was
project.lock        held by the editor that has the project open
review.lock         held by picurate gui (Duplicates) and by a dedupe run while it writes review.sqlite
tags.lock           held by picurate tag update, configure (when it records) and export
embeddings.sqlite,  written by picurate dedupe (deduplication)
review.sqlite
tags.sqlite         written by picurate tag (scores, caption options, the caption files export wrote)
trash/              excluded images moved out of their source folders by gc --trash-excluded
masks/, patches/    the editor's accepted LaMa repairs
output/             the last export and its .manifest.json
```

The project does not contain the images: backing it up alone is not a backup of the dataset.
