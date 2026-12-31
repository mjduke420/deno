# Step 12: camera import

Status: planned 2026-12-30, not started. Part of `roadmap.md`.

## Goal

Connect the R8 or put its card in a reader, and deno offers to copy the new RAW files into dated
folders under `~/RAW` and adds them to the library. Photos that were
deleted in deno are not offered again as new.

**Done means**

1. Everything the 20 import tests of the earlier version checked is checked here, and passes.
2. Nothing on the camera is ever changed or deleted.
3. A file in a dated folder is always a complete copy that was read back and compared.
4. Nothing already in `~/RAW` is ever overwritten.
5. One real import from the R8, with Mat, over USB. A card reader too, if he uses one.

## What exists now

The earlier version of deno had this feature, and it is the starting point. It is in the history at
commit `a730d5c`: `core/camera_import.py` (finding, listing, copying), `ui/camera_workers.py` (threads),
`ui/import_dialog.py` (the panel), `ui/import_settings_dialog.py`, `tests/test_camera_import.py` and
`tests/test_import_dialog.py`. Read one with `git show a730d5c:core/camera_import.py`.

To build on:

| Need | Already there |
|---|---|
| Notes from a photo | `deno-app/src/reading.rs`, `file_info`. Core gets it as a closure, as `scan` does |
| Adding to the library | `Catalog::{folders, add_folder, upsert_photo}` |
| What was deleted | `Catalog::removed_photos`: name, size, path, and whether it went to the Trash |
| Settings | `Catalog::{setting, set_setting}` |
| Work in the background | `Scanning`, `receive`, `must_wait`, `progress` in `deno-app/src/library.rs` |
| Questions | `ask.rs` and the `Question` queue in `library.rs` |
| Calling `gio` | `deno-core/src/delete.rs` |

Mat's catalog already has the settings, and the names stay: `import_destination` =
`~/RAW`, `import_layout` = `month/day`, `import_open_automatically` = `1`.

## What must not change

- The camera is only read. No code path opens a file on it for writing, renames or removes one.
- Folder names: `2026 July/2026_07_20/IMG_6870.CR3`, with English month names.
- Tests never touch `~/RAW`, the real catalog or a real camera.

## Different from the earlier version, on purpose

1. **Deleted photos** are unticked and marked "deleted before", both those in the Trash and those
   only removed from deno. That mark wins over "already here", because the file of a photo that was
   only removed from deno is still on disk.
2. **Numbered copies count as the same photo.** When two photos share a name, the second is saved as
   `IMG_0001_2.CR3`. The earlier version then no longer recognised it and offered it as new every time. The library
   has 13 such files from earlier imports (`IMG_8104_1.CR3`). Compare size and name without `_N`.
3. **A cable pulled while listing** is an error. The earlier version skipped folders it couldn't read,
   so a half-read camera looked like one with fewer photos.
4. **Putting the file in place never overwrites,** even if one of that name appears in between. The
   earlier version checked first and then renamed. This one renames with "fail if it exists" (`rustix`,
   `renameat_with` and `NOREPLACE`) and tries the next number.
5. **Each import has its own temporary folder** (`.deno-incoming-<unique>`). A shared one would let
   two windows importing at once remove each other's files.
6. **Culling goes on while copying.** The panel closes when the copying starts, and progress shows
   under the folder tree, as for a scan.

## Not in this step

Thumbnails in the import panel, importing JPEGs or video, renaming, applying a preset on import,
making a backup copy, and deleting from the card afterwards.

## Steps

All of `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings` and
`cargo test --workspace` pass after each one. Core code goes in `crates/deno-core/src/import/`.

### Step 12.1: Copy one photo safely
The part that could lose photos, so it comes first.
Files: `import/copy.rs`, `import/mod.rs`, `lib.rs`, `Cargo.toml` (add `rustix`, the 1.x already in `Cargo.lock`)
Do: `copy_photo(photo, destination, staging, layout, day_of, progress)`. In this order: copy in 4 MB
pieces while hashing; sync to disk; check the size against the camera's; read the copy back and
compare hashes; set the file's time; make the dated folder; rename into place without overwriting.
The day comes from the photo's own date, or else the file's. If the target exists with the same
size and hash, return "already there" with its path; if it is another photo, try `_2`, `_3` and so on.
`Layout` has month/day, year/day and day.
Acceptance:
- a short read, or a copy that doesn't match, never reaches a dated folder
- a different photo with the same name is kept beside the first, which is unchanged byte for byte
- a target that appears between the check and the rename is not overwritten
- the photo's own date wins over the file's
Test: `cargo test -p deno-core import::copy`
Depends on: none

### Step 12.2: Copy many
Files: `import/copy.rs`
Do: `import_photos(photos, destination, layout, day_of, progress)`, returning what was copied, what was
already there, what failed with its reason, and whether it was stopped. Before starting, check that
the photos plus 500 MB fit. `progress` gets bytes done, bytes in total and the file name, and can
stop it in the middle of a file. The temporary folder goes away however it ends; leftovers more
than a day old are removed at the next import.
Acceptance:
- one unreadable file is reported and the rest are copied
- stopping leaves only complete files and no temporary folder
- too little space is noticed before anything is copied
- importing twice copies nothing the second time; two imports at once don't disturb each other
Test: `cargo test -p deno-core import`
Depends on: 12.1

### Step 12.3: Find cameras and list them
Files: `import/camera.rs`
Do: `find_cameras(parents)` looks in `/run/user/<id>/gvfs`, `/run/media/<user>` and `/media/<user>`: folders
starting with `gphoto2:`, and disks with a `DCIM` folder. Port the camera's readable name (without
maker suffix and serial number), and `mount_waiting_cameras`, which asks `gio mount -li` for cameras
nobody mounted, with a 20 s limit. `list_camera` gives RAW files oldest first and counts the rest.
After walking, check that the camera is still there.
Acceptance:
- finds a USB camera and a card by scratch folders shaped like their mounts, and not another disk
- `Canon_Inc._Canon_Digital_Camera_1234...` reads as "Canon Digital Camera"
- only unmounted cameras are picked from a recorded `gio mount -li` listing
- a camera that disappears while being listed gives an error, not a short list
Test: `cargo test -p deno-core import::camera`
Depends on: none

### Step 12.4: What is new, and into the library
Files: `import/known.rs`, `catalog.rs` if a query is missing
Do: `Known::gather(catalog, folders)` collects name and size of every photo in the catalog and of RAW
files under the destination and `~/RAW`, plus the deleted ones. `known.state(photo)` gives New,
AlreadyHere or DeletedBefore. `ImportSettings` load and save, with the catalog's names above. `add_to_library`
puts copied photos in the catalog, under the innermost folder that covers them, or else adds the
destination. A photo deleted before and ticked by hand comes back: forget its deletion, and add
it even if the file turned out to be on disk already.
Acceptance:
- trashed and only-removed photos are DeletedBefore; a numbered copy is AlreadyHere
- a deleted photo imported by hand is in the library again and survives a rescan
- the settings already in the catalog are read, and saved ones are there after a restart
- a copied photo that can't be read doesn't keep the others out of the library
Test: `cargo test -p deno-core import`
Depends on: 12.2

### Step 12.5: The import panel
Files: `deno-app/src/import.rs`, `deno-app/src/import/tests.rs`, `library.rs`, `app.rs`
Do: a question-style panel, opened by "Import..." beside "Add Folder..." or `Ctrl+Shift+I`. It shows the
camera's name and a line like "240 RAW photos, 12 new, 3 deleted before. 5 other files stay on the
camera." Below it, days, newest first, each with a tick, its count and size, opening to its photos.
New photos start ticked, the rest unticked. "Hide photos already on this computer" starts on and
hides the deleted ones too. Listing runs in the background. "Import 12 photos" closes the panel and
starts the copying, with progress and Stop where a scan has them. A scan, delete and import wait
for each other. At the end the library shows the folder of the last photo and says how many were
copied; photos that failed are listed in a dialog, as after a delete.
Acceptance:
- importing from a scratch camera puts three photos in the library, and a second look finds none new
- ticking a day ticks its photos, and a partly ticked day shows as such
- rating photos works while copying; Stop leaves complete files only
- unplugging while listing clears the panel; while copying, what failed is named
- closing the window stops an import within 15 s, with no half file in a dated folder
Test: `cargo test -p deno-app import`
Depends on: 12.3, 12.4

### Step 12.6: Notice the camera, and settings
Files: `deno-app/src/import.rs`, `deno-app/src/import/watch.rs`, `app.rs`
Do: a thread that looks every 2 s, and every 8 s asks for unmounted cameras. A newly connected camera
opens the panel, unless that is switched off, something is being asked, or an import is running;
then the line at the bottom says it is connected. Import settings: folder with Browse, the three
layouts with an example path for today, and "Open when a camera is connected". Save is off while
the folder isn't a full path or is a file.
Acceptance:
- a scratch camera that appears opens the panel once, not again every 2 s
- with the switch off it only says so, and "Import..." still works
- a new destination is used and remembered after a restart
- the watcher stops when the window closes, and starts in no test that doesn't ask for it
Test: `cargo test -p deno-app import`
Depends on: 12.5

### Step 12.7: A real import, with Mat
Files: `README.md`, `roadmap.md`, `camera-import.md`
Do: first a rehearsal into a scratch destination with a scratch catalog (`deno-app --library`), so
nothing lands in `~/RAW`. Then the real one. Note the speed, and whether the panel opened by itself.
Acceptance:
- the number of RAW files on the camera is the same before and after, and so are the hashes of five
- the copies open in Develop, in the right dated folders
- pulling the cable during the rehearsal names what failed, and importing again finishes the job
Test: by hand, with the camera
Depends on: 12.6

## Risks

- **The camera over USB is the unknown.** It goes through GNOME's mount, and no camera was connected
  while this was written. If file times or sizes from it prove unreliable, 12.7 shows it before
  anything reaches `~/RAW`. The fallback is a card reader, and after that the `gphoto2` crate.
- **A pulled cable can leave a read hanging.** That is why listing and copying never run in the window's
  thread, and why closing the window waits 15 s at most.

## Questions for Mat

Neither stops the work: without an answer it is built as described.

1. **Should photos you deleted before be hidden with the ones already here?** Planned: yes, with their
   number in the summary, and shown when you untick "Hide photos already on this computer".
2. **Cable, card reader, or both?** Planned: both work, and the cable is what gets the real test.
