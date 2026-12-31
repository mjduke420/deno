# Plan: deno in Rust

Status: steps 1 to 11 done on 2026-12-30, and Mat is happy with the quality. Next: step 12. Written 2026-12-30.

The Python version is frozen: no new features go into it, and everything new is Rust only.

## Goal

deno as a native Linux program: one binary, no Python, no PyTorch. It does what the Python
version does today and its photos look the same. Canon RAW files only (CR3 and
CR2; Mat, 2026-12-30): the TG-5 photos are gone, and Olympus support went with them.

Why it is worth doing:

- The Python install is 6.5 GB (`.venv`), most of it PyTorch.
- Slider moves take about 40 ms, much of it copying pixels GPU -> CPU -> window. In Rust the
  rendered photo can stay on the GPU and be drawn from there.
- The camera, desktop launcher and file handling become ordinary Linux code.

What it will not do by itself: improve image quality. The colour maths and `profile.npz` carry
over unchanged. Quality work continues separately, in whichever version is current.

**Done means**

1. For 17 reference photos, Rust and Python exports differ by a mean of at most 1 level out of
   255 at 1500 px, and at most 2 levels at full size (demosaic excepted, see step 4).
2. Every feature in "What exists now" works, or is listed as dropped.
3. The three additions under "New in the Rust version" work.
4. A slider move takes under 16 ms in the full window on the RTX 3090.
5. It starts from the app menu with no Python installed.

## What exists now

About 8,200 lines of Python in `core/`, `ui/`, and 4,500 lines of tests.

| Area | Python files | Notes |
|---|---|---|
| RAW decode | `raw_loader.py` | rawpy (LibRaw), linear ProPhoto, trimmed to the camera's frame |
| Render engine | `develop_engine.py`, `detail.py`, `look_settings.py` | about 670 lines of torch; the core of the port |
| Fitted numbers | `profile.npz`, `lens_profile.py` | made by `tools/fit_profile.py` |
| Denoise | `denoise.py`, `denoise_cache.py` | NAFNet, 464 MB, 512 px tiles |
| Library | `catalog.py`, `scanner.py`, `thumbnails.py` | SQLite, `~/RawDenoise/catalog.db` |
| Camera import | `camera_import.py` | reads GNOME's camera mount as files |
| Lightroom settings | `lightroom_xmp.py` | from JPEG or .xmp |
| Export | `exporter.py`, `rendering.py` | JPEG, sRGB profile, camera tags |
| Window | `ui/` | PySide6: library grid, filmstrip, Develop, 9 panels, import |

**Dropped on purpose:** the two older engines (`tone_pipeline.apply_tone`, `tone_engine.py`).
The manual lens controls (Distortion, Vignetting, Remove Chromatic Aberration) stay: the current
engine uses them too. On 2026-12-30 the catalog had no edited or rated photos, so
nothing depends on them (54 rows hold saved settings, all of them defaults). Re-check in step 2. Windows support goes too.

## New in the Rust version

Asked for by Mat on 2026-12-30.

**1. Select several photos in the library, then rate or delete them together.**
Python can already rate a selection (Ctrl/Shift+click, then `0`-`5`), but nothing on screen says
so, and it cannot delete. In Rust:

- Click, Ctrl+click, Shift+click, drag a box over empty space, `Ctrl+A`, `Esc` to clear.
- With two or more selected, a bar shows "12 selected" with stars, flag, label and Delete.
- Right-clicking a selected photo acts on the whole selection. Right-clicking one outside the
  selection selects that photo first, so the menu never acts on photos you were not pointing at.
- Delete (`Del` or the menu) opens one dialog with the count: **Move to Trash**, **Remove from
  deno only**, **Cancel**. Cancel has the focus, so a stray Enter deletes nothing.
- deno never erases a file for good. If a file cannot go to the Trash, it stays where it is, stays
  in the library, and is named in the result.
- Only the RAW goes. A JPEG or .xmp beside it is left alone.

This changes a rule: until now deno never moved an original. It now does so only from that button.

**2. Right-click to rate in Develop,** on the photo and on the filmstrip: 0 to 5 stars, flag and
label, with the current ones ticked. The photo stays open, even if its new rating no longer fits
the library filter.

**3. A Reset button in Develop, directly under Presets.** Python has the action (`Ctrl+Shift+R`,
Edit menu) but no button. It puts back every slider, curve, lens and denoise setting. It keeps the
rating, flag and label, asks nothing, and `Ctrl+Z` undoes it. It is greyed out when there is
nothing to reset.

## What I checked before writing this

- **`rawler` 0.8.0 reads these files correctly.** On 40 random photos from `~/RAW` (34 CR3 from
  the EOS R8, 6 ORF from the TG-5) its sensor data was identical to LibRaw's, value for value.
  White balance matched too. Decoding took about 200 ms.
- **Its white level differs: 12735 against LibRaw's 16383** on the one R8 file compared. The
  profile was fitted with LibRaw's scaling, so using rawler's number would shift the brightness of
  every photo. Its active area also starts 2 columns further in, though the final 6000x4000 crop
  is the same. Black level differs by 1.
- Found in step 3, all handled in `deno-raw`: LibRaw scales a photo by its brightest pixel when that
  is within 25% of white; rawler renames lenses ("RF 50mm" for "RF50mm"), which would have switched
  the lens profiles off.
- **A bug in the Python half-size decode:** it is not trimmed to the photo's frame (3011 x 2012, not
  3000 x 2000). deno never uses it, but `tools/fit_profile.py` does, so the lens profiles were fitted
  with photos 0.4% off in scale. Fix it before the next fit, and compare the result.
- Fader and fanii already use egui, but at 0.29. Current is 0.38.

## Choices

| Need | Use | Why, and what else was considered |
|---|---|---|
| Window | `eframe`/`egui` 0.38 on wgpu | Same toolkit as Fader, and it can draw our GPU texture directly. GTK4 looks more native but custom panels, curves and wheels are more work. |
| GPU maths | `wgpu` compute shaders (WGSL) | No CUDA needed, any GPU works. Use the wgpu version egui 0.38 uses, not simply the newest. |
| RAW | `rawler` | Pure Rust, verified above. LGPL-2.1 and its API is not stable, so pin the exact version. Fallback: LibRaw through a small C binding. |
| Demosaic | our own, on the GPU | See step 4. |
| Denoise | `ort` (ONNX Runtime) with CUDA | Runs the same NAFNet weights. Still a release candidate. It is a large library, so it is an optional download: without it, only Denoise is unavailable. |
| Catalog | `rusqlite` | Same database format as today. |
| Previews, JPEG | `image`, `jpeg-encoder` | Must allow full colour resolution (4:4:4) and an ICC profile. Check before committing. |
| Camera | GNOME's mount, as now | Already works as files. `gphoto2` crate only if that proves unreliable with the real camera. |

Layout, as a workspace like Fader:

    crates/deno-core     settings, catalog, scanning, import, Lightroom settings (no GPU, no window)
    crates/deno-raw      decode and demosaic
    crates/deno-engine   the WGSL render chain, detail, lens corrections
    crates/deno-export   from a RAW file and its edits to a finished JPEG
    crates/deno-denoise  ONNX, tiling, cache
    crates/deno-app      the egui window
    crates/deno-cli      render a photo to a file, for tests and comparisons

The Python version stays usable in the same repo until step 15. `tools/fit_profile.py` stays in
Python for good: it needs PyTorch's gradients, runs rarely, and only its output file ships.

## Steps

Riskiest first. After each step there is something to run. `cargo fmt --check`, `cargo clippy
-- -D warnings` and `cargo test --workspace` must pass at the end of every one.

### Step 1: Record what the Python version renders (done)
Files: `tools/make_reference.py`, `tests/reference/README.md`
Do: choose RAWs covering both lenses, high ISO, blown highlights, portrait
orientation, and IMG_6870. For each, save the settings as JSON, the linear decode at 1500 px, the
output after each engine stage at 1500 px, and the final render. Also one render per slider at
-100 and +100. Store outside git, since they are large.
Acceptance: re-running gives identical files; a listing shows 17 photos and every slider.
Test: `.venv/bin/python -m tools.make_reference --check`
Depends on: none

### Step 2: Workspace, settings and catalog (done)
Files: `Cargo.toml`, `crates/deno-core/src/{settings,catalog,formats}.rs`
Do: port `ToneSettings`, `LookSettings`, `LensSettings`, `EditState` and `catalog.py`. Read the
JSON Python writes. Hide non-RAW rows as Python does. Work on a copy of the catalog. If any photo
has edits on engine 1 or 2, stop and ask Mat. Bulk rating, flag and label changes are one
transaction, as in Python.
Acceptance: opens a copy of the real catalog and counts the same photos as Python; edits
round-trip; damaged JSON gives defaults.
Test: `cargo test -p deno-core`
Depends on: none

### Step 3: Decode a RAW (done: worst photo 0.06/255 off)
Files: `crates/deno-raw/src/{lib,decode}.rs`, `crates/deno-cli/src/main.rs`
Do: decode with rawler, then apply LibRaw's black and white levels, white balance and the
camera-to-ProPhoto matrix. Put the levels per camera in a table with a comment on why. Handle the
crop and orientation.
Acceptance: half-size output (no demosaic needed) is within 0.5/255 of the reference decode for
all 17 photos, including portrait ones.
Test: `cargo test -p deno-raw -- --include-ignored`
Depends on: 1

### Step 4: Demosaic (done)
Files: `crates/deno-raw/src/demosaic.rs`, `demosaic.wgsl`, `crates/deno-gpu/src/lib.rs`
Do: full-size demosaic on the GPU. Python uses LibRaw's default (AHD). Start with RCD, which is
newer and generally cleaner on fine detail; it need not match AHD pixel for pixel.
Acceptance: no colour fringes or mazes on fine detail in 100% crops of 5 photos; sharpness of the
rose no worse than Python's; mean colour unchanged; under 100 ms on the 3090.
Test: `.venv/bin/python -m tools.demosaic_sheet ~/deno-review/demosaic.html`, and Mat looks at the page
Measured: typically 48 ms, now and then 100. Average colour within 1% of Python, except blue in dark
photos above ISO 16000: up to 3% darker, and closer to what the sensor measured. Python cuts noise off
at black, which adds blue; Rust still does too, before the demosaic. Keeping the values below black
would remove that tint, but the profile was fitted with it, so that is for the next fit.
Depends on: 3

### Step 5: The engine, tone half (done: matches to 0.001/255)
Files: `crates/deno-engine/src/{lib,color,curves,profile}.rs`, `shaders/{common,tone,around}.wgsl`,
`tools/export_profile.py` (writes `profile.bin`; run it after every fit)
Do: exposure, white balance, calibration, camera profile table, Highlights/Shadows, clarity,
texture, the slider curve and the point curves. Read the numbers from `profile.npz`, converted to
a plain binary file by a small Python script. Curves are built on the CPU and uploaded.
Acceptance: each stage within 1/255 mean of the reference on all 17 photos; the Python tests for
"no slider reverses tones" ported and passing.
Test: `cargo test -p deno-engine -- --include-ignored`
Measured on the 3090: 1.7 ms at 1920x1280 with regions, clarity, texture and curves in use, 25 ms at 24 megapixels.
Depends on: 1, 3

### Step 6: The engine, colour half (done: matches to 0.001/255)
Files: `shaders/color.wgsl`, `crates/deno-engine/src/{grading,lib}.rs`
Do: mixer, vibrance, saturation, grading, dehaze's colour part, output encoding.
Acceptance: final render within 1/255 mean of the reference, sharpening off; the direction tests
for every colour slider ported and passing.
Test: `cargo test -p deno-engine -- --include-ignored`
Measured on the 3090: too little to notice, still 1.7 ms at 1920x1280 and 25 ms at 24 megapixels.
Depends on: 5

### Step 7: Detail and lens corrections (done: full size matches to 0.01/255)
Files: `shaders/{detail,lens}.wgsl`, `crates/deno-engine/src/{detail,lens}.rs`
Do: port `detail.py`, `lens_profile.py` and the manual controls in `lens_correction.py`, including bicubic resampling and pixel scaling, so
the preview matches the export.
Acceptance: full-size render within 2/255 mean of the reference, demosaic taken from the reference;
preview against shrunken export within the limit the Python test uses.
Test: `cargo test -p deno-engine -- --include-ignored`
Measured on the 3090, every slider in use: 8 ms at 1920x1280, 81 ms at 24 megapixels.
Depends on: 6

### Step 8: Export from the command line (done; Mat approved the quality)
Files: `crates/deno-export/`, `crates/deno-core/src/lightroom.rs`, `crates/deno-cli/src/main.rs`
Do: full-size JPEG, 4:4:4, sRGB profile, camera tags, orientation set to upright. Reads the settings
from a Lightroom JPEG or .xmp. A photo with AI denoise on is refused until step 14 exists.
Acceptance: `deno-cli export IMG_6870.CR3 out.jpg --settings-from IMG_6870.jpg` scores within 0.2 of
the Python export against Lightroom's file; tags show EOS R8.
Test: `cargo test -p deno-export -- --include-ignored`
Measured, distance from Lightroom (delta E, lower is better):
- IMG_6870: Rust 3.40, Python 3.39.
- 22 more of Mat's Lightroom exports: medians 4.23 against 4.19 up to ISO 3200 (12 photos), 1.03
  against 1.06 at ISO 5000 to 10000 (7), 1.58 against 1.64 at ISO 12800 and 16000 (3).
- Rust and Python differ from each other by up to 0.7 of a level at 1500 px up to ISO 2500, and by up
  to 5.7 at ISO 16000 and above. That comes from the demosaic, not the engine. There is no usable
  Lightroom export above ISO 16000 to say which is closer there.
Speed: read 0.25 s, render 0.36 s, JPEG 0.4 s. It needs about 4 GB on the card, so it fails with "out
of memory" while a language model fills it. Python falls back to the CPU; Rust has no such fallback.
Depends on: 4, 7. **Decision point:** if quality is not there, stop before building the window.

### Step 9: Window with one photo (done)
Files: `crates/deno-app/src/`, `crates/deno-engine/src/screen.rs`
Do: open a RAW, draw the engine's texture directly, fit and 100% zoom, pan, Basic sliders.
Acceptance: slider moves under 16 ms at 1920x1080, measured and printed with `--timings`; another
program filling the GPU costs a frame, not a crash.
Test: `cargo run --release -p deno-app -- --timings IMG_6870.CR3`
Measured at 1920x1080 with every slider in use: 5 ms to render, 10 ms for a whole frame (as fast as the
screen refreshes). At 100% a slider moves a smaller render at once, and the sharp one (about 80 ms)
follows when it has rested for 0.15 s.
When the card is full: the last picture stays and it tries again every second; a photo being opened
waits. Starting needs about 200 MB free, or it closes with "Not enough memory left".
Not in it yet: saving edits (step 11). Photos open from the command line or by dropping a file.
Depends on: 7

### Step 10: Library (done)
Files: `crates/deno-core/src/{scan,thumbnails}.rs`, `crates/deno-raw/src/shot.rs`,
`crates/deno-app/src/{library,grid,marks,selection,folders,thumbs,reading}.rs`
Do: folder tree, thumbnail grid (only visible rows are loaded), filters, ratings, flags, labels,
the same culling keys, filmstrip. Selecting several photos, the selection bar and the right-click
menu, as described under "New in the Rust version", without Delete.
Acceptance: scrolling the whole library stays smooth; ratings survive a restart and a rescan;
rating 500 selected photos takes under 200 ms; a right-click outside the selection changes only that
photo.
Test: `cargo test -p deno-core -p deno-app`; `deno-app --timings` without a photo scrolls the library.
Measured: scrolling past all 5399 photos in 9 s, 10 ms a frame (as fast as the screen refreshes), 99 of
100 under 13 ms. A rescan with nothing new takes 0.08 s. A new photo takes about 20 ms to catalog and
8 ms for its thumbnail. Notes read from 135 photos are the same as Python's, and thumbnails made by
Python are found and used.
A rated photo that no longer passes the filter stays until the filter or folder is changed, so the
grid doesn't move under the mouse.
Depends on: 2, 9

### Step 10b: Delete photos (done)
Files: `crates/deno-core/src/{delete,catalog,scan}.rs`, `crates/deno-app/src/{library,ask}.rs`
Do: the delete dialog and both kinds of delete, for one photo or many. Use the desktop's Trash through
`gio trash` (the `trash` crate is no longer maintained), so files can be restored from Files. For each photo:
trash the file, then remove its row, thumbnail and stored denoise result. Run it off the window's
thread, with progress. If the open photo is deleted, close it before its edits are saved. Record
name, size and path of every deleted photo in a new `removed_photos` table, which Python ignores.
Rescans skip photos that were only removed from deno; adding the folder again by hand offers to
bring them back. Camera import leaves both kinds unticked, marked "deleted before".
Acceptance: tests use scratch folders only, never `~/RAW`; a trashed file is restored byte for byte;
when the 3rd of 5 files cannot be trashed, the other 4 go and the 3rd keeps its file, rating and
edits; "Remove from deno only" leaves the file and survives a rescan; Cancel changes nothing.
Test: `cargo test -p deno-core delete`
Left for later: the import marks (step 12) read `removed_photos`, which has name and size. The table keeps
one entry per path. A file restored from the Trash is found again by "Look for new photos", but its
rating and edits are gone.
Depends on: 10

### Step 11: The other Develop panels (done)
Files: `crates/deno-app/src/{editor,history,panels/*}.rs`
Do: curve, mixer, grading wheels, detail, lens, calibration, presets, histogram. Saving as you
edit, undo and redo, copy and paste, before/after. The Reset button under Presets, and the
right-click rating menu on the photo and filmstrip (the same menu code as step 10).
Acceptance: every control in the Python version is present and moves the photo; edits survive a
restart; Reset gives the same picture as a never-edited photo, keeps the rating, and one undo brings
every edit back; a rating set in Develop shows in the library.
Test: `cargo test -p deno-app`
`cargo test --release -p deno-app -- --ignored` drives the whole window on copies of three real photos.
Measured at 1920x1080 with every slider in use and the histogram counted: 4 ms to render, 10 ms a frame.
Edits are saved 0.4 s after a change comes to rest, and when the photo, page or window is closed. Undo
lasts while a photo is open, as in Python. Pasting onto photos that are not open can't be undone.
Not in it: denoise (step 14), and exporting from the window (step 13).
Depends on: 9, 10

### Step 12: Camera import
Files: `crates/deno-core/src/import.rs`, `crates/deno-app/src/import.rs`
Do: port `camera_import.py`, the panel and the import settings. Never write to the camera. A file
gets its final name only after its copy has been checked.
Acceptance: the Python tests ported and passing (cancel, full disk, pulled cable, same name twice);
one real import from the R8 with Mat.
Test: `cargo test -p deno-core import`
Depends on: 10, 10b

### Step 13: Lightroom settings and batch export
Files: `crates/deno-core/src/lightroom.rs`, `crates/deno-app/src/export.rs`
Do: port `lightroom_xmp.py`, `Ctrl+L`, and batch export with progress and cancel.
Acceptance: all 240 JPEGs in `~/RAW/1Final` give the same settings as Python.
Test: `cargo test -p deno-core lightroom -- --include-ignored`
Depends on: 8, 11

### Step 14: AI denoise
Files: `crates/deno-denoise/src/*.rs`, `tools/export_nafnet.py`
Do: convert NAFNet to ONNX, port the tiling, blending and regional colour match, and the cache.
Acceptance: within 1/255 mean of Python's denoise; no slower than Python; no tile seams on a plain wall
with contrast x4; without ONNX Runtime the app still runs and says why Denoise is off.
Test: `cargo test -p deno-denoise -- --include-ignored`
Depends on: 7

### Step 15: Switch over
Files: `packaging/`, `README.md`
Do: icon, app menu entry, install script. Mat uses it for a while; then, with his OK, the Python
app moves to a `python-final` git tag and leaves the main branch. `tools/` stays.
Acceptance: starts from the menu; everything under "Done means" is measured and written down.
Test: a clean install under a scratch HOME
Depends on: all

Crop, masks and healing come after this, in Rust only, so they are not built twice.

## Risks and open questions

Risks:

- **Brightness shift from the different white level.** Found already; step 3 tests for it.
- **`rawler` changes its API or misreads a future camera.** Pinned version, everything behind
  `deno-raw`, LibRaw as the fallback.
- **egui is not made for photo apps.** The photo itself is our own shader, so quality is not
  affected. The grid is the thing to watch (step 10).
- **Colour on a wide-gamut screen.** Python does not manage this either. Not in this plan.
- **ONNX Runtime with CUDA is fiddly to install.** Kept optional, and last.

- **Delete is the first feature that can lose photos.** It has its own step, only uses the Trash, and
  its tests never touch the real library. The Python version does not know about `removed_photos`, so
  a rescan there would bring back photos that were only removed from deno.

Questions for Mat:

1. **When to start?** Answered 2026-12-30: now. A change to the look in Python means recording the
   references again (about 10 minutes).
2. **Crop before or after?** The plan says after, in Rust only. If you need crop soon, it should go
   in Python now and be added to the port.
3. **Same catalog or a fresh one?** The plan keeps the format, so either version can open it. A
   fresh start is also fine while there are no ratings or edits.
4. **Who builds it?** Steps are sized to work as cards for CLU. Steps 3 to 7 need close comparison
   work and are better done in a session like this one.
5. **Delete: is asking each time right?** Answered 2026-12-30: yes, ask each time.
6. **Do you want the three additions in the Python version too?** Answered 2026-12-30: no, Rust only.
