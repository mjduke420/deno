# deno: where it stands and what comes next

A native Linux program for Canon RAW files (CR2 and CR3): catalog, cull, develop and export. Written
in Rust, with the photo developed on the graphics card.

**Working:** decoding, the develop engine, the library, deleting, Develop with every panel but denoise,
saved edits, undo, presets, and export from the command line.

**Next:** step 12, camera import.

An earlier version of deno, in another language, had camera import, batch export and AI denoise. It
was removed on 2026-12-30 and is in the history at commit `a730d5c`, which the steps below point to
as the starting point: `git show a730d5c:<path>`.

## Decisions that still hold

| Need | Use | Why |
|---|---|---|
| Window | `eframe`/`egui` 0.38 on wgpu | It draws the engine's texture directly |
| GPU maths | `wgpu` compute shaders | No CUDA, any card. The version egui uses, not simply the newest |
| RAW | `rawler`, exact version pinned | Pure Rust. Its API and numbers change between releases, so everything is behind `deno-raw` |
| Demosaic | our own RCD, on the card | Written from the published method |
| Trash | `gio trash` | The `trash` crate is no longer maintained |
| Camera | GNOME's mount, read as files | `gphoto2` only if that proves unreliable |
| Denoise | `ort` (ONNX Runtime) with CUDA, optional | Without it only Denoise is unavailable |

- One engine renders the preview and the export, so they can't drift apart.
- Edits stay in the JSON format they have, so existing catalogs keep opening.
- deno never erases a file for good. Delete asks every time, only uses the Trash, and only takes the RAW.
- Tests never touch the real library.

## Colour

- The profile (`crates/deno-engine/src/profile.bin`) was fitted to Lightroom's output from photos decoded
  by LibRaw. So `deno-raw` uses LibRaw's black and white levels, not rawler's: 16383 against 12735 for
  white on the R8. It also counts a photo's brightest value as white when that is within 25% of it.
- Values below black are cut off before the demosaic, which adds a little blue to dark photos above ISO
  16000. Keeping them would be closer to the sensor, but the profile was fitted with the tint.
- The lens profiles were fitted with photos 0.4% off in scale. Fix that at the next fit.
- **A new fit needs a tool.** The one that made the profile went with the earlier version
  (`tools/fit_profile.py` and `tools/export_profile.py` in `a730d5c`).

Distance from Lightroom's own exports (delta E, lower is better): 3.40 for IMG_6870; medians of 4.23 up to
ISO 3200 (12 photos), 1.03 at ISO 5000 to 10000 (7) and 1.58 at ISO 12800 and 16000 (3).

The engine matches the recorded reference renders to 0.01 of 255. See `crates/deno-reference/README.md`.

## Measured on the RTX 3090

| | |
|---|---|
| Demosaic, 24 megapixels | typically 48 ms |
| Develop, every slider in use | 8 ms at 1920x1280, 81 ms at 24 megapixels |
| Slider move in the window at 1920x1080, histogram counted | 4 ms to render, 10 ms a frame |
| Export | read 0.25 s, render 0.36 s, JPEG 0.4 s |
| Scrolling past 5399 photos | 10 ms a frame, 99 of 100 under 13 ms |

`deno-app --timings` measures the window again. Export needs about 4 GB on the card and fails with "out
of memory" while something else fills it. The window waits and tries again.

## Steps

`cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings` and
`cargo test --workspace` pass at the end of every one. Steps 1 to 11 are done.

### Step 12: Camera import
Planned in `camera-import.md`, as steps 12.1 to 12.7.

### Step 13: Export and Lightroom settings in the window
Files: `crates/deno-app/src/export.rs`, `crates/deno-app/src/library.rs`, `crates/deno-export/src/lib.rs`
Do: export the selection, or everything the filter shows, to a folder of JPEGs, each with its own edits,
with quality, progress and Stop. One photo from Develop, too. `Ctrl+L` takes the settings from a
Lightroom JPEG or `.xmp` (`deno-core/src/lightroom.rs` reads them already) onto the selection.
Start from: `core/exporter.py`, and `lightroom_settings_dialog` in `ui/main_window.py`
Acceptance: never replaces a file; one bad photo doesn't stop the rest and is named; Stop leaves only
complete files; an exported file is the same as `deno-cli export` makes; what Lightroom had that deno
doesn't is named.
Test: `cargo test -p deno-export -p deno-app export`
Depends on: none

### Step 14: AI denoise
Files: `crates/deno-denoise/src/*.rs`
Do: NAFNet (SIDD) through ONNX Runtime, on overlapping tiles of 512 pixels with 32 of overlap, blended with a
feathered mask, then matched to the photo's own colour at large scale. Work in 12 bits with a gamma
of 2.2: 8 bits shows steps in dark walls. Keep results on disk, up to 20 GB, named as thumbnails are.
Start from: `core/denoise.py` and `core/denoise_cache.py`
Acceptance: no tile seams on a plain wall at 4 times the contrast; without ONNX Runtime the app still
runs and says why Denoise is off; a photo with denoise on can be exported.
Test: `cargo test -p deno-denoise -- --include-ignored`
Depends on: none. The weights first have to be converted to ONNX, once.

### Step 15: Packaging
Files: `packaging/`, `README.md`
Do: icon, app menu entry and an install script.
Acceptance: a clean install under a scratch HOME starts from the menu.
Depends on: 12, 13

After that: crop, masks and healing.

## Risks

- **`rawler` misreads a future camera.** The fallback is LibRaw, behind `deno-raw`.
- **Colour on a wide-gamut screen** is not managed.
- **ONNX Runtime with CUDA is fiddly to install.** That is why it is optional.
