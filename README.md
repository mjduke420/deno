# deno

Deno is a RAW file manager and darkroom development tool. Built for Linux first using Rust, with deno you can catalog your shoots, cull them with star ratings, develop the keepers with GPU machine learning denoise, and batch-export portfolio JPEGs.

Non-destructive and reference-in-place: your original RAW files are never modified, moved or copied. Import directly from your Canon camera. Supports CR2 and CR3 RAW formats.

## Status

Working today: the library, culling, Develop with saved edits, denoise, deleting, and exporting
JPEGs from the command line. Still to come: camera import and exporting from the window. See `docs/plans/roadmap.md`.

Only CR3 files from a Canon EOS R8 have been tested so far. Photos are developed on the graphics
card. It is tested on an RTX 3090, and exporting needs about 4 GB of free memory on it.

### Library

Browse, cull and rate a shoot. Ratings, pick flags and colour labels are applied from the keyboard
or a right-click, across a whole selection, and shown on the thumbnails.

![Library](docs/library.png)

### Develop

Histogram with clipping lamps, presets, white balance, tone, presence, tone curve, colour mixer,
colour grading, sharpening, lens corrections and calibration, on the same scales as Lightroom's.
The photo stays on the graphics card, so it keeps up with the mouse.

![Develop](docs/develop.png)

## Running it

You need Linux, a graphics card with Vulkan, and [Rust](https://rustup.rs).

```bash
cargo run --release -p deno-app              # opens the library
cargo run --release -p deno-app -- photo.CR3 # opens one photo in Develop
cargo install --path crates/deno-app         # installs it as deno-app
```

From the command line:

```bash
cargo run --release -p deno-cli -- info photo.CR3
cargo run --release -p deno-cli -- export photo.CR3 out.jpg [--settings-from lightroom.jpg] [--quality 95] [--denoise 0.9]
```

`--settings-from` takes the settings from a JPEG exported by Lightroom, or an `.xmp` sidecar. Masks,
healing, crop, grain and vignettes are not carried over, and it says when a file had any. Export
never replaces a file.

## Using it

`G` is the Library and `D` is Develop. Click a panel's title to fold it away.

### Library

- **Add Folder...** (`Ctrl+O`, or drop a folder on the window) catalogs a folder and everything in it.
  Doing it again is safe: only new and changed files are read, and ratings and edits are never touched.
- Right-click a folder to look for new photos, or to remove it from deno.
- Select several photos with `Ctrl`+click, `Shift`+click, `Ctrl+A` or by dragging a box.
- Filter by folder, minimum star rating, flag and colour label.

| Keys | Action, on the whole selection |
|------|--------|
| `0` to `5` | Set star rating |
| `P` / `X` / `U` | Pick / reject / unflag |
| `6` `7` `8` `9` | Red / yellow / green / blue label |
| `` ` `` | Clear colour label |
| `Del` | Delete |
| `Enter` or double-click | Open in Develop |

**Delete asks every time.** Either the RAW files go to the desktop's Trash, from where they can be
restored, or they are only taken out of deno and stay where they are. A JPEG or `.xmp` beside a photo
is left alone. This needs `gio`, which is part of GLib.

### Develop

Edits are saved as you go, for each photo.

| Keys | Action |
|------|--------|
| `Ctrl+Z` / `Ctrl+Shift+Z` | Undo / redo |
| `\` | Before and after |
| `Ctrl+Shift+R` | Reset every setting; the rating stays |
| `Ctrl+Shift+C` / `Ctrl+Shift+V` | Copy / paste settings, also onto a selection in the Library |
| Left / right | Previous / next photo |
| Double-click the photo | Fit the window, or 100% |
| Double-click a slider | Put it back |

Presets save the current settings under a name, for any other photo. Photos start from a colour
profile fitted to Lightroom's output, with lens corrections for the lenses it knows (RF50mm F1.8 and
RF100-400mm).

### Denoise

Turn on **Enable Denoise** in Develop and set the strength. deno measures how noisy a photo is by itself.

The denoiser is deno's own. It works on the sensor's values before they are demosaiced, where noise is still
simple. It splits the photo into bands from fine to coarse and turns each down by an amount between nothing and
all, so it can take detail away but never paint any. A small machine learning model, trained from scratch, decides how much. It
runs as shaders on any graphics card with Vulkan; there is nothing to download.

It was made for the Canon EOS R8. At ISO 102400 fine detail is smeared and deep shadows turn grey, and coloured
specks can stay along dark edges. More in `crates/deno-denoise/README.md`.

## Where your data lives

```
~/RawDenoise/
  catalog.db     <- folders, photos, ratings, flags, labels, edits, presets
  thumbs/        <- thumbnails (safe to delete; they are made again)
  denoise/       <- denoised photos, up to 20 GB (safe to delete too)
```

**`catalog.db` is the only irreplaceable file:** it holds every rating and edit you've made. Back it
up. A catalog from an earlier version of deno is copied to `catalog-before-rust.db` before it is first
opened. `--library <folder>` uses another folder.

## Speed

Measured at 1920x1080 on an RTX 3090, with 24 megapixel photos:

| | |
|---|---|
| Moving a slider, every slider in use | 4 ms to render, 10 ms for the whole frame |
| Exporting a photo | about 1 s |
| Denoising a photo, the first time | about 2 s |
| Scrolling past 5399 photos | 10 ms a frame |
| Looking for new photos when there are none | 0.08 s |

## Developing deno

```bash
cargo test --workspace                                # quick tests
cargo test --release --workspace -- --include-ignored # also with real photos and recorded renders
```

The second needs files that are not in this repo: see `crates/deno-reference/README.md`.

    crates/deno-core       settings, catalog, scanning, deleting, Lightroom settings
    crates/deno-raw        decoding and demosaicing
    crates/deno-gpu        what the shaders run on
    crates/deno-denoise    the denoiser: its shaders and trained weights
    crates/deno-engine     the develop engine and lens corrections, as WGSL shaders
    crates/deno-export     from a RAW file and its edits to a finished JPEG
    crates/deno-app        the window
    crates/deno-cli        the command line
    crates/deno-reference  reads the recorded renders, for tests
