# RAW Library

A Lightroom-style photo manager and RAW editor: catalog your shoots, cull them with
star ratings, develop the keepers with GPU AI denoise, and batch-export portfolio JPEGs.

Non-destructive and reference-in-place — your original RAW files are never modified,
moved or copied. (Importing copies photos off a camera; the camera is only read.)

### Library

Browse, cull and rate a shoot. Ratings, pick flags and colour labels are applied from
the keyboard across a whole selection and shown on the thumbnails.

![Library module](docs/library.png)

### Develop

Histogram with clipping indicators, presets, white balance, tone, presence, GPU AI
denoise and lens corrections. Sliders render from a GPU-resident proxy, so they keep
up with the mouse.

![Develop module](docs/develop.png)

## Running

```bash
.venv\Scripts\python.exe main.py            # opens the library
.venv\Scripts\python.exe main.py photo.CR3  # opens one file straight into Develop
```

On Linux, set up once with the steps at the top of `requirements-linux.txt`, then:

```bash
.venv/bin/python main.py
.venv/bin/python main.py photo.CR3
```

## Modules

Switch modules with the tabs at the top right, or with the keyboard:

| Key | Module | What it does |
|-----|--------|--------------|
| `G` | **Library** | Thumbnail grid, folders, rating and filtering |
| `D` | **Develop** | Denoise, exposure, lens corrections, presets, single export |

Every panel collapses — click its title bar to fold away a section you aren't using.

### Library

- **Add Folder…** (`Ctrl+O`) catalogs a folder recursively. Re-scanning is safe — it
  refreshes file metadata and *never* touches your ratings or edits.
- **Import from Camera…** (`Ctrl+Shift+I`) opens by itself when a camera is connected over
  USB or a memory card is inserted (Linux). It copies new RAW files into dated folders such
  as `2026 July/2026_07_20`, and checks each copy against the original.
- **File > Import Settings…** sets the destination (`Desktop/RAW` at first), how folders are
  laid out, and whether the panel opens by itself.
- Filter by folder, minimum star rating, flag and colour label.
- **Batch Export** sends either the selected photos or everything matching the current
  filter to a folder of JPEGs, each rendered with its own saved adjustments.

Culling keys (apply to the whole selection):

| Keys | Action |
|------|--------|
| `0`–`5` | Set star rating |
| `P` / `X` / `U` | Pick / reject / unflag |
| `6` `7` `8` `9` | Red / yellow / green / blue label |
| `` ` `` | Clear colour label |
| `Enter` or double-click | Open in Develop |

### Develop

Adjustments are saved per photo automatically — switching photos, returning to the
library, or quitting all flush your edits to the catalog first.

- **AI Denoise** runs NAFNet-SIDD on the GPU (~19s for a 24MP frame on an RTX 3090).
  The result is kept on disk, so reopening the photo brings it straight back.
- **Presets** save the current adjustments under a name and apply them to any other
  photo. Saving over an existing name replaces it. Presets live in the catalog, so
  they are shared across every folder in your library.
- **Tone Curve, Color Mixer, Color Grading, Detail and Calibration** work on the same scales
  as Lightroom's.
- **Settings from Lightroom File…** (`Ctrl+L`) reads the settings stored in a JPEG exported by
  Lightroom, or an `.xmp` sidecar. Masks, healing, crop, grain and vignettes are not carried
  over; the status bar says when a file had any.
- `Ctrl+Z` / `Ctrl+Shift+Z` undo and redo, `Ctrl+Shift+C` / `Ctrl+Shift+V` copy and paste
  settings, `Ctrl+Shift+R` resets. The filmstrip below the photo switches photos.
- `\` toggles the before/after view.
- **Double-click** the photo to switch between fitting the window and 100%. Zoomed in,
  the view re-renders from every pixel of the photo (this needs a CUDA GPU; without one
  it stays at preview resolution).
- **Highlights** and **Shadows** move whole regions and keep the texture inside them.
  RAW files start from a colour profile fitted to Lightroom's output, with lens corrections
  for the lenses it knows (RF50mm F1.8 and RF100-400mm).
- Photos edited before that engine existed keep their old look. **Update to new tone
  engine**, at the top of the Basic panel, moves one over with its slider values intact.
- Batch export includes AI denoise for photos that have it on, using the stored result
  when there is one and running the model when there isn't.

## Where your data lives

```
%LOCALAPPDATA%\RawDenoise\   (Linux: ~/RawDenoise/)
  catalog.db     <- folders, photos, ratings, flags, labels, per-photo edits, presets
  thumbs\        <- cached grid thumbnails (safe to delete; they regenerate)
  denoise\       <- AI denoise results, up to 20 GB (safe to delete; re-run to rebuild)
models\          <- NAFNet denoise weights (~443 MB, downloaded on first denoise)
```

**`catalog.db` is the only irreplaceable file** — it holds every rating and edit you've
made. Back it up. Deleting `thumbs/` only costs regeneration time.

## Supported formats

RAW only: CR3, CR2, ORF, NEF, ARW, DNG, RAF, RW2, PEF, SRW. JPEGs and other images in the same
folders are ignored; JPEG is what deno exports.

## Performance notes

**Browsing.** The grid runs on the full-size JPEG preview embedded in each RAW
(~0.1s per photo) rather than a full demosaic decode (~1s). Thumbnails generate
lazily as you scroll and are cached to disk; decoded pixmaps are held in a bounded
LRU so memory doesn't grow with library size. Cataloging runs about 0.17s per photo,
so a 100–250 shot shoot takes 20–45 seconds.

**Editing.** Sliders render from a screen-resolution proxy kept resident on the GPU,
so adjusting exposure doesn't reprocess 24 megapixels on the CPU. Measured on a 24MP
frame with an RTX 3090:

| | per slider tick |
|---|---|
| Full-resolution CPU (the naive approach) | 2380 ms |
| CPU, screen-resolution proxy | 163 ms |
| **GPU, resident proxy** | **4.8 ms** (206 fps) |

These figures are for the older engines. The current engine takes about 40 ms per slider move
in the full window, histogram and painting included.

Lens corrections, which additionally resample the image, run at ~15 ms (68 fps).
Without CUDA the renderer falls back to the CPU proxy automatically.

Develop always works from the RAW decode, never the embedded JPEG. The preview has at least
one rendered pixel per screen pixel. Export always renders the full-resolution image. Both
run `core/develop_engine.py`, on the GPU when there is one. Its numbers live in
`core/profile.npz`, which `tools/fit_profile.py` fits to pairs of a RAW and its Lightroom
export. Photos on the second engine use `core/tone_engine.py`. Photos still on the legacy
tone engine export through the CPU code in `core/tone_pipeline.py`, exactly as before;
its GPU preview, and the one for `core/lens_correction.py`, are held to the CPU versions
by parity tests.

## Rust version

A rewrite in Rust is under way in `crates/`; the plan and its state are in
`docs/plans/rust-rewrite.md`. It has no window yet. The Python version gets no new features.

```bash
cargo test --workspace                                # quick tests
cargo test --release --workspace -- --include-ignored # also against the Python version and the real catalog
cargo run --release -p deno-cli -- info photo.CR3
```

The second needs the recorded references: see `tests/reference/README.md`.

## Tests

```bash
.venv\Scripts\python.exe -m pytest tests/ -q
```
