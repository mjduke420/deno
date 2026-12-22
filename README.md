# RAW Library

A Lightroom-style photo manager and RAW editor: catalog your shoots, cull them with
star ratings, develop the keepers with GPU AI denoise, and batch-export portfolio JPEGs.

Non-destructive and reference-in-place — your original RAW files are never modified,
moved or copied.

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

- **AI Denoise** runs NAFNet-SIDD on the GPU (~13s for a 24MP frame on an RTX 3090).
  The result is kept on disk, so reopening the photo brings it straight back.
- **Presets** save the current adjustments under a name and apply them to any other
  photo. Saving over an existing name replaces it. Presets live in the catalog, so
  they are shared across every folder in your library.
- `\` toggles the before/after view.
- **Double-click** the photo to switch between fitting the window and 100%. Zoomed in,
  the view re-renders from every pixel of the photo (this needs a CUDA GPU; without one
  it stays at preview resolution).
- **Highlights** and **Shadows** move whole regions and keep the texture inside them.
  RAW files also start with a camera-like contrast curve.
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

RAW: CR3, CR2, ORF, NEF, ARW, DNG, RAF, RW2, PEF, SRW — plus JPEG, PNG and TIFF.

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

Lens corrections, which additionally resample the image, run at ~15 ms (68 fps).
Without CUDA the renderer falls back to the CPU proxy automatically.

Export always renders the full-resolution image, not the proxy. Tone runs through
`core/tone_engine.py` for both, on the GPU when there is one. Photos still on the legacy
tone engine export through the CPU code in `core/tone_pipeline.py`, exactly as before;
its GPU preview, and the one for `core/lens_correction.py`, are held to the CPU versions
by parity tests.

## Tests

```bash
.venv\Scripts\python.exe -m pytest tests/ -q
```
