# References for the Rust version

What the Python version renders for 17 photos, so that the Rust version can be compared with
it. The files are several GB and live in `~/.local/share/deno-reference` (or `$DENO_REFERENCE`).

    .venv/bin/python -m tools.make_reference --list
    .venv/bin/python -m tools.make_reference            # write them
    .venv/bin/python -m tools.make_reference --check    # render again, compare, write nothing

`photos.json` lists the photos and why each is there. `manifest.json`, beside the files, holds
a checksum of each one and of the Python code that made them. If the engine or `profile.npz`
changes, record them again.

Per photo, as NumPy `.npy` files (height, width, 3):

| File | What |
|---|---|
| `info.json` | size, lens, what LibRaw read from the file, and the settings behind `edited_*` |
| `decode_small.npy` | half-size decode reduced to 1500 px, linear ProPhoto, float32 |
| `decode_full.npy` | full decode, linear ProPhoto, 16-bit |
| `lens_full.npy` | the same after the lens profile, 16-bit |
| `default_small.npy`, `default_full.npy` | finished, no adjustments, 8-bit sRGB |
| `edited_small.npy`, `edited_full.npy` | finished, every adjustment in use, 8-bit sRGB |
| `stages/NN_name.npy` | what each engine stage returned on the way to `edited_small`, float32 |
| `sliders/name-low.npy`, `-high.npy`, `.json` | one control at a time (3 photos), 8-bit sRGB |
| `sliders_no_detail/` | the same with sharpening and colour noise reduction off |

`*_small` renders start from `decode_small.npy` and have no lens profile applied; `*_full` ones do.
