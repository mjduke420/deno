# Reference renders

What an earlier version of deno made of 17 photos. The tests that say "needs the recorded references"
compare today's decoding, engine and export with them, so that a change to the look is never an
accident.

They are 14 GB and live outside git, in `~/.local/share/deno-reference` or `$DENO_REFERENCE`.
**Back them up: they can't be made again.** The version that made them is gone. If the look
is changed on purpose, record a new set from this version and say so in the commit.

    cargo test --release --workspace -- --include-ignored

Per photo, as `.npy` files (height, width, 3):

| File | What |
|---|---|
| `info.json` | path, size, lens, what LibRaw read from the file, and the settings behind `edited_*` |
| `decode_small.npy` | half-size decode reduced to 1500 px, linear ProPhoto, float32 |
| `decode_full.npy` | full decode, linear ProPhoto, 16-bit |
| `lens_full.npy` | the same after the lens profile, 16-bit |
| `default_small.npy`, `default_full.npy` | finished, no adjustments, 8-bit sRGB |
| `edited_small.npy`, `edited_full.npy` | finished, every adjustment in use, 8-bit sRGB |
| `stages/NN_name.npy` | what each engine stage returned on the way to `edited_small`, float32 |
| `sliders/name-low.npy`, `-high.npy`, `.json` | one control at a time (3 photos), 8-bit sRGB |
| `sliders_no_detail/` | the same with sharpening and colour noise reduction off |

`*_small` renders start from `decode_small.npy` and have no lens profile applied; `*_full` ones do.
`manifest.json` holds a checksum of each file.
