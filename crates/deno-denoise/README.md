# deno-denoise

Takes the noise out of a RAW photo before it is demosaiced, on the graphics card. This is a port of
the lab's BGP network ("bounded gain pyramid") to WGSL compute shaders, and of its variant BGPP
("bounded gain pyramid with a pilot").

Export and the Develop view use it for photos with denoise on (see "How it plugs in" below). In
Develop the network runs once per photo in the background (`deno-app/src/denoising.rs`), and
each strength is a blend on the CPU, demosaiced on the card.

## What it does

The input is packed Bayer: the mosaic split into four half size channels R, G1, G2, B (the pixels
at (0,0), (0,1), (1,0) and (1,1) of each 2x2 square). The values are sensor values (DN) with the
black level taken away and nothing clipped, so values below 0 stay below 0.

1. The network's input is a variance stabilised copy of the photo (generalised Anscombe, from the
   noise model `a`, `b`) and the noise level `log(a) / 4`.
2. A small U-Net gives features at 1, 1/2, 1/4 and 1/8 size.
3. The photo is white balanced, turned into luma, two chroma and green split, and cut into a
   Laplacian pyramid.
4. Each band goes into an overcomplete 4x4 DCT. The head of that band gives a gain between 0 and 1
   for each coefficient. The band comes back from the shrunk coefficients.
5. The pyramid is put back together, and the colour and white balance undone.

The coarsest level of the pyramid is never touched, so large areas cannot change colour, and a
gain can only take away, never add.

A photo is done in tiles, after mirroring it out all round by as many pixels as the halo. The tiles depend on
how many levels the network has (`Tiling::for_levels`): up to 4 levels, 512 x 512 packed pixels
with a halo of 32; above that, 768 x 768 with a halo that grows 32 pixels a level (96 for the
shipped network's 6), as each level more doubles how far the coarse bands reach. Next to a cut the network does not see what lies beyond it, so the outer pixels of a
tile's inner sides (the halo) do not count; inside the halo, tiles are blended with linear ramps
16 pixels wide. Every tile starts at a multiple of 2 to the levels (64 for 6 levels): the network halves the
image that many times, so the same pixels at another offset come out a little different. The last tile of a row or
column ends at the photo's edge and may be shorter. Tiled, the result is within a few DN of one
tile for the whole photo (on real photos at ISO 51200 and 102400, at most 1.4 and 6.4 DN against
a near exact tiling; before the halo and the grid, 35 and 82 DN; the 6 level network with its
tiles: 2.3 DN at ISO 102400, mean 0.05). The mirror was 32 pixels for every network at first;
with 6 levels that moved the outer 64 pixels of a photo by up to 25 DN (lab critic 3), and as
wide as the halo by at most 6.7 DN. The lab's `denoise_full` in `infer.py` cuts the same tiles;
against it, deno is within 4.1 DN (mean 0.27) on a whole photo at ISO 102400, edges included.

## BGPP

BGPP is the same up to the U-Net. Then:

1. A pilot head (a 1x1 convolution on the finest features) makes a rough clean photo: the photo
   plus the head times 4 times the noise there, `sqrt(a * blur(x) + b)`, with `x` blurred by the
   same 5 tap blur as the pyramid.
2. The pilot gets the same white balance, colour and pyramid as the photo.
3. In each band, every 4x4 window of the photo and of the pilot goes into the DCT. The noise
   power `v` of a coefficient is the mean of (photo - pilot) squared over the `win` by `win`
   windows around it (those that exist). The gain is the Wiener gain `p^2 / (p^2 + v)`, moved by
   the logit the head of that band gives, so still between 0 and 1.

Its heads start at zero, so an untrained BGPP all but gives back the photo (the Wiener gains stop
just short of 1).

A BGPP weights file may also say `"noise": "model"`. Then `v` does not come from the pilot but
from the noise model: the variance `(a * blur(x) + b) * wb^2` of each channel, carried through
the colour transform (its weights squared), averaged over squares of 2 to the k for band k and
over each 4x4 window, times `noise_gain[k][j]`, the power of DCT coefficient j of band k for unit
noise. That tensor (levels by 16) is then in the file too. Without the key, nothing changes. The
lab's `bgpp6_known` exports such a file; `known_noise_matches_pytorch` checks it (largest
difference 0.065 DN at a corner, 0.003 DN 16 pixels in, mean 0.0006 DN).

Such a file may also hold `mix_w` (levels by 16, the lab's `mix=True`). Then `v` still comes from
the model, and each gain's logit also gets `mix_w[k][j] * log((v_seen + 1e-6) / (v_model + 1e-6))`,
where `v_seen` is the noise power seen against the pilot as without the key. Without `mix_w`
nothing changes. `mix_matches_pytorch` checks it on the known test net with seeded `mix_w` in
-0.5..0.5 (not trained; the term moves its output by 39 DN on average): largest difference
0.14 DN, mean 0.004 DN.

On the card the coefficients of one band at a time go to a buffer for the photo and one for the
pilot, and `v` is a sum along the rows and then down the columns, so no more than three such
buffers are ever held.

## Use

```rust
let denoiser = deno_denoise::Denoiser::with_default_weights(&gpu)?;
let noise = deno_denoise::Noise { a, b };
// packed: 4 * width * height values, channel after channel.
let clean = denoiser.denoise_packed(&gpu, &packed, width, height, noise, balance)?;
```

- `a`, `b`: the noise of each channel R, G1, G2, B, as variance `a * x + b` in DN.
- `balance`: the white balance multiplier of each channel, green 1: `[r, 1, 1, b]`.

## Weights

`weights/denoise.weights` is built into the crate. It is the BGPP network the lab calls
`bgppw_v1` (4 levels, wide: 48, 96, 160, 224 channels, 2.55M numbers, lab job 007-bgppw-v1);
before it `bgpp6_v1` (6 levels, 32 to 128 channels) and `bgpp_init_v1` (4 levels). To use a newly trained network, export it with the lab's
`export_weights.py NAME OUT_DIR shipped`, copy `shipped.weights` over `weights/denoise.weights` and
`shipped_reference.bin` over `tests/data/shipped_reference.bin` (the test that checks the shipped
network against PyTorch). `tests/data/bgp.weights` is the first BGP network, kept only to test the
BGP path. A new weights file also makes the denoise cache in the library made again, because the
cache is keyed by the weights' hash. The header says which model it is (`"model"`:
`"bgp"` or `"bgpp"`, and for BGPP `"win"`), and gives the levels and the widths of the U-Net, so
a BGPP file or other sizes need no code change. The file is read strictly: a missing tensor, a wrong
shape, a short file or a value that is not a number is an error that says what is wrong.

The trained network has very large values inside it (up to about 100000), so it has to run in
f32. f16 would overflow.

## Speed and memory

On an RTX 3090 a 24 megapixel photo (3000 x 2000 packed) takes about 1.9 s with the shipped wide
4 level network in tiles of 512, peaking at 1301 MiB of card memory (tiles of 768: 1.5 s,
2383 MiB), measured while a training job used the card. The 6 level network took about 1.6 s
in tiles of 768 (1.15 s for the earlier 4 level one in tiles of 512), measured
while another program was training on the same card. The whole process peaks at about 2.1 GB of
card memory with 6 levels (2065 MiB for `examples/tile_check.rs` on a whole photo, as nvidia-smi
showed it, driver included; tiles of 1024 would take 1.4 s and 2.6 GB; 4 levels in tiles of 512
took 1045 MiB). The rest is the photo itself (the input, the result and the blend weights) and
one tile's buffers.

To time it:

```bash
cargo test --release -p deno-denoise -- --ignored --nocapture
```

## Tests

- `matches_pytorch`: a made up noisy image (not a photo) and what PyTorch made of it, written by
  the lab's `export_weights.py`. Largest difference about 0.01 DN.
- `tiles_as_the_lab_does`: the same for a larger made up image in tiles of 128 with a halo of 16,
  written by the lab's `export_tiled_reference.py` from the same weights file. Largest difference
  about 0.002 DN.
- `bgpp_matches_pytorch` and `bgpp_tiles_as_the_lab_does`: the same for BGPP, from
  `tests/data/bgpp.weights`, written with the references by the lab's `export_bgpp_reference.py`
  (a briefly trained network with noise added to its heads, as trained heads are not yet at
  hand). Largest difference about 0.008 DN whole and 0.002 DN tiled. Run the tiled one through
  `export_tiled_reference.py` with that weights file.
- `the_shipped_network_matches_pytorch`: the shipped weights, whole, within 0.2 DN (0.11 DN at
  one corner of the 192 x 128 image, where the 6 level network's coarsest band is 3 x 2 pixels;
  mean under 0.001 DN), and within 0.02 DN 8 pixels in (0.0044).
- `tiles_leave_no_seams` and `two_tile_grids_agree`: on a noisy made up image, small tiles with
  the shipped network's own halo (352 for 6 levels) against one tile, and against tiles one step
  of whole levels bigger, agree within 8 DN (about 0.8 and 0.7 DN; the noise is about 250 DN).
- Gains of one change nothing, an untrained BGPP changes next to nothing, and broken weights files
  and bad input are errors.

`examples/tile_check.rs` denoises a crop of a photo with any tiling (and with `DENO_WEIGHTS=FILE`, any weights), for the lab's
`seams_measure.py` and `seams_full.py`.

If the weights change, the reference files in `tests/data` have to be written again from the
new weights file.

## How it plugs in

### Reading

`deno_raw::read_for_denoise` reads a photo as `deno_raw::read` does, and also keeps its `Sensor`
(`crates/deno-raw/src/sensor.rs`):

- `packed`: the photo's part of the sensor in packed Bayer, R, G1, G2, B, in DN with the black
  level taken away (LibRaw's levels, as decoding uses them), not white balanced, not clipped.
- `gains` per channel: what decoding multiplies by (white balance and the scale to 0..1) before
  it clips to 0..1. `Sensor::to_bayer` does that, so `to_bayer(&packed)` is exactly the `Bayer`
  that `read` gives.
- `balance`: the white balance with green 1, `[r, 1, 1, b]`, for the network.
- `noise`: `a` and `b`.

Only photos with red at the top left of the frame can be denoised (the R8 has it); for others,
and for files that do not say their ISO, `read_for_denoise` is an error. `read` is as it was and
keeps nothing more.

### The noise

- `a` comes from the ISO: the R8's table from the lab's `noise_model.json` (`interp_table`, the
  normal read noise mode) is in `crates/deno-raw/src/noise.rs`, followed in log a over log ISO and
  beyond its ends along the line through the last two rows, as `noise_synth.py` does. Other
  cameras get the R8's table too, for want of their own.
- `b` is measured from each file where the camera's masked margin is known
  (`margin` in `crates/deno-raw/src/cameras.rs`; the R8's is rows 96..4119, columns 4..149 of the
  whole sensor): the plain variance of each position in the 2x2 square about its own mean, as in
  the lab's "Per-file b". Elsewhere it is the table's `b`, and `noise.measured` says so.

### Export

`Renderer::render` in deno-export, for a photo with `denoise_enabled`:

1. denoises `packed` at full strength (the network is put on the card the first time),
2. blends: `noisy * (1 - amount) + denoised * amount`, with `denoise_amount`, on the packed DN
   values,
3. scales and clips as decoding does, and goes on as for any photo.

Amount 0 gives the same file as denoise off. A photo read with plain `read` and denoise on is an
error rather than a noisy file.

`Renderer::render_kept` also keeps the full strength result on disk, in
`deno_core::denoised::path_for(library, photo)`: the library's `denoise` folder, named
`<key>.denoised` with the key thumbnails use (path, time and size of the photo), so deleting a
photo deletes it too. Blending comes after, so changing the amount does not run the network
again. The format is in `crates/deno-export/src/cache.rs`: a 100 byte header (`DENOISED`,
version, size, SHA-256 of the weights file, the noise and white balance) and then the values as
f16, 48 MB for a 24 megapixel photo. The folder is kept under 20 GB: the results used longest ago go first. A file whose header does not match is made again, so new
weights replace old results.

### From the command line

```bash
deno-cli export photo.CR3 out.jpg --denoise 0.75 [--library ~/deno]
```

For the lab, `deno-cli denoised-bayer photo.CR3 out.npy` (not in the usage) writes the full
strength result as a NumPy file, float32 shaped (4, height, width): R, G1, G2, B in DN, black
taken away, unclipped, the same layout as the lab's packed arrays. It prints the `a`, `b` and
white balance it used.

### Speed

A 24 megapixel R8 photo at ISO 800, on an RTX 3090 while a training job used the card: read
0.26 s, render 0.41 s without denoise, 1.6 to 1.8 s with it, and 0.5 s when the denoised result
is already kept. The JPEG takes 0.45 s more. (That was the 4 level network.)

With the 6 level network, the whole `deno-cli export` of a 24 megapixel R8 photo at ISO 102400
(process start, card set up, read, denoise, render, JPEG), while a training job used the card:
3.1 to 3.4 s at denoise 1, 2.0 s at another amount once the denoised result is kept in the
library, and 3.6 s with denoise off (the JPEG of the noisy photo is three times slower to
encode).
