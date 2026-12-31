# deno-denoise

Takes the noise out of a RAW photo before it is demosaiced, on the graphics card. This is a port of
the lab's BGP network ("bounded gain pyramid") to WGSL compute shaders, and of its variant BGPP
("bounded gain pyramid with a pilot").

It is not used by the app or by export yet. It gets wired in once the model is shown to beat the
other ways of denoising.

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

A photo is done in tiles of 512 x 512 packed pixels that overlap by 48 and are blended with linear
ramps, after mirroring 32 pixels all round the photo. This is the same as `denoise_full` in the
lab's `infer.py`.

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

`weights/bgp.weights` is built into the crate. To use a newly trained network, export it with the
lab's `export_weights.py` and replace the file. The header says which model it is (`"model"`:
`"bgp"` or `"bgpp"`, and for BGPP `"win"`), and gives the levels and the widths of the U-Net, so
a BGPP file or other sizes need no code change. The file is read strictly: a missing tensor, a wrong
shape, a short file or a value that is not a number is an error that says what is wrong.

The trained network has very large values inside it (up to about 100000), so it has to run in
f32. f16 would overflow.

## Speed and memory

On an RTX 3090 a 24 megapixel photo (3000 x 2000 packed) takes about 1.3 s, measured while another
program was training on the same card. The whole process peaks at about 800 MB of card memory, of
which 200 MB is the driver. Most of the rest is the photo itself (the input, the result and the
blend weights) and one tile's buffers.

To time it:

```bash
cargo test --release -p deno-denoise -- --ignored --nocapture
```

## Tests

- `matches_pytorch`: a made up noisy image (not a photo) and what PyTorch made of it, written by
  the lab's `export_weights.py`. Largest difference about 0.01 DN.
- `tiles_as_the_lab_does`: the same for a larger made up image in tiles of 128, written by the
  lab's `export_tiled_reference.py` from the same weights file. Largest difference about 0.003 DN.
- `bgpp_matches_pytorch` and `bgpp_tiles_as_the_lab_does`: the same for BGPP, from
  `tests/data/bgpp.weights`, written with the references by the lab's `export_bgpp_reference.py`
  (a briefly trained network with noise added to its heads, as trained heads are not yet at
  hand). Largest difference about 0.008 DN whole and 0.002 DN tiled. Run the tiled one through
  `export_tiled_reference.py` with that weights file.
- Gains of one change nothing, an untrained BGPP changes next to nothing, tiled and untiled agree, and broken weights files and bad input
  are errors.

If the weights change, the reference files in `tests/data` have to be written again from the
new weights file.

## How it is to plug in

### Sensor values: what decoding has to change

`deno_raw::read` (`crates/deno-raw/src/decode.rs`) gives a `Bayer` whose values are white
balanced, scaled to 0..1 and clipped at 0 and 1, all in one step:

```rust
*out = ((value - black[(y % 2) * 2 + x % 2]) * gain).clamp(0.0, 1.0);
```

The network needs the values before that step. Everything it needs is already at hand there:

- `raw.data.as_f32()` is the whole sensor as rawler read it, in DN.
- `raw.blacklevel.as_bayer_array()` is the black level per position in the 2x2 square.
- `frame` is the part of the sensor that makes the photo.

So the change is to split that loop in two:

1. Make the packed values: `value - black[...]` for each pixel of `frame`, no gain and no clamp,
   put into the four channels by position in the 2x2 square.
2. Denoise them.
3. Then scale by `gain` and clamp to 0..1 as now, and fill `Bayer::values` from that.

Notes for that change:

- The network expects R at (0,0) and B at (1,1). For the R8 the frame starts on even rows and
  columns, so this holds. For a sensor with another phase, move the frame by a pixel or reorder
  the channels.
- The white balance for the network is `raw.wb_coeffs` divided by its green, `[r, 1, 1, b]`. This
  is not the same as `gains` in `decode`, which also holds the scale to 0..1.
- The highlight clip (white level, and `brightest`) stays after denoising, as now.
- Denoising needs the card, so `read` needs a `&Gpu` and a `Denoiser`, or the steps above move out
  of `read` into the caller that already has the card (export and the app).

### The noise: a and b

- `a` (shot noise, DN per electron) comes from the ISO. The lab's table is
  `lab/data/noise_model.json` (`per_iso` and `interp_table`, interpolated in log a over log ISO).
  It is for the Canon EOS R8. It is small enough to copy into deno as a table.
- `b` (read noise) should be measured from each file, because the R8 has more than one read noise
  mode and they come and go between shots. The method is in `lab/data/noise_report.md` ("Per-file
  b"): take the masked optical black margin at the left of the sensor, rows 96..4119 and columns
  4..149 of the whole sensor, split it by position in the 2x2 square, and take the plain variance
  of each part about its own mean. Do not take out rows.

### Can rawler give the masked margin?

Yes, the values are there: for the R8, `raw.data` is the whole sensor, 6188 x 4120, including the
masked margins (the light part starts at column 154, row 96). So `b` can be measured straight from
`raw.data` with the rows and columns above, after the same black level.

rawler does not say where the margins are, though. `RawImage::blackareas` exists but is empty for
CR3 files: rawler reads the margins from the file and then leaves them out on purpose, as they are
sometimes wrong (see `decoders/cr3.rs`). So the margin has to be given per camera, like `active` in
`crates/deno-raw/src/cameras.rs`, which already knows the R8.
