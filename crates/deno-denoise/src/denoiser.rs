use deno_gpu::{Gpu, Kernel, Pass};
use wgpu::Buffer;

use crate::Error;
use crate::tiling::{Span, Tiling};
use crate::weights::{GAINS, INPUTS, Model, PILOT, Weights};

/// The sensor's noise: its variance is `a * x + b` for a value `x`, per channel R, G1, G2, B.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Noise {
    pub a: [f32; 4],
    pub b: [f32; 4],
}

/// The network, on the card.
pub struct Denoiser {
    layers: [Kernel; 4],
    pyramid: [Kernel; 9],
    tile: [Kernel; 5],
    weights: Weights,
    values: Buffer,
}

/// Mirrors `Layer` in layers.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct LayerSettings {
    width: u32,
    height: u32,
    first_inputs: u32,
    second_inputs: u32,
    outputs: u32,
    weights: u32,
    bias: u32,
    activation: u32,
    slope: f32,
    pad: [u32; 3],
}

/// Mirrors `Level` in pyramid.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LevelSettings {
    width: u32,
    height: u32,
    win: u32,
    pad: u32,
    /// For noise from the model, as `Weights::noise_gain` for this band.
    gain: [f32; 16],
    /// For the mix, as `Weights::mix` for this band.
    mix: [f32; 16],
}

/// Mirrors `Tile` in tile.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct TileSettings {
    size: [u32; 2],
    span: [u32; 2],
    start: [u32; 2],
    photo: [u32; 2],
    border: u32,
    edges: u32,
    overlap: u32,
    halo: u32,
    a: [f32; 4],
    b: [f32; 4],
    balance: [f32; 4],
}

#[derive(Clone, Copy)]
enum Layer {
    Conv3,
    Pointwise,
    Upsample,
    Pool,
}

#[derive(Clone, Copy)]
enum Step {
    Down,
    Band,
    Coefficients,
    Rebuild,
    Pair,
    Across,
    Wiener,
    Known,
    Mixed,
}

const LEAKY: u32 = 1;
const SIGMOID: u32 = 2;
/// Output channels a thread makes at once: `OUTS` in layers.wgsl.
const OUTS: u32 = 16;

/// One pass of the network, before it is given its kernel.
struct Planned {
    kernel: Which,
    buffers: Vec<(u32, Buffer)>,
    width: u32,
    height: u32,
}

#[derive(Clone, Copy)]
enum Which {
    Layer(Layer),
    Step(Step),
    Pilot,
    Variance,
}

/// The buffers and passes for one size of tile.
struct Network {
    width: u32,
    height: u32,
    inputs: Buffer,
    colour: Buffer,
    passes: Vec<Planned>,
}

/// BGPP's buffers for one size of tile, on top of BGP's.
struct Wiener {
    /// Side of the window that measures the noise against the pilot.
    win: u32,
    /// The pilot's colour image, cut into bands as the photo's is.
    colour: Vec<Buffer>,
    /// The coefficients of the pilot's band, one band at a time.
    coefficients: Buffer,
    /// Where the noise power comes from.
    power: Power,
}

/// The noise power of the Wiener gains.
enum Power {
    /// Seen against the pilot: the squared differences from it summed along rows of windows.
    Pilot { sums: Buffer },
    /// From the noise model: the variance of the colour image at each level.
    Model { variance: Vec<Buffer> },
    /// From the noise model, with the logit nudged by how much more noise the pilot sees.
    Mixed { sums: Buffer, variance: Vec<Buffer> },
}

impl Power {
    /// The variance of the colour image at each level, when the model gives the noise.
    fn variance(&self) -> Option<&[Buffer]> {
        match self {
            Power::Pilot { .. } => None,
            Power::Model { variance } | Power::Mixed { variance, .. } => Some(variance),
        }
    }
}

/// A photo in packed Bayer: four channels R, G1, G2, B one after the other, `width` by
/// `height` each, row by row.
#[derive(Clone, Copy, Debug)]
pub struct Packed<'a> {
    pub values: &'a [f32],
    pub width: usize,
    pub height: usize,
}

impl Denoiser {
    /// Reads the weights and puts them on the card, once.
    pub fn new(gpu: &Gpu, weights: &[u8]) -> Result<Self, Error> {
        let weights = Weights::parse(weights)?;
        let layers = ["conv3", "pointwise", "upsample", "pool"];
        let steps = [
            "down",
            "band",
            "coefficients",
            "rebuild",
            "pair",
            "across",
            "wiener",
            "known",
            "mixed",
        ];
        Ok(Self {
            layers: gpu.kernels(include_str!("layers.wgsl"), layers)?,
            pyramid: gpu.kernels(include_str!("pyramid.wgsl"), steps)?,
            tile: gpu.kernels(
                include_str!("tile.wgsl"),
                ["prepare", "blend", "divide", "pilot", "variance_of"],
            )?,
            values: gpu.checked(|| gpu.upload("denoise weights", &weights.values))?,
            weights,
        })
    }

    /// With the weights that ship with deno.
    pub fn with_default_weights(gpu: &Gpu) -> Result<Self, Error> {
        Self::new(gpu, crate::DEFAULT_WEIGHTS)
    }

    /// Denoises a whole photo, tile by tile. `packed` is four channels R, G1, G2, B one after
    /// the other, `width` by `height` each, in sensor values less black, unclipped. `balance`
    /// is the white balance multiplier of each channel. The result is laid out the same.
    pub fn denoise_packed(
        &self,
        gpu: &Gpu,
        packed: &[f32],
        width: usize,
        height: usize,
        noise: Noise,
        balance: [f32; 4],
    ) -> Result<Vec<f32>, Error> {
        let photo = Packed {
            values: packed,
            width,
            height,
        };
        self.denoise_with(gpu, photo, noise, balance, self.tiling())
    }

    /// The tiles `denoise_packed` cuts for this network: the halo grows with its levels.
    pub fn tiling(&self) -> Tiling {
        Tiling::for_levels(self.levels())
    }

    /// How many times the network halves the image.
    pub fn levels(&self) -> usize {
        self.weights.levels
    }

    /// As `denoise_packed`, with other tiles.
    pub fn denoise_with(
        &self,
        gpu: &Gpu,
        photo: Packed,
        noise: Noise,
        balance: [f32; 4],
        tiling: Tiling,
    ) -> Result<Vec<f32>, Error> {
        check(&photo, noise, balance, tiling)?;
        if tiling.step(1 << self.weights.levels) == 0 {
            return Err(Error::Input(format!(
                "tiles of {} are too small for this network's {} levels",
                tiling.tile, self.weights.levels
            )));
        }
        let total = self.run(gpu, &photo, noise, balance, tiling)?;
        Ok(gpu.read(&total)?)
    }

    fn run(
        &self,
        gpu: &Gpu,
        photo: &Packed,
        noise: Noise,
        balance: [f32; 4],
        tiling: Tiling,
    ) -> Result<Buffer, Error> {
        let (width, height) = (photo.width, photo.height);
        // Whole levels, and the coarsest band at least 4 pixels for its DCT.
        let whole = 1 << self.weights.levels;
        let rows = tiling.spans(height + 2 * tiling.border, whole);
        let columns = tiling.spans(width + 2 * tiling.border, whole);
        let size = |length: usize| length.max(2 * whole).next_multiple_of(whole) as u32;
        let base = TileSettings {
            size: [size(columns[0].length), size(rows[0].length)],
            photo: [width as u32, height as u32],
            border: tiling.border as u32,
            overlap: tiling.overlap as u32,
            halo: tiling.halo as u32,
            a: noise.a,
            b: noise.b,
            balance,
            ..Default::default()
        };
        Ok(gpu.checked(|| {
            let source = gpu.upload("noisy", photo.values);
            let total = gpu.numbers("denoised", width * height * 4);
            let weight = gpu.numbers("tile weights", width * height);
            let photo_settings = gpu.uniform("photo", &base);
            let network = self.network(gpu, base.size[0], base.size[1], &photo_settings);
            for row in &rows {
                for column in &columns {
                    let settings = TileSettings {
                        span: [column.length as u32, row.length as u32],
                        start: [column.start as u32, row.start as u32],
                        edges: edges(*column, *row),
                        ..base
                    };
                    let settings = gpu.uniform("tile", &settings);
                    let open = Pass {
                        kernel: &self.tile[0],
                        buffers: vec![
                            (0, settings.clone()),
                            (1, source.clone()),
                            (2, network.inputs.clone()),
                            (3, network.colour.clone()),
                        ],
                        width: network.width,
                        height: network.height,
                    };
                    let close = Pass {
                        kernel: &self.tile[1],
                        buffers: vec![
                            (0, settings),
                            (3, network.colour.clone()),
                            (4, total.clone()),
                            (5, weight.clone()),
                        ],
                        width: column.length as u32,
                        height: row.length as u32,
                    };
                    let mut passes = vec![open];
                    passes.extend(network.passes.iter().map(|planned| self.pass(planned)));
                    passes.push(close);
                    gpu.run(&passes);
                }
            }
            gpu.run(&[Pass {
                kernel: &self.tile[2],
                buffers: vec![(0, photo_settings), (4, total.clone()), (5, weight)],
                width: width as u32,
                height: height as u32,
            }]);
            total
        })?)
    }

    fn pass(&self, planned: &Planned) -> Pass<'_> {
        let kernel = match planned.kernel {
            Which::Layer(layer) => &self.layers[layer as usize],
            Which::Step(step) => &self.pyramid[step as usize],
            Which::Pilot => &self.tile[3],
            Which::Variance => &self.tile[4],
        };
        Pass {
            kernel,
            buffers: planned.buffers.clone(),
            width: planned.width,
            height: planned.height,
        }
    }

    /// Buffers and passes for tiles of `width` by `height`, whole levels.
    fn network(&self, gpu: &Gpu, width: u32, height: u32, tile: &Buffer) -> Network {
        let weights = &self.weights;
        let widths = &weights.widths;
        let steps = widths.len();
        let levels = weights.levels;
        let make = |label: &str, channels: usize, scale: usize| {
            let pixels = (width >> scale) as usize * (height >> scale) as usize;
            gpu.numbers(label, channels * pixels)
        };
        let inputs = make("network input", INPUTS, 0);
        let middle: Vec<_> = (0..steps).map(|s| make("middle", widths[s], s)).collect();
        let encoded: Vec<_> = (0..steps).map(|s| make("encoded", widths[s], s)).collect();
        let pooled: Vec<_> = (1..steps)
            .map(|s| make("pooled", widths[s - 1], s))
            .collect();
        let upsampled: Vec<_> = (1..steps)
            .map(|s| make("upsampled", widths[s - 1], s - 1))
            .collect();
        let decoded: Vec<_> = (1..steps)
            .map(|s| make("decoded", widths[s - 1], s - 1))
            .collect();
        let coarsest = widths[steps - 1];
        let extra: Vec<_> = (steps..levels)
            .map(|k| make("pooled features", coarsest, k))
            .collect();
        let mut passes = Vec::new();
        let at = |scale: usize| (width >> scale, height >> scale);
        let layer = |passes: &mut Vec<Planned>,
                     kind,
                     scale,
                     inputs: (&Buffer, Option<&Buffer>),
                     name: &str,
                     settings| {
            passes.push(self.layer(gpu, kind, at(scale), inputs, name, settings));
        };
        let conv = |inputs: [usize; 2], outputs: usize| LayerSettings {
            first_inputs: inputs[0] as u32,
            second_inputs: inputs[1] as u32,
            outputs: outputs as u32,
            activation: LEAKY,
            ..Default::default()
        };
        // Encoder: two convolutions at each scale, then down to the next.
        let mut from = (&inputs, INPUTS);
        for s in 0..steps {
            let w = widths[s];
            let name = format!("unet.enc.{s}");
            let settings = conv([from.1, 0], w);
            layer(
                &mut passes,
                (Layer::Conv3, &middle[s]),
                s,
                (from.0, None),
                &format!("{name}.0"),
                settings,
            );
            layer(
                &mut passes,
                (Layer::Conv3, &encoded[s]),
                s,
                (&middle[s], None),
                &format!("{name}.2"),
                conv([w, 0], w),
            );
            if s + 1 < steps {
                let settings = LayerSettings {
                    outputs: w as u32,
                    ..Default::default()
                };
                layer(
                    &mut passes,
                    (Layer::Pool, &pooled[s]),
                    s + 1,
                    (&encoded[s], None),
                    "",
                    settings,
                );
                from = (&pooled[s], w);
            }
        }
        // Decoder: up a scale, joined with the encoder's features there.
        let mut from = &encoded[steps - 1];
        for (n, s) in (0..steps - 1).rev().enumerate() {
            let w = widths[s];
            let up = LayerSettings {
                first_inputs: widths[s + 1] as u32,
                outputs: w as u32,
                ..Default::default()
            };
            layer(
                &mut passes,
                (Layer::Upsample, &upsampled[s]),
                s,
                (from, None),
                &format!("unet.upc.{n}"),
                up,
            );
            let name = format!("unet.dec.{n}");
            layer(
                &mut passes,
                (Layer::Conv3, &middle[s]),
                s,
                (&upsampled[s], Some(&encoded[s])),
                &format!("{name}.0"),
                conv([w, w], w),
            );
            layer(
                &mut passes,
                (Layer::Conv3, &decoded[s]),
                s,
                (&middle[s], None),
                &format!("{name}.2"),
                conv([w, 0], w),
            );
            from = &decoded[s];
        }
        // Features for each band, finest first; past the U-Net, the coarsest pooled again.
        let mut features: Vec<&Buffer> = decoded.iter().collect();
        features.push(&encoded[steps - 1]);
        for (n, k) in (steps..levels).enumerate() {
            let settings = LayerSettings {
                outputs: coarsest as u32,
                ..Default::default()
            };
            layer(
                &mut passes,
                (Layer::Pool, &extra[n]),
                k,
                (features[k - 1], None),
                "",
                settings,
            );
            features.push(&extra[n]);
        }
        let colour = self.pyramid(gpu, (width, height), &features, tile, &mut passes);
        Network {
            width,
            height,
            inputs,
            colour,
            passes,
        }
    }

    /// The passes after the U-Net, given its `features` for each band: the colour image cut
    /// into bands, each shrunk and added back. Gives the buffer that ends up with the result.
    fn pyramid(
        &self,
        gpu: &Gpu,
        (width, height): (u32, u32),
        features: &[&Buffer],
        tile: &Buffer,
        passes: &mut Vec<Planned>,
    ) -> Buffer {
        let levels = self.weights.levels;
        let at = |scale: usize| (width >> scale, height >> scale);
        let make = |label: &str, channels: usize, scale: usize| {
            let (w, h) = at(scale);
            gpu.numbers(label, channels * w as usize * h as usize)
        };
        let colour: Vec<_> = (0..=levels).map(|k| make("colour", 4, k)).collect();
        let gains = make("gains", GAINS, 0);
        let windows = (width as usize + 3) * (height as usize + 3);
        let coefficients = gpu.numbers("windows", GAINS * windows);
        let wiener = match self.weights.model {
            Model::Bgp => None,
            Model::Bgpp { win } => Some(Wiener {
                win: win as u32,
                colour: (0..=levels).map(|k| make("pilot", PILOT, k)).collect(),
                coefficients: gpu.numbers("pilot windows", GAINS * windows),
                power: {
                    let sums = || gpu.numbers("noise sums", GAINS * windows);
                    let variance = || (0..levels).map(|k| make("variance", 4, k)).collect();
                    match (&self.weights.noise_gain, &self.weights.mix) {
                        (None, _) => Power::Pilot { sums: sums() },
                        (Some(_), None) => Power::Model {
                            variance: variance(),
                        },
                        (Some(_), Some(_)) => Power::Mixed {
                            sums: sums(),
                            variance: variance(),
                        },
                    }
                },
            }),
        };
        let win = wiener.as_ref().map_or(0, |wiener| wiener.win);
        let level = |k: usize| {
            let (w, h) = at(k);
            let gain = match &self.weights.noise_gain {
                Some(gains) if k < gains.len() => gains[k],
                _ => [0.0; 16],
            };
            let mix = match &self.weights.mix {
                Some(mix) if k < mix.len() => mix[k],
                _ => [0.0; 16],
            };
            gpu.uniform(
                "level",
                &LevelSettings {
                    width: w,
                    height: h,
                    win,
                    pad: 0,
                    gain,
                    mix,
                },
            )
        };
        // `rows` counts every channel the pass covers.
        let step = |kind, k: usize, buffers: Vec<(u32, &Buffer)>, (columns, rows)| Planned {
            kernel: Which::Step(kind),
            buffers: std::iter::once((0, level(k)))
                .chain(buffers.into_iter().map(|(n, b)| (n, b.clone())))
                .collect(),
            width: columns,
            height: rows,
        };
        if let Some(wiener) = &wiener {
            let settings = LayerSettings {
                first_inputs: self.weights.widths[0] as u32,
                outputs: PILOT as u32,
                ..Default::default()
            };
            passes.push(self.layer(
                gpu,
                (Layer::Pointwise, &gains),
                (width, height),
                (features[0], None),
                "pilot_head",
                settings,
            ));
            passes.push(Planned {
                kernel: Which::Pilot,
                buffers: vec![
                    (0, tile.clone()),
                    (3, colour[0].clone()),
                    (6, gains.clone()),
                    (7, wiener.colour[0].clone()),
                ],
                width,
                height,
            });
            if let Some(variance) = wiener.power.variance() {
                self.variance(gpu, (width, height), tile, &colour[0], variance, passes);
            }
        }
        // The pyramid of the colour image, and of the pilot's.
        let images = std::iter::once(&colour).chain(wiener.as_ref().map(|w| &w.colour));
        for image in images {
            for k in 0..levels {
                let (w, h) = at(k + 1);
                let buffers = vec![(1, &image[k]), (3, &image[k + 1])];
                passes.push(step(Step::Down, k + 1, buffers, (w, h * 4)));
            }
            for k in 0..levels {
                let (w, h) = at(k);
                let buffers = vec![(2, &image[k + 1]), (3, &image[k])];
                passes.push(step(Step::Band, k, buffers, (w, h * 4)));
            }
        }
        // Each band shrunk, coarsest first, and added back.
        for k in (0..levels).rev() {
            let head = LayerSettings {
                first_inputs: self.weights.head_width(k) as u32,
                outputs: GAINS as u32,
                // BGPP's heads give logits to add to the Wiener gains.
                activation: if wiener.is_some() { 0 } else { SIGMOID },
                ..Default::default()
            };
            let name = format!("heads.{k}");
            let (w, h) = at(k);
            let features = (features[k], None);
            passes.push(self.layer(
                gpu,
                (Layer::Pointwise, &gains),
                (w, h),
                features,
                &name,
                head,
            ));
            let (columns, rows) = (w + 3, h + 3);
            match &wiener {
                None => passes.push(step(
                    Step::Coefficients,
                    k,
                    vec![(1, &colour[k]), (2, &gains), (3, &coefficients)],
                    (columns, rows * 4),
                )),
                Some(wiener) => {
                    let pilot = &wiener.coefficients;
                    passes.push(step(
                        Step::Pair,
                        k,
                        vec![
                            (1, &colour[k]),
                            (2, &wiener.colour[k]),
                            (3, &coefficients),
                            (4, pilot),
                        ],
                        (columns, rows * 4),
                    ));
                    let all = (columns, rows * GAINS as u32);
                    match &wiener.power {
                        Power::Pilot { sums } => {
                            let across = vec![(1, &coefficients), (2, pilot), (3, sums)];
                            passes.push(step(Step::Across, k, across, all));
                            let shrink =
                                vec![(1, sums), (2, pilot), (3, &coefficients), (5, &gains)];
                            passes.push(step(Step::Wiener, k, shrink, all));
                        }
                        Power::Model { variance } => {
                            let shrink = vec![
                                (2, pilot),
                                (3, &coefficients),
                                (5, &gains),
                                (6, &variance[k]),
                            ];
                            passes.push(step(Step::Known, k, shrink, all));
                        }
                        Power::Mixed { sums, variance } => {
                            let across = vec![(1, &coefficients), (2, pilot), (3, sums)];
                            passes.push(step(Step::Across, k, across, all));
                            let shrink = vec![
                                (1, sums),
                                (2, pilot),
                                (3, &coefficients),
                                (5, &gains),
                                (6, &variance[k]),
                            ];
                            passes.push(step(Step::Mixed, k, shrink, all));
                        }
                    }
                }
            }
            passes.push(step(
                Step::Rebuild,
                k,
                vec![(1, &coefficients), (2, &colour[k + 1]), (3, &colour[k])],
                (w, h * 4),
            ));
        }
        colour[0].clone()
    }

    /// For noise from the model: the variance of the colour image `colour`, before the pyramid
    /// cuts it into bands, to `variance[0]`, and averaged over squares of 2 to the k for each
    /// coarser level k.
    fn variance(
        &self,
        gpu: &Gpu,
        (width, height): (u32, u32),
        tile: &Buffer,
        colour: &Buffer,
        variance: &[Buffer],
        passes: &mut Vec<Planned>,
    ) {
        passes.push(Planned {
            kernel: Which::Variance,
            buffers: vec![
                (0, tile.clone()),
                (3, colour.clone()),
                (8, variance[0].clone()),
            ],
            width,
            height,
        });
        let settings = LayerSettings {
            outputs: 4,
            ..Default::default()
        };
        for k in 1..variance.len() {
            passes.push(self.layer(
                gpu,
                (Layer::Pool, &variance[k]),
                (width >> k, height >> k),
                (&variance[k - 1], None),
                "",
                settings,
            ));
        }
    }

    /// A layer of the U-Net at `size`, reading `inputs` and writing `result`.
    fn layer(
        &self,
        gpu: &Gpu,
        (kind, result): (Layer, &Buffer),
        (width, height): (u32, u32),
        (first, second): (&Buffer, Option<&Buffer>),
        name: &str,
        settings: LayerSettings,
    ) -> Planned {
        let (weights, bias) = if name.is_empty() {
            (0, 0)
        } else {
            (
                self.weights.offset(&format!("{name}.weight")),
                self.weights.offset(&format!("{name}.bias")),
            )
        };
        let settings = LayerSettings {
            width,
            height,
            weights,
            bias,
            slope: self.weights.slope,
            ..settings
        };
        let groups = settings.outputs.div_ceil(OUTS);
        let (bindings, width, height): (&[u32], _, _) = match kind {
            Layer::Conv3 => (
                &[1, 2, 3],
                width.div_ceil(16) * 8,
                height.div_ceil(16) * groups * 8,
            ),
            Layer::Pointwise => (&[1, 2, 3], width, height * groups),
            Layer::Upsample => (&[1, 2], width, height * groups),
            Layer::Pool => (&[2], width, height),
        };
        let uniform = gpu.uniform("layer", &settings);
        let buffer = |binding: u32| match binding {
            1 => self.values.clone(),
            2 => first.clone(),
            _ => second.unwrap_or(first).clone(),
        };
        Planned {
            kernel: Which::Layer(kind),
            buffers: std::iter::once((0, uniform))
                .chain(bindings.iter().map(|&n| (n, buffer(n))))
                .chain(std::iter::once((4, result.clone())))
                .collect(),
            width,
            height,
        }
    }
}

/// Which edges of the photo with its border a tile touches, as `edges` in tile.wgsl.
fn edges(column: Span, row: Span) -> u32 {
    u32::from(column.first)
        | u32::from(column.last) << 1
        | u32::from(row.first) << 2
        | u32::from(row.last) << 3
}

fn check(photo: &Packed, noise: Noise, balance: [f32; 4], tiling: Tiling) -> Result<(), Error> {
    let bad = |reason: &str| Err(Error::Input(reason.into()));
    let pixels = photo.width.checked_mul(photo.height);
    if photo.width < 2
        || photo.height < 2
        || pixels.and_then(|n| n.checked_mul(4)) != Some(photo.values.len())
    {
        return bad(
            "the photo must be four channels of at least 2 by 2, as many values as its size says",
        );
    }
    if photo.width.max(photo.height) > 1 << 15 {
        return bad("the photo is too large");
    }
    if !noise.a.iter().all(|a| a.is_finite() && *a > 0.0) || !noise.b.iter().all(|b| b.is_finite())
    {
        return bad("the noise must be finite, with a above 0");
    }
    if !balance.iter().all(|gain| gain.is_finite() && *gain > 0.0) {
        return bad("the white balance must be finite and above 0");
    }
    if tiling.overlap == 0 || tiling.tile <= 2 * (tiling.halo + tiling.overlap) {
        return bad("tiles must be more than twice their halo and overlap");
    }
    Ok(())
}
