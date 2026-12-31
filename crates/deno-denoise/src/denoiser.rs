use deno_gpu::{Gpu, Kernel, Pass};
use wgpu::Buffer;

use crate::Error;
use crate::tiling::{Span, Tiling};
use crate::weights::{GAINS, INPUTS, Model, Weights};

/// The sensor's noise: its variance is `a * x + b` for a value `x`, per channel R, G1, G2, B.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Noise {
    pub a: [f32; 4],
    pub b: [f32; 4],
}

/// The network, on the card.
pub struct Denoiser {
    layers: [Kernel; 4],
    pyramid: [Kernel; 4],
    tile: [Kernel; 3],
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
    pad: [u32; 2],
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
    pad: u32,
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
}

/// The buffers and passes for one size of tile.
struct Network {
    width: u32,
    height: u32,
    inputs: Buffer,
    colour: Buffer,
    passes: Vec<Planned>,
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
        if let Model::Bgpp { win } = weights.model {
            return Err(Error::Weights(format!(
                "\"bgpp\" (win {win}) cannot run on the card yet"
            )));
        }
        let layers = ["conv3", "pointwise", "upsample", "pool"];
        let steps = ["down", "band", "coefficients", "rebuild"];
        Ok(Self {
            layers: gpu.kernels(include_str!("layers.wgsl"), layers)?,
            pyramid: gpu.kernels(include_str!("pyramid.wgsl"), steps)?,
            tile: gpu.kernels(include_str!("tile.wgsl"), ["prepare", "blend", "divide"])?,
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
        self.denoise_with(gpu, photo, noise, balance, Tiling::default())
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
        let rows = tiling.spans(height + 2 * tiling.border);
        let columns = tiling.spans(width + 2 * tiling.border);
        // Whole levels, and the coarsest band at least 4 pixels for its DCT.
        let whole = 1 << self.weights.levels;
        let size = |length: usize| length.max(2 * whole).next_multiple_of(whole) as u32;
        let base = TileSettings {
            size: [size(columns[0].length), size(rows[0].length)],
            photo: [width as u32, height as u32],
            border: tiling.border as u32,
            overlap: tiling.overlap as u32,
            a: noise.a,
            b: noise.b,
            balance,
            ..Default::default()
        };
        Ok(gpu.checked(|| {
            let source = gpu.upload("noisy", photo.values);
            let total = gpu.numbers("denoised", width * height * 4);
            let weight = gpu.numbers("tile weights", width * height);
            let network = self.network(gpu, base.size[0], base.size[1]);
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
                buffers: vec![
                    (0, gpu.uniform("photo", &base)),
                    (4, total.clone()),
                    (5, weight),
                ],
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
        };
        Pass {
            kernel,
            buffers: planned.buffers.clone(),
            width: planned.width,
            height: planned.height,
        }
    }

    /// Buffers and passes for tiles of `width` by `height`, whole levels.
    fn network(&self, gpu: &Gpu, width: u32, height: u32) -> Network {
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
        let colour: Vec<_> = (0..=levels).map(|k| make("colour", 4, k)).collect();
        let gains = make("gains", GAINS, 0);
        let windows = gpu.numbers("windows", 64 * (width as usize + 3) * (height as usize + 3));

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

        // The pyramid of the colour image.
        let level = |k: usize| {
            let (w, h) = at(k);
            gpu.uniform(
                "level",
                &LevelSettings {
                    width: w,
                    height: h,
                    pad: [0; 2],
                },
            )
        };
        let step = |kind, k: usize, buffers: Vec<(u32, &Buffer)>, size: (u32, u32)| Planned {
            kernel: Which::Step(kind),
            buffers: std::iter::once((0, level(k)))
                .chain(buffers.into_iter().map(|(n, b)| (n, b.clone())))
                .collect(),
            width: size.0,
            height: size.1 * 4,
        };
        for k in 0..levels {
            passes.push(step(
                Step::Down,
                k + 1,
                vec![(1, &colour[k]), (3, &colour[k + 1])],
                at(k + 1),
            ));
        }
        for k in 0..levels {
            passes.push(step(
                Step::Band,
                k,
                vec![(2, &colour[k + 1]), (3, &colour[k])],
                at(k),
            ));
        }
        // Each band shrunk, coarsest first, and added back.
        for k in (0..levels).rev() {
            let head = LayerSettings {
                first_inputs: weights.head_width(k) as u32,
                outputs: GAINS as u32,
                activation: SIGMOID,
                ..Default::default()
            };
            layer(
                &mut passes,
                (Layer::Pointwise, &gains),
                k,
                (features[k], None),
                &format!("heads.{k}"),
                head,
            );
            let (w, h) = at(k);
            passes.push(step(
                Step::Coefficients,
                k,
                vec![(1, &colour[k]), (2, &gains), (3, &windows)],
                (w + 3, h + 3),
            ));
            passes.push(step(
                Step::Rebuild,
                k,
                vec![(1, &windows), (2, &colour[k + 1]), (3, &colour[k])],
                (w, h),
            ));
        }
        Network {
            width,
            height,
            inputs,
            colour: colour[0].clone(),
            passes,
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
    if tiling.overlap == 0 || tiling.tile <= 2 * tiling.overlap {
        return bad("tiles must be more than twice their overlap");
    }
    Ok(())
}
