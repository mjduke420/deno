//! Develops photos: every slider, on the graphics card.
//!
//! A port of the Python version's `core/develop_engine.py`, held to it by
//! `tests/against_python.rs`. One implementation renders both preview and export, so the two
//! can't drift apart. Works in linear ProPhoto, which is wide enough that a red rose is not
//! clipped before its first adjustment; sRGB only happens at the very end.

mod color;
mod curves;
mod detail;
mod grading;
mod lens;
mod profile;
mod screen;

use deno_core::settings::{LensSettings, LookSettings, ToneSettings};
use deno_gpu::{Error, Gpu, Kernel, Pass};
use wgpu::Buffer;

pub use curves::point_curve;
use detail::{Noise, Sharpen};
use lens::Corrector;
pub use lens::Lens;
use profile::PROFILE;
use screen::Screen;
pub use screen::{Counting, Tones};

/// Long edge of the reduced copy that neighbourhood steps work on.
const ANALYSIS_SIZE: f64 = 768.0;
// Radii as fractions of the photo's long edge.
const REGION_RADIUS: f64 = 0.025;
const CLARITY_RADIUS: f64 = 0.02;
const TEXTURE_RADIUS: f64 = 0.0012; // about 7 pixels at 24 megapixels
const TEXTURE_STRENGTH: f64 = 0.7;

/// Pixels on the card, three numbers each, row by row.
#[derive(Clone)]
pub struct Photo {
    pub width: u32,
    pub height: u32,
    /// Size compared with the photo as taken: 1 is full size. For what is measured in pixels.
    pub scale: f64,
    pub pixels: Buffer,
}

/// Where to stop, for comparing one part of the engine at a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    ColorNoise,
    Profile,
    Clarity,
    Texture,
    Curves,
    Color,
    Finished,
}

pub struct Engine {
    open: Kernel,
    apply_curves: Kernel,
    finish: Kernel,
    finish_with_color: Kernel,
    reduce: Kernel,
    blur: Kernel,
    follow: Kernel,
    move_regions: Kernel,
    local_contrast: Kernel,
    camera: Buffer,
    clean_colors: [Kernel; 4],
    sharpen: [Kernel; 3],
    lens: Corrector,
    screen: Screen,
}

/// Mirrors `Settings` in tone.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Settings {
    size: [u32; 2],
    shadow_tint: f32,
    unused: f32,
    opening: [[f32; 4]; 3],
    to_srgb: [[f32; 4]; 3],
}

/// Mirrors `Step` in around.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Step {
    full: [u32; 2],
    small: [u32; 2],
    across: [i32; 2],
    radius: i32,
    amount: f32,
}

impl Engine {
    pub fn new(gpu: &Gpu) -> Result<Self, Error> {
        const COMMON: &str = include_str!("shaders/common.wgsl");
        let [open, apply_curves, finish, finish_with_color] = gpu.kernels(
            &[
                COMMON,
                include_str!("shaders/tone.wgsl"),
                include_str!("shaders/color.wgsl"),
            ]
            .concat(),
            ["open", "apply_curves", "finish", "finish_with_color"],
        )?;
        let [reduce, blur, follow, move_regions, local_contrast] = gpu.kernels(
            &[COMMON, include_str!("shaders/around.wgsl")].concat(),
            ["reduce", "blur", "follow", "move_regions", "local_contrast"],
        )?;
        const DETAIL: &str = include_str!("shaders/detail.wgsl");
        let clean_colors = ["noise_across", "noise_down", "slopes_across", "clean"];
        let sharpen = ["blur_across", "blur_down", "sharpen_edges"];
        Ok(Self {
            clean_colors: gpu.kernels(&[COMMON, DETAIL].concat(), clean_colors)?,
            sharpen: gpu.kernels(&[COMMON, DETAIL].concat(), sharpen)?,
            lens: Corrector::new(gpu)?,
            screen: Screen::new(gpu)?,
            open,
            apply_curves,
            finish,
            finish_with_color,
            reduce,
            blur,
            follow,
            move_regions,
            local_contrast,
            camera: gpu.checked(|| gpu.upload("camera profile", PROFILE.table("lut")))?,
        })
    }

    /// A smaller copy for a preview, each pixel the average of the area it covers.
    pub fn reduced(
        &self,
        gpu: &Gpu,
        photo: &Photo,
        width: u32,
        height: u32,
    ) -> Result<Photo, Error> {
        self.screen.reduced(gpu, photo, width, height)
    }

    /// A finished photo as a texture for the window to draw.
    pub fn texture(&self, gpu: &Gpu, photo: &Photo) -> Result<wgpu::Texture, Error> {
        self.screen.texture(gpu, photo)
    }

    /// Start counting how often each tone occurs in a finished photo.
    pub fn count_tones(&self, gpu: &Gpu, photo: &Photo) -> Result<Counting, Error> {
        self.screen.count_tones(gpu, photo)
    }

    /// Undo what the lens did, and apply the lens sliders. Comes before [`Engine::develop`], and
    /// apart from it so that the result can be kept while other sliders move.
    pub fn correct_lens(
        &self,
        gpu: &Gpu,
        photo: &Photo,
        lens: &Lens,
        settings: &LensSettings,
    ) -> Result<Photo, Error> {
        self.lens.correct(gpu, photo, lens, settings)
    }

    /// Linear ProPhoto in, finished sRGB out, gamma encoded and 0..1. `photo` is left as it is.
    pub fn develop(
        &self,
        gpu: &Gpu,
        photo: &Photo,
        tone: &ToneSettings,
        look: &LookSettings,
    ) -> Result<Photo, Error> {
        self.develop_until(Stage::Finished, gpu, photo, tone, look)
    }

    #[doc(hidden)]
    pub fn develop_until(
        &self,
        stage: Stage,
        gpu: &Gpu,
        photo: &Photo,
        tone: &ToneSettings,
        look: &LookSettings,
    ) -> Result<Photo, Error> {
        gpu.checked(|| {
            let count = photo.width as usize * photo.height as usize * 3;
            let mut job = Job {
                engine: self,
                gpu,
                size: [photo.width, photo.height],
                photo: gpu.numbers("developed", count),
                curves: gpu.upload("curves", &curves::all(tone, look)),
                passes: Vec::new(),
            };
            let source = match Noise::new(look, photo) {
                Some(noise) => job.clean_colors(&photo.pixels, &noise),
                None => photo.pixels.clone(),
            };
            if stage == Stage::ColorNoise {
                gpu.run(&job.passes);
                return Photo {
                    pixels: source,
                    ..*photo
                };
            }
            let settings = gpu.uniform(
                "tone settings",
                &Settings {
                    size: job.size,
                    shadow_tint: (look.shadow_tint / 100.0 * PROFILE.number("shadow_tint")) as f32,
                    unused: 0.0,
                    opening: color::columns(&color::opening_matrix(tone, look)),
                    to_srgb: color::columns(&color::PROPHOTO_TO_SRGB),
                },
            );
            job.add(
                &self.open,
                job.size,
                [
                    (0, &settings),
                    (1, &source),
                    (2, &job.photo.clone()),
                    (3, &self.camera),
                ],
            );
            if stage >= Stage::Clarity {
                // Regions first, while tones pushed past white still hold their detail.
                if tone.highlights != 0.0 || tone.shadows != 0.0 {
                    job.move_regions();
                }
                if tone.clarity != 0.0 {
                    let strength = tone.clarity / 100.0 * PROFILE.number("clarity");
                    job.local_contrast(strength, CLARITY_RADIUS);
                }
            }
            if stage >= Stage::Texture && tone.texture != 0.0 {
                job.local_contrast(tone.texture / 100.0 * TEXTURE_STRENGTH, TEXTURE_RADIUS);
            }
            if stage >= Stage::Curves {
                job.add(
                    &self.apply_curves,
                    job.size,
                    [
                        (0, &settings),
                        (2, &job.photo.clone()),
                        (4, &job.curves.clone()),
                    ],
                );
            }
            if stage >= Stage::Color {
                let photo = job.photo.clone();
                if let Some(colors) = grading::colors(tone, look) {
                    let colors = gpu.uniform("colour settings", &colors);
                    let buffers = [(0, &settings), (2, &photo), (5, &colors)];
                    job.add(&self.finish_with_color, job.size, buffers);
                } else {
                    job.add(&self.finish, job.size, [(0, &settings), (2, &photo)]);
                }
            }
            if stage >= Stage::Finished
                && let Some(sharpen) = Sharpen::new(look, photo)
            {
                job.sharpen(&sharpen);
            }
            gpu.run(&job.passes);
            Photo {
                pixels: job.photo,
                ..*photo
            }
        })
    }
}

/// One photo being developed: the passes so far.
struct Job<'a> {
    engine: &'a Engine,
    gpu: &'a Gpu,
    size: [u32; 2],
    photo: Buffer,
    curves: Buffer,
    passes: Vec<Pass<'a>>,
}

impl<'a> Job<'a> {
    fn add<const N: usize>(
        &mut self,
        kernel: &'a Kernel,
        size: [u32; 2],
        buffers: [(u32, &Buffer); N],
    ) {
        self.passes.push(Pass {
            kernel,
            buffers: buffers
                .map(|(binding, buffer)| (binding, buffer.clone()))
                .to_vec(),
            width: size[0],
            height: size[1],
        });
    }

    /// Returns where the result will be.
    fn clean_colors(&mut self, photo: &Buffer, noise: &Noise) -> Buffer {
        let count = self.size[0] as usize * self.size[1] as usize;
        let buffers = [
            self.gpu.uniform("colour noise", noise),
            photo.clone(),
            self.gpu.numbers("colour noise, averages", count * 8),
            self.gpu.numbers("colour noise, slopes", count * 4),
            self.gpu.numbers("colour noise, kept", count),
            self.gpu.numbers("colour noise, result", count * 3),
        ];
        let uses: [&[usize]; 4] = [&[0, 1, 2], &[0, 2, 3, 4], &[0, 2, 3], &[0, 1, 2, 4, 5]];
        for (kernel, uses) in self.engine.clean_colors.iter().zip(uses) {
            self.passes.push(Pass {
                kernel,
                buffers: uses
                    .iter()
                    .map(|&n| (n as u32, buffers[n].clone()))
                    .collect(),
                width: self.size[0],
                height: self.size[1],
            });
        }
        let [.., result] = buffers;
        result
    }

    fn sharpen(&mut self, sharpen: &Sharpen) {
        let count = self.size[0] as usize * self.size[1] as usize * 2;
        let settings = self.gpu.uniform("sharpening", sharpen);
        let [across, down] =
            ["blurred across", "blurred"].map(|name| self.gpu.numbers(name, count));
        let photo = self.photo.clone();
        let [blur_across, blur_down, sharpen_edges] = &self.engine.sharpen;
        self.add(
            blur_across,
            self.size,
            [(6, &settings), (7, &photo), (9, &across)],
        );
        self.add(
            blur_down,
            self.size,
            [(6, &settings), (8, &across), (9, &down)],
        );
        self.add(
            sharpen_edges,
            self.size,
            [(6, &settings), (7, &photo), (8, &down)],
        );
    }

    fn move_regions(&mut self) {
        let around = Around::new(self, self.reduced());
        let radius = radius(around.small, REGION_RADIUS);
        around.reduce(self);
        around.blur(self, radius);
        self.add(
            &self.engine.follow,
            around.small,
            [
                (0, &around.step(self, [0, 0], 0, 0.0)),
                (2, &around.planes),
                (3, &around.other),
            ],
        );
        let around = around.swapped();
        around.blur(self, radius);
        self.add(
            &self.engine.move_regions,
            self.size,
            [
                (0, &around.step(self, [0, 0], 0, 0.0)),
                (1, &self.photo.clone()),
                (2, &around.planes),
                (4, &self.curves.clone()),
            ],
        );
    }

    fn local_contrast(&mut self, amount: f64, reach: f64) {
        // Fine detail doesn't survive being reduced.
        let small = if reach * ANALYSIS_SIZE >= 3.0 {
            self.reduced()
        } else {
            self.size
        };
        let around = Around::new(self, small);
        around.reduce(self);
        // Three box blurs are a close stand-in for a Gaussian.
        let radius = radius(small, reach / 3.0);
        for _ in 0..3 {
            around.blur(self, radius);
        }
        self.add(
            &self.engine.local_contrast,
            self.size,
            [
                (0, &around.step(self, [0, 0], 0, amount as f32)),
                (1, &self.photo.clone()),
                (2, &around.planes),
            ],
        );
    }

    fn reduced(&self) -> [u32; 2] {
        let scale = ANALYSIS_SIZE / f64::from(self.size[0].max(self.size[1]));
        if scale >= 1.0 {
            return self.size;
        }
        self.size
            .map(|side| ((f64::from(side) * scale).round_ties_even() as u32).max(1))
    }
}

fn radius(size: [u32; 2], reach: f64) -> i32 {
    ((f64::from(size[0].max(size[1])) * reach).round_ties_even() as i32).max(1)
}

/// A reduced copy of a photo's brightness, being worked on: two numbers per pixel, and room
/// for the next version of them.
struct Around {
    small: [u32; 2],
    planes: Buffer,
    other: Buffer,
}

impl Around {
    fn new(job: &Job, small: [u32; 2]) -> Self {
        let count = small[0] as usize * small[1] as usize * 2;
        Self {
            small,
            planes: job.gpu.numbers("surroundings", count),
            other: job.gpu.numbers("surroundings, next", count),
        }
    }

    fn swapped(self) -> Self {
        Self {
            planes: self.other,
            other: self.planes,
            ..self
        }
    }

    fn step(&self, job: &Job, across: [i32; 2], radius: i32, amount: f32) -> Buffer {
        job.gpu.uniform(
            "step",
            &Step {
                full: job.size,
                small: self.small,
                across,
                radius,
                amount,
            },
        )
    }

    fn reduce(&self, job: &mut Job) {
        let step = self.step(job, [0, 0], 0, 0.0);
        let photo = job.photo.clone();
        job.add(
            &job.engine.reduce,
            self.small,
            [(0, &step), (1, &photo), (3, &self.planes)],
        );
    }

    /// Sideways into the other buffer and downwards back again.
    fn blur(&self, job: &mut Job, radius: i32) {
        for (across, from, to) in [
            ([1, 0], &self.planes, &self.other),
            ([0, 1], &self.other, &self.planes),
        ] {
            let step = self.step(job, across, radius, 0.0);
            job.add(
                &job.engine.blur,
                self.small,
                [(0, &step), (2, from), (3, to)],
            );
        }
    }
}
