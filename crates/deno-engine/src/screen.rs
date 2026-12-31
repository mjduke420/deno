//! Between the engine and the window. Everything stays on the card.

use deno_gpu::{Error, Gpu, Kernel, Pass, Reading};

use crate::Photo;

/// Mirrors `Sizes` in screen.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Sizes {
    from: [u32; 2],
    to: [u32; 2],
    stride: u32,
    unused: [u32; 3],
}

const COUNTS: usize = 3 * 256 + 2;

/// How often each tone occurs in a finished photo, as 8-bit values.
#[derive(Clone, Debug, PartialEq)]
pub struct Tones {
    /// Red, green and blue.
    pub counts: [Vec<u32>; 3],
    /// Shares of the pixels that are black, and white, in any colour.
    pub crushed: f64,
    pub blown: f64,
}

/// Tones still being counted on the card.
pub struct Counting {
    counts: Reading,
    pixels: f64,
}

impl Counting {
    /// None if they are not here yet.
    pub fn tones(&self, gpu: &Gpu) -> Option<Result<Tones, Error>> {
        let counts = self.counts.try_numbers::<u32>(gpu)?;
        Some(counts.map(|counts| Tones {
            counts: std::array::from_fn(|color| counts[color * 256..][..256].to_vec()),
            crushed: f64::from(counts[768]) / self.pixels,
            blown: f64::from(counts[769]) / self.pixels,
        }))
    }
}

pub(crate) struct Screen {
    reduce_photo: Kernel,
    pack: Kernel,
    count_tones: Kernel,
}

impl Screen {
    pub fn new(gpu: &Gpu) -> Result<Self, Error> {
        let source = include_str!("shaders/screen.wgsl");
        let [reduce_photo, pack, count_tones] =
            gpu.kernels(source, ["reduce_photo", "pack", "count_tones"])?;
        Ok(Self {
            reduce_photo,
            pack,
            count_tones,
        })
    }

    pub fn reduced(
        &self,
        gpu: &Gpu,
        photo: &Photo,
        width: u32,
        height: u32,
    ) -> Result<Photo, Error> {
        let (width, height) = (width.clamp(1, photo.width), height.clamp(1, photo.height));
        if (width, height) == (photo.width, photo.height) {
            return Ok(photo.clone());
        }
        gpu.checked(|| {
            let sizes = Sizes {
                from: [photo.width, photo.height],
                to: [width, height],
                stride: 0,
                unused: [0; 3],
            };
            let pixels = gpu.numbers("smaller photo", width as usize * height as usize * 3);
            gpu.run(&[Pass {
                kernel: &self.reduce_photo,
                buffers: vec![
                    (0, gpu.uniform("sizes", &sizes)),
                    (1, photo.pixels.clone()),
                    (2, pixels.clone()),
                ],
                width,
                height,
            }]);
            let shrunk = f64::from(width.max(height)) / f64::from(photo.width.max(photo.height));
            Photo {
                width,
                height,
                scale: photo.scale * shrunk,
                pixels,
            }
        })
    }

    pub fn count_tones(&self, gpu: &Gpu, photo: &Photo) -> Result<Counting, Error> {
        let (width, height) = (photo.width, photo.height);
        let counts = gpu.checked(|| {
            let sizes = Sizes {
                from: [width, height],
                to: [width, height],
                stride: 0,
                unused: [0; 3],
            };
            let counts = gpu.numbers("tone counts", COUNTS);
            gpu.run(&[Pass {
                kernel: &self.count_tones,
                buffers: vec![
                    (0, gpu.uniform("sizes", &sizes)),
                    (1, photo.pixels.clone()),
                    (4, counts.clone()),
                ],
                width,
                height,
            }]);
            counts
        })?;
        Ok(Counting {
            counts: gpu.read_later(&counts)?,
            pixels: f64::from(width) * f64::from(height),
        })
    }

    pub fn texture(&self, gpu: &Gpu, photo: &Photo) -> Result<wgpu::Texture, Error> {
        let (width, height) = (photo.width, photo.height);
        // Rows have to start at multiples of 256 bytes, which is 64 pixels.
        let stride = width.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT / 4);
        gpu.checked(|| {
            let sizes = Sizes {
                from: [width, height],
                to: [width, height],
                stride,
                unused: [0; 3],
            };
            let packed = gpu.numbers("pixels for the screen", stride as usize * height as usize);
            gpu.run(&[Pass {
                kernel: &self.pack,
                buffers: vec![
                    (0, gpu.uniform("sizes", &sizes)),
                    (1, photo.pixels.clone()),
                    (3, packed.clone()),
                ],
                width,
                height,
            }]);
            let size = wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            };
            let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("photo on screen"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                // Already gamma encoded, which is what egui wants.
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: &packed,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(stride * 4),
                        rows_per_image: None,
                    },
                },
                texture.as_image_copy(),
                size,
            );
            gpu.queue.submit([encoder.finish()]);
            texture
        })
    }
}
