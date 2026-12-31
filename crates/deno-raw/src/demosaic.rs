use deno_gpu::{Error, Gpu, Kernel, Pass};

use crate::{Image, RawPhoto, Turn};

/// Turns what the sensor saw into a full-size photo, on the graphics card.
pub struct Demosaicer {
    kernels: [Kernel; 4],
}

/// Mirrors `Settings` in the shader, where a matrix is three columns of four numbers.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Settings {
    size: [i32; 2],
    red: [i32; 2],
    place: [i32; 4],
    to_prophoto: [[f32; 4]; 3],
}

impl Demosaicer {
    pub fn new(gpu: &Gpu) -> Result<Self, Error> {
        let entries = ["directions", "find_green", "find_opposite", "finish"];
        Ok(Self {
            kernels: gpu.kernels(include_str!("demosaic.wgsl"), entries)?,
        })
    }

    /// The photo in linear ProPhoto, three numbers per pixel, upright: see
    /// [`RawPhoto::size`]. It stays on the card.
    pub fn run(&self, gpu: &Gpu, photo: &RawPhoto) -> Result<wgpu::Buffer, Error> {
        let bayer = &photo.bayer;
        let (width, height) = (bayer.width as u32, bayer.height as u32);
        let count = bayer.width * bayer.height;
        let find = |color| {
            (0..4)
                .map(|n| (n % 2, n / 2))
                .find(|&(x, y)| bayer.pattern[y][x] == color)
        };
        let (Some(red), Some(blue)) = (find(0), find(2)) else {
            return Err(Error::Failed("not a Bayer sensor".into()));
        };
        if red.0 == blue.0 || red.1 == blue.1 || width < 8 || height < 8 {
            return Err(Error::Failed("not a Bayer sensor".into()));
        }
        let matrix = &photo.to_prophoto;
        let settings = Settings {
            size: [width as i32, height as i32],
            red: [red.0 as i32, red.1 as i32],
            place: place(photo.turn, width as i32, height as i32),
            to_prophoto: [0, 1, 2]
                .map(|column| [matrix[0][column], matrix[1][column], matrix[2][column], 0.0]),
        };
        gpu.checked(|| {
            let settings = gpu.uniform("demosaic settings", &settings);
            let sensor = gpu.upload("sensor", &bayer.values);
            let [upright, falling, green, opposite] =
                ["upright", "falling", "green", "opposite"].map(|label| gpu.numbers(label, count));
            let result = gpu.numbers("photo", count * 3);
            let buffers = [
                settings,
                sensor,
                upright,
                falling,
                green,
                opposite,
                result.clone(),
            ];
            let uses: [&[usize]; 4] = [
                &[0, 1, 2, 3],
                &[0, 1, 2, 4],
                &[0, 1, 3, 4, 5],
                &[0, 1, 2, 4, 5, 6],
            ];
            let passes: Vec<Pass> = self
                .kernels
                .iter()
                .zip(uses)
                .map(|(kernel, uses)| Pass {
                    kernel,
                    buffers: uses
                        .iter()
                        .map(|&n| (n as u32, buffers[n].clone()))
                        .collect(),
                    width,
                    height,
                })
                .collect();
            gpu.run(&passes);
            result
        })
    }

    /// The same in ordinary memory.
    pub fn image(&self, gpu: &Gpu, photo: &RawPhoto) -> Result<Image, Error> {
        let values = gpu.read(&self.run(gpu, photo)?)?;
        let (width, height) = photo.size();
        Ok(Image {
            width,
            height,
            pixels: values.as_chunks().0.to_vec(),
        })
    }
}

/// Where a photo's first pixel goes once it is upright, and the steps from there for the next
/// one across and down. See `Image::turned`.
fn place(turn: Turn, width: i32, height: i32) -> [i32; 4] {
    match turn {
        Turn::None => [0, 1, width, 0],
        Turn::Half => [width * height - 1, -1, -width, 0],
        Turn::Left => [(width - 1) * height, -height, 1, 0],
        Turn::Right => [height - 1, height, -1, 0],
    }
}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use super::*;
    use crate::{Bayer, Metadata};

    /// One for all tests, as in the application: the driver has crashed on several being
    /// opened and closed at once.
    static CARD: LazyLock<(Gpu, Demosaicer)> = LazyLock::new(|| {
        let gpu = Gpu::new().unwrap();
        let demosaicer = Demosaicer::new(&gpu).unwrap();
        (gpu, demosaicer)
    });

    /// A photo of `scene`, seen through each of the four Bayer patterns in turn. `border` is how
    /// many pixels to leave out along the edges.
    fn worst_error(border: usize, scene: impl Fn(f32, f32) -> [f32; 3]) -> f32 {
        let (gpu, demosaicer) = &*CARD;
        let (width, height) = (70, 46); // not whole groups of eight
        let mut worst = 0.0_f32;
        for pattern in [
            [[0, 1], [1, 2]],
            [[1, 0], [2, 1]],
            [[1, 2], [0, 1]],
            [[2, 1], [1, 0]],
        ] {
            let photo = RawPhoto {
                metadata: Metadata::default(),
                turn: Turn::None,
                bayer: Bayer {
                    width,
                    height,
                    pattern,
                    values: (0..width * height)
                        .map(|n| (n % width, n / width))
                        .map(|(x, y)| scene(x as f32, y as f32)[pattern[y % 2][x % 2]])
                        .collect(),
                },
                to_prophoto: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                sensor: None,
            };
            let image = demosaicer.image(gpu, &photo).unwrap();
            assert_eq!((image.width, image.height), (width, height));
            for (n, pixel) in image.pixels.iter().enumerate() {
                let (x, y) = (n % width, n / width);
                if x.min(y).min(width - 1 - x).min(height - 1 - y) < border {
                    continue;
                }
                let expected = scene(x as f32, y as f32);
                for channel in 0..3 {
                    worst = worst.max((pixel[channel] - expected[channel]).abs());
                }
            }
        }
        worst
    }

    #[test]
    fn flat_colours_stay_flat_up_to_the_edges() {
        assert!(worst_error(0, |_, _| [0.8, 0.3, 0.1]) < 1e-3);
        assert!(worst_error(0, |_, _| [0.0, 0.0, 0.0]) < 1e-3);
        assert!(worst_error(0, |_, _| [1.0, 1.0, 1.0]) < 1e-3);
    }

    #[test]
    fn sharp_grey_edges_get_no_colour_fringe() {
        let grey = |light: bool| [if light { 0.7 } else { 0.1 }; 3];
        // Edges far enough from the borders, where mirroring makes them look like thin lines.
        assert!(worst_error(0, |x, _| grey(x >= 35.0)) < 0.02);
        assert!(worst_error(0, |_, y| grey(y >= 23.0)) < 0.02);
    }

    #[test]
    fn smooth_colour_changes_are_followed() {
        let waves = |x: f32, y: f32| {
            [0.0, 0.6, 1.2].map(|phase: f32| 0.4 + 0.2 * (x * 0.12 + y * 0.09 + phase).sin())
        };
        let inside = worst_error(2, waves);
        assert!(inside < 0.01, "{inside}");
        // The corner pixels have nothing beyond them to go by.
        let everywhere = worst_error(0, waves);
        assert!(everywhere < 0.03, "{everywhere}");
    }

    #[test]
    fn photos_come_out_upright() {
        let (gpu, demosaicer) = &*CARD;
        let mut photo = RawPhoto {
            metadata: Metadata::default(),
            turn: Turn::None,
            bayer: Bayer {
                width: 14,
                height: 10,
                pattern: [[0, 1], [1, 2]],
                values: (0..140).map(|n| (n * 37 % 101) as f32 / 101.0).collect(),
            },
            to_prophoto: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            sensor: None,
        };
        let flat = demosaicer.image(gpu, &photo).unwrap();
        for turn in [Turn::Half, Turn::Left, Turn::Right] {
            photo.turn = turn;
            assert_eq!(
                demosaicer.image(gpu, &photo).unwrap(),
                flat.clone().turned(turn)
            );
        }
    }
}
