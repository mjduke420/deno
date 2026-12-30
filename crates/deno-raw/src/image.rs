use rayon::prelude::*;

use crate::Turn;

/// Linear ProPhoto pixels, 0..1, row by row.
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<[f32; 3]>,
}

impl Image {
    /// Turned the way the camera was held.
    pub fn turned(self, turn: Turn) -> Self {
        let Self {
            width,
            height,
            pixels,
        } = self;
        let (new_width, new_height) = match turn {
            Turn::None => {
                return Self {
                    width,
                    height,
                    pixels,
                };
            }
            Turn::Half => (width, height),
            Turn::Left | Turn::Right => (height, width),
        };
        let mut turned = vec![[0.0; 3]; pixels.len()];
        turned
            .par_chunks_mut(new_width.max(1))
            .enumerate()
            .for_each(|(y, row)| {
                for (x, pixel) in row.iter_mut().enumerate() {
                    let (from_x, from_y) = match turn {
                        Turn::None => (x, y),
                        Turn::Half => (width - 1 - x, height - 1 - y),
                        Turn::Left => (width - 1 - y, x),
                        Turn::Right => (y, height - 1 - x),
                    };
                    *pixel = pixels[from_y * width + from_x];
                }
            });
        Self {
            width: new_width,
            height: new_height,
            pixels: turned,
        }
    }

    /// Made smaller by averaging the area each new pixel covers.
    pub fn reduced(&self, width: usize, height: usize) -> Self {
        assert!(
            (1..=self.width).contains(&width) && (1..=self.height).contains(&height),
            "can only make an image smaller"
        );
        let (columns, rows) = (shares(self.width, width), shares(self.height, height));
        let mut pixels = vec![[0.0; 3]; width * height];
        pixels
            .par_chunks_mut(width)
            .zip(&rows)
            .for_each(|(out, (top, weights))| {
                for (pixel, (left, across)) in out.iter_mut().zip(&columns) {
                    for (y, down) in weights.iter().enumerate() {
                        let start = (top + y) * self.width + left;
                        for (source, share) in self.pixels[start..].iter().zip(across) {
                            for channel in 0..3 {
                                pixel[channel] += source[channel] * share * down;
                            }
                        }
                    }
                }
            });
        Self {
            width,
            height,
            pixels,
        }
    }
}

/// For each new pixel along one side: the first old one it covers, and how much of the new
/// pixel each old one from there on makes up.
fn shares(from: usize, to: usize) -> Vec<(usize, Vec<f32>)> {
    let step = from as f64 / to as f64;
    (0..to)
        .map(|index| {
            let (start, end) = (index as f64 * step, (index + 1) as f64 * step);
            // Rounding must not reach for a pixel that is barely touched, or past the last.
            let (first, last) = (
                (start + 1e-6) as usize,
                ((end - 1e-6).ceil() as usize).min(from),
            );
            let covered = |old: usize| (end.min(old as f64 + 1.0) - start.max(old as f64)) / step;
            (
                first,
                (first..last).map(|old| covered(old) as f32).collect(),
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbered(width: usize, height: usize) -> Image {
        let pixels = (0..width * height).map(|n| [n as f32; 3]).collect();
        Image {
            width,
            height,
            pixels,
        }
    }

    fn values(image: &Image) -> Vec<f32> {
        image.pixels.iter().map(|pixel| pixel[0]).collect()
    }

    #[test]
    fn turns() {
        // 0 1 2
        // 3 4 5
        let turned = |turn| {
            let image = numbered(3, 2).turned(turn);
            (image.width, values(&image))
        };
        assert_eq!(turned(Turn::None), (3, vec![0., 1., 2., 3., 4., 5.]));
        assert_eq!(turned(Turn::Half), (3, vec![5., 4., 3., 2., 1., 0.]));
        assert_eq!(turned(Turn::Right), (2, vec![3., 0., 4., 1., 5., 2.]));
        assert_eq!(turned(Turn::Left), (2, vec![2., 5., 1., 4., 0., 3.]));
    }

    #[test]
    fn reducing_averages_what_each_pixel_covers() {
        assert_eq!(values(&numbered(4, 2).reduced(2, 1)), [2.5, 4.5]);
        // 0 1 2 into two: 0 and half of 1, half of 1 and 2.
        let uneven = values(&numbered(3, 1).reduced(2, 1));
        assert!((uneven[0] - 1.0 / 3.0).abs() < 1e-6 && (uneven[1] - 5.0 / 3.0).abs() < 1e-6);
        let flat = Image {
            width: 401,
            height: 301,
            pixels: vec![[0.5; 3]; 401 * 301],
        };
        for value in values(&flat.reduced(157, 118)) {
            assert!((value - 0.5).abs() < 1e-5);
        }
    }
}
