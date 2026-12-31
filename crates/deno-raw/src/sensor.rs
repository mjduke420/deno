//! What the sensor saw before decoding scaled it: kept for denoising, which needs the values
//! with the black level taken away and nothing else done to them.

use rayon::prelude::*;

use crate::Bayer;
pub use crate::noise::Noise;

/// The photo's sensor values in packed Bayer, and what decoding does to them after.
#[derive(Clone, Debug)]
pub struct Sensor {
    /// Half the photo's width and height: each channel's size.
    pub width: usize,
    pub height: usize,
    /// Four channels R, G1, G2, B (the pixels at (0,0), (0,1), (1,0) and (1,1) of each 2x2
    /// square) one after the other, row by row. In DN, black taken away, not clipped.
    pub packed: Vec<f32>,
    /// What decoding multiplies each channel by: the white balance and the scale to 0..1.
    /// Then it clips to 0..1.
    pub gains: [f32; 4],
    /// The white balance of each channel with green 1, `[r, 1, 1, b]`, as the network wants it.
    pub balance: [f32; 4],
    pub noise: Noise,
}

impl Sensor {
    /// Values in `bayer`'s form, from `packed` (laid out as `self.packed`): scaled by the gains
    /// and clipped as decoding does. With `self.packed` itself this gives exactly what
    /// decoding gave.
    pub fn to_bayer(&self, packed: &[f32]) -> Bayer {
        assert_eq!(packed.len(), self.packed.len(), "not this photo's size");
        let (width, plane) = (self.width * 2, self.width * self.height);
        let mut values = vec![0.0; width * self.height * 2];
        values
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(y, row)| {
                for (x, out) in row.iter_mut().enumerate() {
                    let channel = (y % 2) * 2 + x % 2;
                    let value = packed[channel * plane + (y / 2) * self.width + x / 2];
                    *out = (value * self.gains[channel]).clamp(0.0, 1.0);
                }
            });
        Bayer {
            width,
            height: self.height * 2,
            pattern: [[0, 1], [1, 2]],
            values,
        }
    }

    /// `amount` of `denoised` and the rest of the photo as it was, in packed values. 0 gives
    /// the photo, 1 the denoised one.
    pub fn blend(&self, denoised: &[f32], amount: f32) -> Vec<f32> {
        assert_eq!(denoised.len(), self.packed.len(), "not this photo's size");
        let amount = amount.clamp(0.0, 1.0);
        self.packed
            .par_iter()
            .zip(denoised)
            .map(|(noisy, clean)| noisy * (1.0 - amount) + clean * amount)
            .collect()
    }
}

/// Packs `frame` (left, top, width, height, both even) of the whole `sensor`, less the black
/// level of each position in the 2x2 square.
pub(crate) fn pack(sensor: &[f32], stride: usize, frame: [usize; 4], black: [f32; 4]) -> Vec<f32> {
    let [left, top, width, height] = frame;
    let (half_width, half_height) = (width / 2, height / 2);
    let plane = half_width * half_height;
    let mut packed = vec![0.0; plane * 4];
    // Each chunk is one row of one channel.
    packed
        .par_chunks_mut(half_width)
        .enumerate()
        .for_each(|(index, row)| {
            let (channel, y) = (index / half_height, index % half_height);
            let y = top + y * 2 + channel / 2;
            let x0 = left + channel % 2;
            let level = black[(y % 2) * 2 + x0 % 2];
            let source = &sensor[y * stride..];
            for (x, out) in row.iter_mut().enumerate() {
                *out = source[x0 + x * 2] - level;
            }
        });
    packed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sensor(packed: Vec<f32>, width: usize, height: usize) -> Sensor {
        Sensor {
            width,
            height,
            packed,
            gains: [0.002, 0.001, 0.001, 0.0015],
            balance: [2.0, 1.0, 1.0, 1.5],
            noise: Noise {
                a: [1.0; 4],
                b: [1.0; 4],
                measured: false,
            },
        }
    }

    #[test]
    fn packing_and_back_is_what_decoding_did() {
        // A 6 x 4 sensor, the frame its middle 4 x 2 starting on an odd row and column.
        let stride = 6;
        let whole: Vec<f32> = (0..24).map(|n| (n * 97 % 1000) as f32).collect();
        let black = [10.0, 20.0, 30.0, 40.0];
        let frame = [1, 1, 4, 2];
        let packed = pack(&whole, stride, frame, black);
        let sensor = sensor(packed, 2, 1);
        // The first channel is the frame's top left pixel, at (1, 1): black[3].
        assert_eq!(sensor.packed[0], whole[stride + 1] - 40.0);
        assert_eq!(sensor.packed[1], whole[stride + 3] - 40.0);
        assert_eq!(sensor.packed[2], whole[stride + 2] - 30.0);
        let gains = sensor.gains;
        let bayer = sensor.to_bayer(&sensor.packed);
        assert_eq!((bayer.width, bayer.height), (4, 2));
        for y in 0..2 {
            for x in 0..4 {
                let (sy, sx) = (1 + y, 1 + x);
                let decoded = ((whole[sy * stride + sx] - black[(sy % 2) * 2 + sx % 2])
                    * gains[(y % 2) * 2 + x % 2])
                    .clamp(0.0, 1.0);
                assert_eq!(bayer.values[y * 4 + x].to_bits(), decoded.to_bits());
            }
        }
    }

    #[test]
    fn blending_goes_from_the_photo_to_the_denoised_one() {
        let sensor = sensor(vec![-5.0, 100.0, 2000.0, 3.0], 1, 1);
        let clean = [1.0, 90.0, 1900.0, 4.0];
        assert_eq!(sensor.blend(&clean, 0.0), sensor.packed);
        assert_eq!(sensor.blend(&clean, 1.0), clean);
        assert_eq!(sensor.blend(&clean, 0.5), [-2.0, 95.0, 1950.0, 3.5]);
        // Values below black stay below until clipping, which comes last.
        assert_eq!(sensor.to_bayer(&sensor.packed).values[0], 0.0);
    }
}
