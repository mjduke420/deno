//! How noisy the sensor is: its variance is `a * x + b` for a value `x` in DN, per packed
//! channel R, G1, G2, B.
//!
//! `a` comes from the ISO, `b` is measured from each file where the camera's masked margin is
//! known, as the lab does it (`file_noise_params` in `lab/src/noise_synth.py`, and "Per-file b"
//! in `lab/data/noise_report.md`).

/// The noise of each packed channel R, G1, G2, B.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Noise {
    /// Shot noise: DN per electron.
    pub a: [f32; 4],
    /// Read noise: the variance at black.
    pub b: [f32; 4],
    /// Whether `b` was measured from the file. If not, it is the table's, which is right for
    /// the camera's usual read noise mode only.
    pub measured: bool,
}

/// The Canon EOS R8, normal read noise mode, from the lab's `data/noise_model.json`
/// (`interp_table`): ISO, then `a` and `b` of R, G1, G2, B.
const R8: [(f64, [f64; 4], [f64; 4]); 31] = [
    (
        100.0,
        [0.19949, 0.21206, 0.213, 0.23755],
        [1.1058, 1.0136, 0.99075, 1.6356],
    ),
    (
        125.0,
        [0.21914, 0.21125, 0.2122, 0.25412],
        [2.2767, 1.8474, 1.794, 2.9234],
    ),
    (
        160.0,
        [0.31233, 0.29482, 0.29512, 0.35836],
        [4.1424, 4.0539, 3.9731, 5.1859],
    ),
    (
        200.0,
        [0.44606, 0.44686, 0.44306, 0.49172],
        [2.3844, 2.4606, 2.4357, 3.3379],
    ),
    (
        250.0,
        [0.50794, 0.49074, 0.48847, 0.55938],
        [4.586, 3.9095, 3.8869, 5.8618],
    ),
    (
        320.0,
        [0.66009, 0.6393, 0.63602, 0.7361],
        [8.0317, 7.8654, 7.7228, 10.25],
    ),
    (
        400.0,
        [0.82026, 0.81797, 0.82511, 0.9217],
        [1.5987, 1.2471, 1.2664, 2.2944],
    ),
    (
        500.0,
        [1.0095, 0.97258, 0.96685, 1.113],
        [3.2241, 2.6729, 2.6291, 4.0546],
    ),
    (
        640.0,
        [1.336, 1.2639, 1.2748, 1.5177],
        [5.9647, 5.7938, 5.7619, 7.3022],
    ),
    (
        800.0,
        [1.5403, 1.4433, 1.439, 1.6541],
        [4.3968, 4.2203, 4.3095, 6.3337],
    ),
    (
        1000.0,
        [1.9424, 1.8147, 1.7977, 2.0651],
        [8.4345, 7.1594, 7.3699, 10.89],
    ),
    (
        1250.0,
        [2.4727, 2.3651, 2.3587, 2.7597],
        [13.457, 12.989, 13.373, 17.604],
    ),
    (
        1600.0,
        [2.9968, 2.8435, 2.8315, 3.3247],
        [14.49, 13.737, 14.162, 19.429],
    ),
    (
        2000.0,
        [3.8428, 3.7201, 3.7003, 4.3233],
        [24.193, 21.852, 22.547, 32.443],
    ),
    (
        2500.0,
        [4.6125, 4.4482, 4.4155, 5.2916],
        [40.307, 37.517, 38.475, 52.846],
    ),
    (
        3200.0,
        [5.9396, 5.6506, 5.618, 6.5303],
        [49.838, 44.07, 46.122, 61.93],
    ),
    (
        4000.0,
        [7.4867, 7.1384, 7.1172, 8.4201],
        [78.88, 70.559, 73.123, 100.67],
    ),
    (
        5000.0,
        [9.4841, 8.858, 8.8073, 10.743],
        [125.28, 114.12, 118.77, 159.45],
    ),
    (
        6400.0,
        [11.732, 11.333, 11.243, 13.568],
        [151.45, 136.77, 142.03, 195.81],
    ),
    (
        8000.0,
        [15.954, 15.001, 14.759, 17.834],
        [243.55, 216.41, 224.44, 305.98],
    ),
    (
        10000.0,
        [18.695, 17.814, 17.71, 21.154],
        [377.81, 348.01, 360.38, 478.03],
    ),
    (
        12800.0,
        [23.721, 22.364, 22.067, 26.385],
        [591.5, 530.66, 556.15, 759.7],
    ),
    (
        16000.0,
        [29.139, 27.678, 27.33, 32.419],
        [940.3, 854.48, 892.32, 1230.5],
    ),
    (
        20000.0,
        [37.411, 36.573, 36.451, 43.505],
        [1471.5, 1317.7, 1380.9, 1910.2],
    ),
    (
        25600.0,
        [46.214, 43.716, 43.305, 53.015],
        [2350.6, 2108.6, 2213.1, 3048.1],
    ),
    (
        32000.0,
        [57.767, 54.611, 54.114, 64.725],
        [3652.7, 3282.1, 3424.0, 4640.8],
    ),
    (
        40000.0,
        [72.692, 68.252, 67.319, 79.588],
        [5898.7, 5299.9, 5529.7, 7207.9],
    ),
    (
        51200.0,
        [91.064, 86.156, 84.666, 99.543],
        [9634.3, 8670.5, 8985.2, 11656.0],
    ),
    (
        64000.0,
        [118.1, 109.17, 107.27, 126.38],
        [15011.0, 13530.0, 13935.0, 17997.0],
    ),
    (
        80000.0,
        [146.14, 134.68, 132.87, 159.99],
        [23518.0, 21158.0, 21749.0, 28387.0],
    ),
    (
        102400.0,
        [182.44, 164.67, 160.45, 195.41],
        [38680.0, 34678.0, 35409.0, 46419.0],
    ),
];

/// `a` and `b` from the table at `iso`: straight lines between its rows in log value over log
/// ISO, and beyond its ends the line through the last two rows, as the lab does it.
///
/// The table is the R8's. Other cameras get it too, as nothing better is known for them yet.
pub fn from_table(iso: f64) -> ([f32; 4], [f32; 4]) {
    let x = iso.max(1.0).ln();
    let row = R8
        .windows(2)
        .position(|pair| x < pair[1].0.ln())
        .unwrap_or(R8.len() - 2);
    let (low, high) = (&R8[row], &R8[row + 1]);
    let t = (x - low.0.ln()) / (high.0.ln() - low.0.ln());
    let between = |from: [f64; 4], to: [f64; 4]| {
        [0, 1, 2, 3].map(|c| (from[c].ln() * (1.0 - t) + to[c].ln() * t).exp() as f32)
    };
    (between(low.1, high.1), between(low.2, high.2))
}

/// `b` from the masked margin: per position in the 2x2 square, the plain variance of its pixels
/// about their own mean. `margin` is left, top, width and height in `sensor`, and `phase` the
/// position in the square of the photo's first pixel, so that the channels come out in the
/// photo's order.
pub fn from_margin(
    sensor: &[f32],
    stride: usize,
    margin: [usize; 4],
    phase: [usize; 2],
) -> [f32; 4] {
    let [left, top, width, height] = margin;
    let mut sums = [(0.0_f64, 0.0_f64, 0_u64); 4];
    for y in top..top + height {
        for (x, value) in sensor[y * stride + left..][..width].iter().enumerate() {
            let x = left + x;
            let channel = ((y + 2 - phase[0] % 2) % 2) * 2 + (x + 2 - phase[1] % 2) % 2;
            let value = f64::from(*value);
            let sum = &mut sums[channel];
            sum.0 += value;
            sum.1 += value * value;
            sum.2 += 1;
        }
    }
    sums.map(|(sum, squares, count)| {
        let count = count.max(1) as f64;
        let mean = sum / count;
        (squares / count - mean * mean).max(0.0) as f32
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(ours: f32, expected: f64) -> bool {
        (f64::from(ours) / expected - 1.0).abs() < 1e-5
    }

    #[test]
    fn the_table_is_met_at_its_rows_and_followed_between_and_beyond() {
        let (a, b) = from_table(6400.0);
        assert!(close(a[0], 11.732) && close(b[3], 195.81));
        // Half way in log ISO: half way in log a.
        let (a, _) = from_table((6400.0_f64 * 8000.0).sqrt());
        assert!(close(a[1], (11.333_f64 * 15.001).sqrt()));
        // Twice the top ISO: the line through the last two rows goes on.
        let (a, _) = from_table(204800.0);
        let slope = (182.44_f64 / 146.14).ln() / (102400.0_f64 / 80000.0).ln();
        assert!(close(a[0], 182.44 * 2.0_f64.powf(slope)));
        let (a, _) = from_table(50.0);
        assert!(a[0] > 0.0 && a[0] < 0.19949);
    }

    #[test]
    fn the_margin_gives_each_channel_its_own_variance() {
        // 6 x 4, each position in the square alternating around its own level.
        let stride = 6;
        let sensor: Vec<f32> = (0..24)
            .map(|n| {
                let (x, y) = (n % stride, n / stride);
                let level = [100.0, 200.0, 300.0, 400.0][(y % 2) * 2 + x % 2];
                let swing = [1.0, 2.0, 3.0, 4.0][(y % 2) * 2 + x % 2];
                level
                    + if (x / 2 + y / 2) % 2 == 0 {
                        swing
                    } else {
                        -swing
                    }
            })
            .collect();
        let b = from_margin(&sensor, stride, [0, 0, 4, 4], [0, 0]);
        assert_eq!(b, [1.0, 4.0, 9.0, 16.0]);
        // A photo that starts one row down sees the rows' channels swapped.
        let b = from_margin(&sensor, stride, [0, 0, 4, 4], [1, 0]);
        assert_eq!(b, [9.0, 16.0, 1.0, 4.0]);
    }
}
