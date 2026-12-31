//! Colour maths that depends only on the settings. Matrices: rows are outputs, columns inputs.

use deno_core::settings::{LookSettings, NEUTRAL_TEMPERATURE, ToneSettings};

use crate::profile::PROFILE;

pub(crate) type Matrix = [[f64; 3]; 3];

pub(crate) const PROPHOTO_TO_SRGB: Matrix = [
    [2.0343673, -0.7275763, -0.3067910],
    [-0.2288105, 1.2317439, -0.0029334],
    [-0.0085650, -0.1532687, 1.1618337],
];
/// Green or magenta gain per unit of tint.
const TINT_STRENGTH: f64 = 0.0012;

pub(crate) fn multiply(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|row| {
        std::array::from_fn(|column| (0..3).map(|i| a[row][i] * b[i][column]).sum())
    })
}

pub(crate) fn invert(m: &Matrix) -> Matrix {
    let cofactor = |row: usize, column: usize| {
        let (r1, r2) = ((row + 1) % 3, (row + 2) % 3);
        let (c1, c2) = ((column + 1) % 3, (column + 2) % 3);
        m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1]
    };
    let determinant: f64 = (0..3)
        .map(|column| m[0][column] * cofactor(0, column))
        .sum();
    std::array::from_fn(|row| std::array::from_fn(|column| cofactor(column, row) / determinant))
}

/// As a shader wants it: columns, each padded to four numbers.
pub(crate) fn columns(m: &Matrix) -> [[f32; 4]; 3] {
    [0, 1, 2].map(|column| {
        [
            m[0][column] as f32,
            m[1][column] as f32,
            m[2][column] as f32,
            0.0,
        ]
    })
}

/// Everything that happens to linear ProPhoto before the first curve: white balance,
/// calibration and exposure.
pub(crate) fn opening_matrix(tone: &ToneSettings, look: &LookSettings) -> Matrix {
    let mut matrix = calibration(look);
    let gains = white_balance(tone.temperature, tone.tint);
    if gains != [1.0; 3] {
        let balanced =
            std::array::from_fn(|row| PROPHOTO_TO_SRGB[row].map(|value| value * gains[row]));
        let balance = multiply(&invert(&PROPHOTO_TO_SRGB), &balanced);
        matrix = multiply(&matrix, &balance);
    }
    let exposure = (tone.exposure + PROFILE.number("base_exposure")).exp2();
    matrix.map(|row| row.map(|value| value * exposure))
}

/// Gains for red, green and blue in linear sRGB. Green stays put, so colour shifts and
/// brightness doesn't.
fn white_balance(temperature: f64, tint: f64) -> [f64; 3] {
    if temperature == NEUTRAL_TEMPERATURE && tint == 0.0 {
        return [1.0; 3];
    }
    // Raising the temperature warms the photo: the opposite of the light's own colour.
    let (target, neutral) = (blackbody(temperature), blackbody(NEUTRAL_TEMPERATURE));
    let magenta = 1.0 + tint * TINT_STRENGTH * 0.5;
    let red = neutral[0] / target[0] * magenta;
    let green = neutral[1] / target[1] * (1.0 - tint * TINT_STRENGTH);
    let blue = neutral[2] / target[2] * magenta;
    [red / green, 1.0, blue / green]
}

/// Roughly the colour of something glowing at this many Kelvin.
fn blackbody(kelvin: f64) -> [f64; 3] {
    let t = kelvin.clamp(1000.0, 40000.0) / 100.0;
    let (red, green) = if t <= 66.0 {
        (255.0, 99.4708025861 * t.ln() - 161.1195681661)
    } else {
        (
            329.698727446 * (t - 60.0).powf(-0.1332047592),
            288.1221695283 * (t - 60.0).powf(-0.0755148492),
        )
    };
    let blue = if t >= 66.0 {
        255.0
    } else if t <= 19.0 {
        0.0
    } else {
        138.5177312231 * (t - 10.0).ln() - 305.0447927307
    };
    [red, green, blue].map(|value| value.clamp(1.0, 255.0))
}

fn calibration(look: &LookSettings) -> Matrix {
    let sliders = [
        look.red_hue,
        look.red_sat,
        look.green_hue,
        look.green_sat,
        look.blue_hue,
        look.blue_sat,
    ];
    let table = PROFILE.table("calibration"); // slider, row, red and green columns
    let mut matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for (slider, value) in sliders.into_iter().enumerate() {
        for (row, outputs) in matrix.iter_mut().enumerate() {
            for column in 0..2 {
                let change = value / 100.0 * f64::from(table[(slider * 3 + row) * 2 + column]);
                outputs[column] += change;
                outputs[2] -= change; // rows that add up to nothing leave greys grey
            }
        }
    }
    matrix
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn white_balance_matches_what_was_recorded() {
        for (temperature, tint, red, blue) in [
            (5500.0, 0.0, 1.0, 1.0),
            (2000.0, 0.0, 0.576304477663262, 9.211766795001742),
            (12000.0, 0.0, 1.1883107108465425, 0.7761427559289508),
            (5500.0, 150.0, 1.329268292682927, 1.329268292682927),
            (6200.0, -20.0, 1.0132568416829002, 0.9294976139247091),
        ] {
            let gains = white_balance(temperature, tint);
            assert!((gains[0] - red).abs() < 1e-9 && (gains[2] - blue).abs() < 1e-9);
        }
    }

    #[test]
    fn calibration_keeps_greys_grey() {
        let look = LookSettings {
            red_hue: 60.0,
            green_sat: -50.0,
            blue_hue: -40.0,
            ..Default::default()
        };
        for row in calibration(&look) {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        }
    }
}
