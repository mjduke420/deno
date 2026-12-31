//! The colour sliders, turned into the numbers `shaders/color.wgsl` works with.

use deno_core::settings::{LookSettings, ToneSettings};

use crate::color::{Matrix, columns, invert};
use crate::profile::PROFILE;

const SRGB_TO_LMS: Matrix = [
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
];
const LMS_TO_OKLAB: Matrix = [
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
];

/// Mirrors `Colors` in color.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Colors {
    srgb_to_lms: [[f32; 4]; 3],
    lms_to_lab: [[f32; 4]; 3],
    lab_to_lms: [[f32; 4]; 3],
    lms_to_srgb: [[f32; 4]; 3],
    /// Start, hue, strength, stops.
    bands: [[f32; 4]; 9],
    /// Push along a and b, stops, nothing.
    zones: [[f32; 4]; 4],
    first_band: f32,
    use_mixer: u32,
    vibrance: f32,
    vibrance_reach: f32,
    strength: f32,
    middle: f32,
    sharpness: f32,
    unused: f32,
}

/// None if no slider here is in use, which leaves colours exactly as they are.
pub(crate) fn colors(tone: &ToneSettings, look: &LookSettings) -> Option<Colors> {
    let zones = [
        (look.shadow_hue, look.shadow_sat, look.shadow_lum),
        (look.midtone_hue, look.midtone_sat, look.midtone_lum),
        (look.highlight_hue, look.highlight_sat, look.highlight_lum),
        (look.global_hue, look.global_sat, look.global_lum),
    ];
    let use_mixer = [look.hue, look.saturation, look.luminance]
        .as_flattened()
        .iter()
        .any(|value| *value != 0.0);
    let used = use_mixer
        || [tone.vibrance, tone.saturation, tone.dehaze] != [0.0; 3]
        || zones.iter().any(|(_, sat, lum)| *sat != 0.0 || *lum != 0.0);
    if !used {
        return None;
    }

    let up = if tone.saturation > 0.0 {
        PROFILE.number("saturation_up")
    } else {
        1.0
    };
    let saturation = 1.0 + tone.saturation / 100.0 * up;
    let dehaze = 1.0 + tone.dehaze / 100.0 * PROFILE.number("dehaze_chroma");
    let [vibrance, reach] = [0, 1].map(|index| PROFILE.table("vibrance")[index]);
    let grade = PROFILE.table("grade");
    let grade_lum = PROFILE.number("grade_lum");
    Some(Colors {
        srgb_to_lms: columns(&SRGB_TO_LMS),
        lms_to_lab: columns(&LMS_TO_OKLAB),
        lab_to_lms: columns(&invert(&LMS_TO_OKLAB)),
        lms_to_srgb: columns(&invert(&SRGB_TO_LMS)),
        bands: std::array::from_fn(|index| band(look, index)),
        zones: std::array::from_fn(|index| {
            let (hue, sat, lum) = zones[index];
            let push = sat / 100.0 * f64::from(grade[index]);
            let [a, b] = hue_direction(hue).map(|part| (part * push) as f32);
            [a, b, (lum / 100.0 * grade_lum) as f32, 0.0]
        }),
        first_band: PROFILE.table("band_centres")[0],
        use_mixer: use_mixer.into(),
        vibrance: (tone.vibrance / 100.0) as f32 * vibrance,
        vibrance_reach: reach.max(0.02),
        strength: (saturation * dehaze) as f32,
        middle: (0.5 - look.grade_balance / 100.0 * 0.25) as f32,
        sharpness: (14.0 - look.grade_blending / 100.0 * 10.0) as f32,
        unused: 0.0,
    })
}

fn band(look: &LookSettings, index: usize) -> [f32; 4] {
    let centres = PROFILE.table("band_centres");
    let (band, turns) = (index % 8, (index / 8) as f32);
    let fitted = |name: &str| f64::from(PROFILE.table(name)[band]);
    let saturation = look.saturation[band] / 100.0;
    let strength = if saturation > 0.0 {
        fitted("band_sat_up")
    } else {
        fitted("band_sat_down")
    };
    [
        centres[band] - centres[0] + turns,
        (look.hue[band] / 100.0 * fitted("band_hue")) as f32,
        (1.0 + saturation * strength) as f32,
        (look.luminance[band] / 100.0 * fitted("band_lum")) as f32,
    ]
}

/// Which way in OKLab an on-screen hue lies, as a step of length 1 along a and b.
fn hue_direction(degrees: f64) -> [f64; 2] {
    let sixths = degrees.rem_euclid(360.0) / 60.0;
    // How far each channel is from full, going round the colour wheel.
    let rgb = [0.0, 4.0, 2.0].map(|offset| {
        let encoded = (((sixths + offset) % 6.0 - 3.0).abs() - 1.0).clamp(0.0, 1.0);
        if encoded <= 0.04045 {
            encoded / 12.92
        } else {
            ((encoded + 0.055) / 1.055).powf(2.4)
        }
    });
    let apply = |matrix: &Matrix, color: [f64; 3]| {
        matrix.map(|row| row.iter().zip(color).map(|(a, b)| a * b).sum::<f64>())
    };
    let [_, a, b] = apply(&LMS_TO_OKLAB, apply(&SRGB_TO_LMS, rgb).map(f64::cbrt));
    [a / a.hypot(b), b / a.hypot(b)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hues_lie_where_oklab_puts_them() {
        // Published OKLab hue angles of red, green and blue.
        for (degrees, angle) in [
            (0.0, 29.23),
            (120.0, 142.50),
            (240.0, 264.05),
            (360.0, 29.23),
        ] {
            let [a, b] = hue_direction(degrees);
            let ours = b.atan2(a).to_degrees().rem_euclid(360.0);
            assert!((ours - angle).abs() < 0.05, "{degrees}: {ours}");
        }
    }

    #[test]
    fn untouched_sliders_need_no_colour_work() {
        let mut look = LookSettings::default();
        assert!(colors(&ToneSettings::default(), &look).is_none());
        look.shadow_hue = 200.0; // a hue without saturation does nothing
        assert!(colors(&ToneSettings::default(), &look).is_none());
        look.luminance[7] = -1.0;
        assert!(colors(&ToneSettings::default(), &look).is_some());
    }
}
