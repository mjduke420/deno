//! What each control must and must not do, whatever the fitted numbers are. Ported from the
//! Python version's `tests/test_develop_engine.py`.

mod common;

use common::{CARD, correct_lens, develop, upload};
use deno_core::settings::{Curve, EditState, LensSettings, LookSettings, ToneSettings};
use deno_engine::{Lens, Photo, Stage};

const SIZE: usize = 8;

/// The value halfway up an evenly coloured photo.
fn flat(color: [f32; 3], edits: &EditState) -> [f32; 3] {
    let values = color.repeat(SIZE * SIZE);
    let out = develop(
        Stage::Finished,
        &upload(SIZE, SIZE, 1.0, &values),
        &edits.tone,
        &edits.look,
    );
    let middle = (SIZE / 2 * SIZE + SIZE / 2) * 3;
    [out[middle], out[middle + 1], out[middle + 2]]
}

/// Greys from black to white, evenly spaced to the eye, developed one at a time.
fn greys(edits: &EditState) -> Vec<f32> {
    (0..=40)
        .map(|step| flat([(step as f32 / 40.0).powf(2.2); 3], edits)[1])
        .collect()
}

fn toned(change: impl FnOnce(&mut ToneSettings)) -> EditState {
    let mut edits = EditState::default();
    change(&mut edits.tone);
    edits
}

fn looked(change: impl FnOnce(&mut LookSettings)) -> EditState {
    let mut edits = EditState::default();
    change(&mut edits.look);
    edits
}

fn assert_rising(levels: &[f32], what: &str) {
    for two in levels.windows(2) {
        assert!(two[1] - two[0] >= -2e-3, "{what}: {levels:?}");
    }
}

#[test]
fn no_slider_reverses_tones() {
    for amount in [-100.0, 100.0] {
        let each = [
            ("contrast", toned(|tone| tone.contrast = amount)),
            ("highlights", toned(|tone| tone.highlights = amount)),
            ("shadows", toned(|tone| tone.shadows = amount)),
            ("whites", toned(|tone| tone.whites = amount)),
            ("blacks", toned(|tone| tone.blacks = amount)),
            ("dehaze", toned(|tone| tone.dehaze = amount)),
            ("curve shadows", looked(|look| look.curve_shadows = amount)),
            ("curve darks", looked(|look| look.curve_darks = amount)),
            ("curve lights", looked(|look| look.curve_lights = amount)),
            (
                "curve highlights",
                looked(|look| look.curve_highlights = amount),
            ),
        ];
        for (name, edits) in each {
            assert_rising(&greys(&edits), &format!("{name} at {amount}"));
        }
    }
}

#[test]
fn all_sliders_at_once_still_do_not_reverse_tones() {
    for signs in [
        [1.0, -1.0, 1.0, 1.0, -1.0, 1.0],
        [-1.0, 1.0, -1.0, -1.0, 1.0, -1.0],
        [1.0; 6],
    ] {
        let edits = toned(|tone| {
            let [contrast, highlights, shadows, whites, blacks, dehaze] =
                signs.map(|sign| sign * 100.0);
            *tone = ToneSettings {
                contrast,
                highlights,
                shadows,
                whites,
                blacks,
                dehaze,
                ..Default::default()
            };
        });
        assert_rising(&greys(&edits), &format!("{signs:?}"));
    }
}

#[test]
fn sliders_move_the_way_their_names_say() {
    type Set = fn(&mut ToneSettings, f64);
    let sliders: [(&str, f32, f64, Set); 5] = [
        ("exposure", 0.4, 1.0, |tone, x| tone.exposure = x),
        ("whites", 0.8, 60.0, |tone, x| tone.whites = x),
        ("blacks", 0.15, 60.0, |tone, x| tone.blacks = x),
        ("shadows", 0.25, 60.0, |tone, x| tone.shadows = x),
        ("highlights", 0.8, 60.0, |tone, x| tone.highlights = x),
    ];
    for (name, level, reach, set) in sliders {
        let [down, still, up] = [-reach, 0.0, reach]
            .map(|x| flat([level.powf(2.2); 3], &toned(|tone| set(tone, x)))[1]);
        assert!(down < still && still < up, "{name}: {down} {still} {up}");
    }
}

#[test]
fn a_warmer_temperature_warms_the_photo() {
    let warmth = |kelvin| {
        let [red, _, blue] = flat([0.2; 3], &toned(|tone| tone.temperature = kelvin));
        red - blue
    };
    assert!(warmth(4000.0) < warmth(5500.0) && warmth(5500.0) < warmth(8000.0));
}

#[test]
fn black_stays_black_with_shadows_up() {
    let black = flat([0.0; 3], &toned(|tone| tone.shadows = 100.0));
    assert!(black.into_iter().all(|value| value < 0.02), "{black:?}");
}

/// An on-screen colour as the linear ProPhoto a photo would hold.
fn on_screen(color: [f32; 3]) -> [f32; 3] {
    let linear = color.map(|value| ((value + 0.055) / 1.055).powf(2.4));
    [
        [0.52927, 0.33008, 0.14061],
        [0.09837, 0.87346, 0.02816],
        [0.01688, 0.11767, 0.86544],
    ]
    .map(|row: [f32; 3]| row.iter().zip(linear).map(|(a, b)| a * b).sum())
}

/// How far a colour is from grey.
fn spread(color: [f32; 3]) -> f32 {
    color.into_iter().fold(0.0, f32::max) - color.into_iter().fold(1.0, f32::min)
}

/// Position on the colour wheel, in turns.
fn hue([red, green, blue]: [f32; 3]) -> f32 {
    (3.0_f32.sqrt() * (green - blue))
        .atan2(2.0 * red - green - blue)
        .rem_euclid(std::f32::consts::TAU)
        / std::f32::consts::TAU
}

/// A pure example of each mixer colour, from red to magenta.
const EXAMPLES: [[f32; 3]; 8] = [
    [1.0, 0.0, 0.0],
    [1.0, 0.5, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 1.0, 1.0],
    [0.0, 0.0, 1.0],
    [0.5, 0.0, 1.0],
    [1.0, 0.0, 1.0],
];

fn only(band: usize, value: f64) -> [f64; 8] {
    std::array::from_fn(|index| if index == band { value } else { 0.0 })
}

#[test]
fn colour_strength_sliders_go_the_right_way() {
    type Set = fn(&mut EditState, f64);
    let muted = [0.55, 0.4, 0.35];
    let sliders: [(&str, [f32; 3], Set); 5] = [
        ("saturation", muted, |edits, x| edits.tone.saturation = x),
        ("vibrance", muted, |edits, x| edits.tone.vibrance = x),
        ("red", [0.7, 0.4, 0.4], |edits, x| edits.look.red_sat = x),
        ("green", [0.4, 0.7, 0.4], |edits, x| {
            edits.look.green_sat = x
        }),
        ("blue", [0.4, 0.4, 0.7], |edits, x| edits.look.blue_sat = x),
    ];
    for (name, color, set) in sliders {
        let [down, still, up] = [-60.0, 0.0, 60.0].map(|x| {
            let mut edits = EditState::default();
            set(&mut edits, x);
            spread(flat(on_screen(color), &edits))
        });
        assert!(down < still && still < up, "{name}: {down} {still} {up}");
    }
}

#[test]
fn saturation_all_the_way_down_is_black_and_white() {
    let edits = toned(|tone| tone.saturation = -100.0);
    assert!(spread(flat(on_screen([0.8, 0.3, 0.2]), &edits)) < 0.01);
}

#[test]
fn greys_stay_as_grey_as_the_camera_profile_leaves_them() {
    let mut edits = looked(|look| {
        look.red_hue = 60.0;
        look.green_sat = -50.0;
        look.blue_hue = -40.0;
        look.hue = [100.0; 8];
    });
    edits.tone.contrast = 40.0;
    for step in 0..=20 {
        let grey = on_screen([step as f32 / 20.0; 3]);
        let before = spread(flat(grey, &toned(|tone| tone.contrast = 40.0)));
        let after = spread(flat(grey, &edits));
        assert!(after < before + 0.01, "{step}: {before} became {after}");
    }
}

#[test]
fn mixer_hue_moves_each_colour_towards_the_next() {
    for (band, example) in EXAMPLES.into_iter().enumerate() {
        let color = on_screen(example.map(|value| value * 0.4 + 0.3));
        let before = hue(flat(color, &EditState::default()));
        let after = hue(flat(color, &looked(|look| look.hue = only(band, 60.0))));
        let turned = (after - before + 0.5).rem_euclid(1.0) - 0.5;
        assert!(turned > 0.0 && turned < 0.2, "{band}: {before} to {after}");
    }
}

#[test]
fn each_mixer_colour_is_reached_by_its_own_slider() {
    for (band, example) in EXAMPLES.into_iter().enumerate() {
        let color = on_screen(example.map(|value| value * 0.6 + 0.2));
        let left: Vec<f32> = (0..8)
            .map(|slider| {
                let edits = looked(|look| look.saturation = only(slider, -100.0));
                spread(flat(color, &edits))
            })
            .collect();
        let most = (0..8).min_by(|&a, &b| left[a].total_cmp(&left[b]));
        assert_eq!(most, Some(band), "{left:?}");
    }
}

#[test]
fn mixer_luminance_moves_brightness() {
    let green = on_screen([0.4, 0.7, 0.4]);
    let [down, up] =
        [-60.0, 60.0].map(|x| flat(green, &looked(|look| look.luminance = only(3, x)))[1]);
    assert!(down < up - 0.05, "{down} {up}");
}

#[test]
fn grading_tints_the_zone_it_names() {
    let edits = looked(|look| {
        look.shadow_hue = 240.0;
        look.shadow_sat = 60.0;
    });
    let blueness = |level: f32| {
        let [after, before] = [&edits, &EditState::default()].map(|edits| {
            let [red, _, blue] = flat(on_screen([level; 3]), edits);
            blue - red
        });
        after - before
    };
    let (dark, light) = (blueness(0.1), blueness(0.9));
    assert!(dark > 0.03 && light.abs() < 0.02, "{dark} {light}");
}

/// Black has no hue to work out, which must not end in anything but a number.
#[test]
fn black_and_white_survive_every_colour_slider() {
    let mut edits = looked(|look| {
        look.hue = [100.0; 8];
        look.saturation = [100.0; 8];
        look.luminance = [100.0; 8];
        look.global_sat = 100.0;
        look.global_lum = 100.0;
    });
    edits.tone.vibrance = 100.0;
    edits.tone.saturation = 100.0;
    edits.tone.dehaze = 100.0;
    for (level, expected) in [(0.0, 0.0), (1.0, 1.0)] {
        for value in flat([level; 3], &edits) {
            assert!((value - expected).abs() < 0.05, "{level} became {value}");
        }
    }
}

#[test]
fn a_channel_curve_only_moves_its_channel() {
    let bump = Curve::new([(0.0, 0.0), (128.0, 170.0), (255.0, 255.0)]).unwrap();
    let grey = [0.2; 3];
    let plain = flat(grey, &EditState::default());
    let red = flat(grey, &looked(|look| look.curve_red = bump));
    assert!(red[0] > plain[0] + 0.05, "{red:?} against {plain:?}");
    assert!(red[0] > red[1] && red[0] > red[2]);
}

#[test]
fn clarity_deepens_an_edge_and_leaves_flat_areas_alone() {
    let (width, height) = (300, 200);
    let values: Vec<f32> = (0..width * height)
        .flat_map(|n| [if n % width < 150 { 0.1 } else { 0.25 }; 3])
        .collect();
    let step = |clarity| {
        let tone = ToneSettings {
            clarity,
            ..Default::default()
        };
        let out = develop(
            Stage::Finished,
            &upload(width, height, 1.0, &values),
            &tone,
            &LookSettings::default(),
        );
        let at = |x: usize| out[(100 * width + x) * 3 + 1];
        (at(150) - at(149), at(20))
    };
    let (soft, normal, crisp) = (step(-80.0), step(0.0), step(80.0));
    assert!(soft.0 < normal.0 && normal.0 < crisp.0);
    assert!((soft.1 - normal.1).abs() < 0.003 && (crisp.1 - normal.1).abs() < 0.003);
}

/// Made at half size, a photo must look like the full one made smaller.
#[test]
fn a_preview_predicts_the_export() {
    let (width, height) = (1800, 1200);
    let scene: Vec<f32> = (0..width * height)
        .flat_map(|n| {
            let (x, y) = ((n % width) as f32, (n / width) as f32);
            let grey = 0.4 + 0.3 * (x / 140.0).sin() * (y / 110.0).cos();
            [grey, grey * 0.8, grey * 0.6].map(|value| value.powf(2.2))
        })
        .collect();
    let halved = |values: &[f32]| -> Vec<f32> {
        (0..width / 2 * height / 2)
            .flat_map(|n| {
                let (x, y) = (n % (width / 2) * 2, n / (width / 2) * 2);
                [0, 1, 2].map(|channel| {
                    [(0, 0), (1, 0), (0, 1), (1, 1)]
                        .map(|(right, down)| values[((y + down) * width + x + right) * 3 + channel])
                        .iter()
                        .sum::<f32>()
                        / 4.0
                })
            })
            .collect()
    };
    let tone = ToneSettings {
        shadows: 60.0,
        highlights: -60.0,
        clarity: 30.0,
        texture: 30.0,
        dehaze: 20.0,
        vibrance: 30.0,
        ..Default::default()
    };
    let look = LookSettings {
        hue: [20.0; 8],
        midtone_sat: 20.0,
        ..Default::default()
    };
    let export = halved(&develop(
        Stage::Finished,
        &upload(width, height, 1.0, &scene),
        &tone,
        &look,
    ));
    let preview = develop(
        Stage::Finished,
        &upload(width / 2, height / 2, 0.5, &halved(&scene)),
        &tone,
        &look,
    );
    for (export, preview) in export.iter().zip(&preview) {
        assert!(
            (export - preview).abs() < 0.03,
            "{export} against {preview}"
        );
    }
}

#[test]
fn a_photo_too_large_for_the_card_is_an_error_not_a_crash() {
    let (gpu, engine) = &*CARD;
    let pixels = gpu.upload("photo", &[0.5; SIZE * SIZE * 3]);
    let huge = Photo {
        width: 60_000,
        height: 60_000,
        scale: 1.0,
        pixels: pixels.clone(),
    };
    let edits = EditState::default();
    assert!(
        engine
            .develop(gpu, &huge, &edits.tone, &edits.look)
            .is_err()
    );
    // And the card is still good for the next one.
    let small = Photo {
        width: SIZE as u32,
        height: SIZE as u32,
        scale: 1.0,
        pixels,
    };
    let developed = engine
        .develop(gpu, &small, &edits.tone, &edits.look)
        .unwrap();
    assert!(gpu.read(&developed.pixels).unwrap()[0] > 0.3);
}

// ---------- detail ----------

/// Repeatable noise, about -1..1.
fn noise(count: usize) -> Vec<f32> {
    let mut state = 0x2545_f491_u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state as f32 / u32::MAX as f32 * 2.0 - 1.0
    };
    (0..count).map(|_| next()).collect()
}

fn deviation(values: &[f32]) -> f32 {
    let mean = values.iter().sum::<f32>() / values.len() as f32;
    (values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f32>()
        / values.len() as f32)
        .sqrt()
}

#[test]
fn sharpening_steepens_edges_and_masking_spares_flat_areas() {
    let side = 64;
    let grain = noise(side * side);
    let values: Vec<f32> = (0..side * side)
        .flat_map(|n| [if n % side < 32 { 0.08 } else { 0.25 } * (1.0 + 0.04 * grain[n]); 3])
        .collect();
    let photo = upload(side, side, 1.0, &values);
    let measure = |amount, masking| {
        let look = LookSettings {
            sharpen_amount: amount,
            sharpen_masking: masking,
            ..Default::default()
        };
        let out = develop(Stage::Finished, &photo, &ToneSettings::default(), &look);
        let at = |x: usize, y: usize| out[(y * side + x) * 3 + 1];
        let step: f32 = (0..side).map(|y| at(32, y) - at(31, y)).sum();
        let flat: Vec<f32> = (0..side)
            .flat_map(|y| (5..25).map(move |x| (x, y)))
            .map(|(x, y)| at(x, y))
            .collect();
        (step, deviation(&flat))
    };
    let (soft, sharp, masked) = (measure(0.0, 0.0), measure(80.0, 0.0), measure(80.0, 80.0));
    assert!(sharp.0 > soft.0 && masked.0 > soft.0);
    assert!(sharp.1 > 1.2 * soft.1 && masked.1 < 1.05 * soft.1);
}

fn colour_noise_reduced(side: usize, values: &[f32]) -> Vec<f32> {
    let photo = upload(side, side, 1.0, values);
    let edits = EditState::default();
    develop(Stage::ColorNoise, &photo, &edits.tone, &edits.look)
}

#[test]
fn colour_noise_goes_and_brightness_stays() {
    let side = 96;
    let values: Vec<f32> = noise(side * side * 3)
        .iter()
        .map(|value| 0.2 + 0.035 * value)
        .collect();
    let out = colour_noise_reduced(side, &values);
    let color =
        |values: &[f32]| deviation(&values.chunks(3).map(|p| p[0] - p[2]).collect::<Vec<_>>());
    let brightness = |values: &[f32]| {
        deviation(
            &values
                .chunks(3)
                .map(|p| 0.288 * p[0].sqrt() + 0.712 * p[1].sqrt())
                .collect::<Vec<_>>(),
        )
    };
    assert!(color(&out) < 0.4 * color(&values));
    assert!((brightness(&out) / brightness(&values) - 1.0).abs() < 0.01);
}

#[test]
fn colour_noise_reduction_keeps_colour_edges() {
    let side = 64;
    let values: Vec<f32> = (0..side * side)
        .flat_map(|n| {
            if n % side < 32 {
                [0.4, 0.1, 0.1]
            } else {
                [0.1, 0.15, 0.4]
            }
        })
        .collect();
    for (before, after) in values.iter().zip(colour_noise_reduced(side, &values)) {
        assert!((before - after).abs() < 0.06, "{before} became {after}");
    }
}

// ---------- lens ----------

fn lens_applied(
    width: usize,
    height: usize,
    scale: f64,
    values: &[f32],
    lens: &Lens,
    settings: &LensSettings,
) -> Vec<f32> {
    let photo = upload(width, height, scale, values);
    CARD.0
        .read(&correct_lens(&photo, lens, settings).pixels)
        .unwrap()
}

#[test]
fn an_unknown_lens_and_untouched_sliders_change_nothing() {
    let values = noise(40 * 30 * 3);
    let out = lens_applied(
        40,
        30,
        1.0,
        &values,
        &Lens::default(),
        &LensSettings::default(),
    );
    assert_eq!(out, values);
}

#[test]
fn a_known_lens_gets_its_corners_brightened_unless_switched_off() {
    let lens = Lens {
        model: Some("RF50mm F1.8 STM".into()),
        focal_length_mm: Some(50.0),
        aperture: Some(1.8),
    };
    let values = vec![0.3; 90 * 60 * 3];
    let out = lens_applied(90, 60, 1.0, &values, &lens, &LensSettings::default());
    let middle = (30 * 90 + 45) * 3;
    assert!(
        (out[middle] - 0.3).abs() < 0.001 && out[0] > 0.33,
        "{} {}",
        out[middle],
        out[0]
    );
    let off = LensSettings {
        use_profile: false,
        ..Default::default()
    };
    assert_eq!(lens_applied(90, 60, 1.0, &values, &lens, &off), values);
}

#[test]
fn the_vignetting_slider_moves_corners_and_not_the_middle() {
    let values = vec![0.5; 64 * 64 * 3];
    let corner_and_middle = |vignetting| {
        let settings = LensSettings {
            vignetting,
            ..Default::default()
        };
        let out = lens_applied(64, 64, 1.0, &values, &Lens::default(), &settings);
        assert!(out.iter().all(|value| *value >= 0.0));
        (out[(2 * 64 + 2) * 3], out[(32 * 64 + 32) * 3])
    };
    let (dark, bright) = (corner_and_middle(-100.0), corner_and_middle(100.0));
    assert!(dark.0 < 0.5 && bright.0 > 0.5);
    assert!((dark.1 - 0.5).abs() < 1e-4 && (bright.1 - 0.5).abs() < 1e-4);
}

/// The shift is in pixels of the full photo, so a preview at half size needs half of it.
#[test]
fn removing_colour_fringes_moves_red_and_blue_apart_and_shrinks_with_the_preview() {
    let (width, height) = (200, 100);
    let ramp: Vec<f32> = (0..width * height)
        .flat_map(|n| [(n % width) as f32 / width as f32; 3])
        .collect();
    let settings = LensSettings {
        remove_chromatic_aberration: true,
        ..Default::default()
    };
    let shifts = |scale| {
        let out = lens_applied(width, height, scale, &ramp, &Lens::default(), &settings);
        let i = (50 * width + 180) * 3;
        [0, 1, 2].map(|channel| out[i + channel] - ramp[i + channel])
    };
    let (full, half) = (shifts(1.0), shifts(0.5));
    assert!(full[0] < 0.0 && full[1] == 0.0 && full[2] > 0.0, "{full:?}");
    assert!((half[0] * 2.0 / full[0] - 1.0).abs() < 0.05);
}

// ---------- the way to the screen ----------

#[test]
fn smaller_copies_average_what_each_pixel_covers() {
    let values = noise(61 * 43 * 3);
    let photo = upload(61, 43, 1.0, &values);
    let (gpu, engine) = &*CARD;
    let small = engine.reduced(gpu, &photo, 17, 12).unwrap();
    assert_eq!((small.width, small.height), (17, 12));
    assert!((small.scale - 17.0 / 61.0).abs() < 1e-9);
    let expected = deno_raw::Image {
        width: 61,
        height: 43,
        pixels: values.as_chunks().0.to_vec(),
    }
    .reduced(17, 12);
    let ours = gpu.read(&small.pixels).unwrap();
    for (ours, expected) in ours.iter().zip(expected.pixels.as_flattened()) {
        assert!((ours - expected).abs() < 1e-3, "{ours} is not {expected}");
    }
    let same = engine.reduced(gpu, &photo, 500, 500).unwrap();
    assert_eq!((same.width, same.height), (61, 43)); // never larger
}

#[test]
fn the_texture_holds_the_photos_pixels() {
    let (width, height) = (70, 9); // rows that need padding
    let values: Vec<f32> = (0..width * height * 3)
        .map(|n| (n % 256) as f32 / 255.0)
        .collect();
    let (gpu, engine) = &*CARD;
    let texture = engine
        .texture(gpu, &upload(width, height, 1.0, &values))
        .unwrap();
    let row = 512;
    let copy = gpu.numbers("copy", row / 4 * height);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &copy,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row as u32),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    gpu.queue.submit([encoder.finish()]);
    let bytes: Vec<u8> = bytemuck::pod_collect_to_vec(&gpu.read(&copy).unwrap());
    for (n, value) in values.iter().enumerate() {
        let (pixel, channel) = (n / 3, n % 3);
        let place = pixel / width * row + pixel % width * 4 + channel;
        assert_eq!(f32::from(bytes[place]), (value * 255.0).round());
    }
}

#[test]
fn tones_are_counted_as_the_screen_shows_them() {
    let (width, height) = (61, 43);
    let mut values: Vec<f32> = (0..width * height * 3)
        .map(|n| (n * 7 % 251 + 2) as f32 / 255.0)
        .collect();
    values[0] = -0.5; // two pixels that are black in one colour, and one that is white
    values[4] = 1.0 / 255.0;
    values[8] = 7.0;
    let (gpu, engine) = &*CARD;
    let counting = engine
        .count_tones(gpu, &upload(width, height, 1.0, &values))
        .unwrap();
    gpu.finish().unwrap();
    let tones = counting.tones(gpu).unwrap().unwrap();
    let mut expected = [const { [0_u32; 256] }; 3];
    for (n, value) in values.iter().enumerate() {
        expected[n % 3][(value.clamp(0.0, 1.0) * 255.0).round() as usize] += 1;
    }
    for (ours, expected) in tones.counts.iter().zip(&expected) {
        assert_eq!(ours[..], expected[..]);
    }
    let pixels = (width * height) as f64;
    assert_eq!((tones.crushed, tones.blown), (2.0 / pixels, 1.0 / pixels));
}
