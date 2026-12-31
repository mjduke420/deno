//! Every stage of the engine against recorded renders: see crates/deno-reference/README.md.

mod common;

use common::{CARD, correct_lens, develop, upload};
use deno_core::settings::{Curve, EditState, LensSettings};
use deno_engine::{Lens, Photo, Stage};
use deno_reference::{Pixels, Reference};

/// Mean and largest difference, in levels of 255.
fn difference(
    ours: impl Iterator<Item = f32>,
    theirs: impl ExactSizeIterator<Item = f32>,
) -> (f64, f32) {
    let (mut sum, mut most, mut count) = (0.0_f64, 0.0_f32, 0);
    let expected = theirs.len();
    for (ours, theirs) in ours.zip(theirs) {
        let off = (ours - theirs).abs();
        assert!(off.is_finite(), "{ours} against {theirs}");
        sum += f64::from(off);
        most = most.max(off);
        count += 1;
    }
    assert_eq!(count, expected);
    (sum / count as f64, most)
}

/// Against a finished 8-bit render.
fn finished_difference(ours: &[f32], theirs: &Pixels) -> (f64, f32) {
    let rounded = ours.iter().map(|value| (value * 255.0 + 0.5).floor());
    difference(rounded, theirs.values.iter().copied())
}

fn small(reference: &Reference, file: &str) -> Photo {
    let input = reference.pixels(file);
    upload(
        input.width,
        input.height,
        reference.info.pixel_scale,
        &input.values,
    )
}

#[test]
#[ignore = "needs the recorded references: see crates/deno-reference/README.md"]
fn stages_match() {
    let mut worst = 0.0_f64;
    for reference in deno_reference::all() {
        let edits = EditState::from_json(Some(&reference.info.edits.to_string()));
        let photo = small(&reference, "decode_small.npy");
        let mut line = String::new();
        for (stage, file) in [
            (Stage::ColorNoise, "00_color_noise"),
            (Stage::Profile, "02_profile"),
            (Stage::Clarity, "04_local_contrast"),
            (Stage::Texture, "05_local_contrast"),
            (Stage::Curves, "07_tone_curve"),
            (Stage::Color, "09_before_sharpening"),
        ] {
            let mut look = edits.look.clone();
            if stage == Stage::Curves {
                // Recorded before the red, green and blue curves, which come in the same step here.
                look.curve_red = Curve::default();
                look.curve_green = Curve::default();
                look.curve_blue = Curve::default();
            }
            let expected = reference.pixels(&format!("stages/{file}.npy"));
            let ours = develop(stage, &photo, &edits.tone, &look);
            let (mean, most) = difference(
                ours.iter().map(|value| value * 255.0),
                expected.values.iter().map(|value| value * 255.0),
            );
            line += &format!("  {stage:?} {mean:.4} ({most:.2})");
            worst = worst.max(mean);
        }
        for (name, edits) in [("default", &EditState::default()), ("edited", &edits)] {
            let ours = develop(Stage::Finished, &photo, &edits.tone, &edits.look);
            let expected = reference.pixels(&format!("{name}_small.npy"));
            let (mean, most) = finished_difference(&ours, &expected);
            line += &format!("  {name} {mean:.4} ({most:.0})");
            worst = worst.max(mean);
        }
        println!("{:<14}{line}", reference.name);
    }
    assert!(worst < 0.1, "off by {worst} levels of 255");
}

#[test]
#[ignore = "needs the recorded references: see crates/deno-reference/README.md"]
fn every_control_matches_at_both_ends() {
    let (mut worst, mut compared) = (0.0_f64, 0);
    for reference in deno_reference::all() {
        let photo = small(&reference, "decode_small.npy");
        for name in reference.list("sliders") {
            let mut edits =
                EditState::from_json(Some(&reference.text(&format!("sliders/{name}.json"))));
            // Recorded without the lens's profile, so an unknown lens here.
            let straight = correct_lens(&photo, &Lens::default(), &edits.lens);
            let mut compare = |folder: &str, edits: &EditState| {
                let ours = develop(Stage::Finished, &straight, &edits.tone, &edits.look);
                let expected = reference.pixels(&format!("{folder}/{name}.npy"));
                let (mean, most) = finished_difference(&ours, &expected);
                if mean > 0.02 {
                    println!(
                        "{} {folder}/{name}: mean {mean:.4}, most {most}",
                        reference.name
                    );
                }
                worst = worst.max(mean);
                compared += 1;
            };
            compare("sliders", &edits);
            if edits.lens == LensSettings::default() {
                edits.look.sharpen_amount = 0.0;
                edits.look.color_noise = 0.0;
                compare("sliders_no_detail", &edits);
            }
        }
    }
    println!("{compared} renders, the worst {worst:.4} levels off on average");
    assert_eq!(compared, 3 * (140 + 135));
    assert!(worst < 0.2);
}

#[test]
#[ignore = "needs the recorded references: see crates/deno-reference/README.md"]
fn full_size_matches_from_the_same_decode() {
    let mut worst = 0.0_f64;
    for reference in deno_reference::all() {
        let info = &reference.info;
        let input = reference.pixels("decode_full.npy");
        let linear: Vec<f32> = input.values.iter().map(|value| value / 65535.0).collect();
        let lens = Lens {
            model: info.lens_model.clone(),
            focal_length_mm: info.focal_length_mm,
            aperture: info.aperture,
        };
        assert!(lens.has_profile(), "{lens:?}");
        let edits = EditState::from_json(Some(&info.edits.to_string()));
        let photo = upload(input.width, input.height, 1.0, &linear);
        let straight = correct_lens(&photo, &lens, &edits.lens);

        let ours = CARD.0.read(&straight.pixels).unwrap();
        let expected = reference.pixels("lens_full.npy");
        let (mean, most) = difference(
            ours.iter().map(|value| value.min(1.0) * 255.0),
            expected.values.iter().map(|value| value / 257.0),
        );
        let mut line = format!("  lens {mean:.4} ({most:.2})");
        worst = worst.max(mean);
        for (name, edits) in [("default", &EditState::default()), ("edited", &edits)] {
            let ours = develop(Stage::Finished, &straight, &edits.tone, &edits.look);
            let expected = reference.pixels(&format!("{name}_full.npy"));
            let (mean, most) = finished_difference(&ours, &expected);
            line += &format!("  {name} {mean:.4} ({most:.0})");
            worst = worst.max(mean);
        }
        println!("{:<14}{line}", reference.name);
    }
    assert!(worst < 0.2, "off by {worst} levels of 255");
}
