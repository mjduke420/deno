//! Every stage of the engine against what the Python version recorded.

mod common;

use common::develop;
use deno_core::settings::{Curve, EditState};
use deno_engine::Stage;

/// Mean and largest difference, in levels of 255.
fn difference(ours: impl Iterator<Item = f32>, theirs: &[f32]) -> (f64, f32) {
    let (mut sum, mut most, mut count) = (0.0_f64, 0.0_f32, 0);
    for (ours, theirs) in ours.zip(theirs) {
        let off = (ours - theirs).abs();
        assert!(off.is_finite(), "{ours} against {theirs}");
        sum += f64::from(off);
        most = most.max(off);
        count += 1;
    }
    assert_eq!(count, theirs.len());
    (sum / count as f64, most)
}

#[test]
#[ignore = "needs the recorded references: see tests/reference/README.md"]
fn stages_match() {
    let mut worst = 0.0_f64;
    for reference in deno_reference::all() {
        let mut edits = EditState::from_json(Some(&reference.info.edits.to_string()));
        // Recorded before the red, green and blue curves, which come in the same step here.
        edits.look.curve_red = Curve::default();
        edits.look.curve_green = Curve::default();
        edits.look.curve_blue = Curve::default();

        let input = reference.pixels("stages/00_color_noise.npy");
        let mut line = String::new();
        for (stage, file) in [
            (Stage::Profile, "02_profile"),
            (Stage::Clarity, "04_local_contrast"),
            (Stage::Texture, "05_local_contrast"),
            (Stage::Curves, "07_tone_curve"),
        ] {
            let expected = reference.pixels(&format!("stages/{file}.npy"));
            let ours = develop(
                stage,
                input.width,
                input.height,
                &input.values,
                &edits.tone,
                &edits.look,
            );
            let scaled: Vec<f32> = expected.values.iter().map(|value| value * 255.0).collect();
            let (mean, most) = difference(ours.iter().map(|value| value * 255.0), &scaled);
            line += &format!("  {stage:?} {mean:.4} (most {most:.2})");
            worst = worst.max(mean);
        }
        // Everything together, up to sharpening.
        let edits = EditState::from_json(Some(&reference.info.edits.to_string()));
        let ours = develop(
            Stage::Finished,
            input.width,
            input.height,
            &input.values,
            &edits.tone,
            &edits.look,
        );
        let expected = reference.pixels("stages/09_before_sharpening.npy");
        let scaled: Vec<f32> = expected.values.iter().map(|value| value * 255.0).collect();
        let (mean, most) = difference(ours.iter().map(|value| value * 255.0), &scaled);
        worst = worst.max(mean);
        println!(
            "{:<14}{line}  Finished {mean:.4} (most {most:.2})",
            reference.name
        );
    }
    assert!(worst < 0.1, "off by {worst} levels of 255");
}

#[test]
#[ignore = "needs the recorded references: see tests/reference/README.md"]
fn sliders_match_at_both_ends() {
    let (mut worst, mut compared) = (0.0_f64, 0);
    for reference in deno_reference::all() {
        for name in reference.list("sliders_no_detail") {
            let mut edits =
                EditState::from_json(Some(&reference.text(&format!("sliders/{name}.json"))));
            edits.look.sharpen_amount = 0.0;
            edits.look.color_noise = 0.0;
            let input = reference.pixels("decode_small.npy");
            let ours = develop(
                Stage::Finished,
                input.width,
                input.height,
                &input.values,
                &edits.tone,
                &edits.look,
            );
            let expected = reference.pixels(&format!("sliders_no_detail/{name}.npy"));
            let rounded = ours.iter().map(|value| (value * 255.0 + 0.5).floor());
            let (mean, most) = difference(rounded, &expected.values);
            if mean > 0.02 {
                println!("{} {name}: mean {mean:.4}, most {most}", reference.name);
            }
            worst = worst.max(mean);
            compared += 1;
        }
    }
    println!("{compared} renders, the worst {worst:.4} levels off on average");
    assert_eq!(compared, 3 * 135);
    assert!(worst < 0.1);
}
