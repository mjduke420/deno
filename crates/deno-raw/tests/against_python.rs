//! Decodes the reference photos and compares them with what the Python version got.

use deno_raw::{Turn, read};
use rayon::prelude::*;

/// How tones are spaced on screen, so that a difference counts for what it looks like.
fn encode(linear: f32) -> f32 {
    if linear <= 0.0031308 {
        linear * 12.92
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    }
}

#[test]
#[ignore = "needs the recorded references: see tests/reference/README.md"]
fn half_size_decodes_match() {
    let mut worst = 0.0_f64;
    let mut portraits = 0;
    let mut wrong = Vec::new();
    for reference in deno_reference::with_photos() {
        let photo = read(&reference.info.path).unwrap();
        let expected = reference.pixels("decode_small.npy");
        let half = photo.half_size();
        assert_eq!(
            (half.width * 2, half.height * 2),
            (reference.info.width, reference.info.height),
            "{}",
            reference.name
        );
        let small = half.reduced(expected.width, expected.height);

        let differences: Vec<f32> = small
            .pixels
            .as_flattened()
            .par_iter()
            .zip(&expected.values)
            .map(|(ours, theirs)| (encode(*ours) - encode(*theirs)) * 255.0)
            .collect();
        let count = differences.len() as f64;
        let mean = differences.iter().map(|d| f64::from(d.abs())).sum::<f64>() / count;
        let shift = differences.iter().map(|d| f64::from(*d)).sum::<f64>() / count;
        let most = differences
            .iter()
            .fold(0.0_f32, |most, d| most.max(d.abs()));
        println!(
            "{:<14} mean {mean:.4}  shift {shift:+.4}  most {most:.2}",
            reference.name
        );
        worst = worst.max(mean);
        portraits += usize::from(matches!(photo.turn, Turn::Left | Turn::Right));

        let info = &reference.info;
        let same = |ours: Option<f64>, theirs: Option<f64>| match (ours, theirs) {
            (Some(ours), Some(theirs)) => (ours - theirs).abs() < theirs * 1e-3,
            (ours, theirs) => ours == theirs,
        };
        let data = &photo.metadata;
        if data.lens_model != info.lens_model
            || !same(data.iso, info.iso)
            || !same(data.aperture, info.aperture)
            || !same(data.focal_length_mm, info.focal_length_mm)
        {
            wrong.push(format!("{}: {data:?} is not {info:?}", reference.name));
        }
    }
    assert!(portraits >= 4, "the set should include photos held upright");
    assert!(worst < 0.1, "off by {worst} levels of 255");
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
