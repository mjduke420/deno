//! Tone curves, worked out before any pixel is touched.
//!
//! Sliders act on the *slope* of one curve: each adds to its logarithm, and the curve is the
//! running sum. A slope made that way is always positive, so no combination of sliders can
//! reverse tones.

use deno_core::settings::{Curve, LookSettings, ToneSettings};

use crate::profile::PROFILE;

/// Control points of each slider's slope.
const KNOTS: usize = 24;
/// Samples in a slider curve, which runs to `TOP`: exposure can push tones past white.
const STEPS: usize = 512;
const TOP: f64 = 1.5;
/// Samples in a point curve, which runs to 1.
const POINT_STEPS: usize = 1024;

/// All curves one after the other, as the shaders expect them: regions, sliders, then the
/// master, red, green and blue point curves.
pub(crate) fn all(tone: &ToneSettings, look: &LookSettings) -> Vec<f32> {
    let regions = [tone.highlights, tone.shadows];
    let sliders = [
        tone.contrast,
        tone.whites,
        tone.blacks,
        tone.dehaze,
        look.curve_shadows,
        look.curve_darks,
        look.curve_lights,
        look.curve_highlights,
    ];
    let base: [f64; KNOTS] =
        std::array::from_fn(|knot| f64::from(PROFILE.table("base_slope")[knot]));
    let mut curves = slope_curve(&regions, "region", [0.0; KNOTS], 0.0);
    curves.extend(slope_curve(
        &sliders,
        "curve",
        base,
        PROFILE.number("base_mid"),
    ));
    for points in [
        &look.curve_master,
        &look.curve_red,
        &look.curve_green,
        &look.curve_blue,
    ] {
        curves.extend(point_curve(points, POINT_STEPS));
    }
    curves.into_iter().map(|value| value as f32).collect()
}

/// What a set of sliders does together, on top of `log_slope` and `middle`.
fn slope_curve(
    sliders: &[f64],
    table: &str,
    mut log_slope: [f64; KNOTS],
    mut middle: f64,
) -> Vec<f64> {
    let slopes = PROFILE.table(&format!("{table}_slope"));
    let middles = PROFILE.table(&format!("{table}_mid"));
    for (index, value) in sliders.iter().enumerate() {
        // Up and down are separate rows: Lightroom's are not mirror images.
        let row = index + if *value < 0.0 { sliders.len() } else { 0 };
        let amount = value / 100.0;
        for (knot, slope) in log_slope.iter_mut().enumerate() {
            *slope += amount * f64::from(slopes[row * KNOTS + knot]);
        }
        middle += amount * f64::from(middles[row]);
    }

    let mut sum = 0.0;
    let mut curve: Vec<f64> = (0..STEPS)
        .map(|step| {
            let position = step as f64 * (KNOTS - 1) as f64 / (STEPS - 1) as f64;
            let below = (position as usize).min(KNOTS - 2);
            let share = position - below as f64;
            let slope = log_slope[below] * (1.0 - share) + log_slope[below + 1] * share;
            if step > 0 {
                sum += slope.clamp(-4.0, 4.0).exp() * TOP / (STEPS - 1) as f64;
            }
            sum
        })
        .collect();
    // Middle grey is the fixed point, moved only by `middle`.
    let shift = 0.5 + middle - curve[(0.5 / TOP * (STEPS - 1) as f64).round() as usize];
    curve.iter_mut().for_each(|value| *value += shift);
    curve
}

/// A smooth curve through a curve's points, as 0..1 values, flat beyond the ends: a natural
/// cubic spline, as Lightroom draws it.
pub fn point_curve(curve: &Curve, count: usize) -> Vec<f64> {
    let points: Vec<(f64, f64)> = curve
        .points()
        .iter()
        .map(|(x, y)| (x / 255.0, y / 255.0))
        .collect();
    let bend = bends(&points);
    let (first, last) = (points[0].0, points[points.len() - 1].0);
    (0..count)
        .map(|step| {
            let at = (step as f64 / (count - 1) as f64).clamp(first, last);
            let right = points
                .partition_point(|point| point.0 <= at)
                .clamp(1, points.len() - 1);
            let ((x0, y0), (x1, y1)) = (points[right - 1], points[right]);
            let gap = x1 - x0;
            let (a, b) = ((x1 - at) / gap, (at - x0) / gap);
            let curved = (a.powi(3) - a) * bend[right - 1] + (b.powi(3) - b) * bend[right];
            (a * y0 + b * y1 + curved * gap * gap / 6.0).clamp(0.0, 1.0)
        })
        .collect()
}

/// The spline's second derivative at each point: none at the ends, and in between such that
/// neighbouring pieces meet smoothly. A tridiagonal system, solved from left to right and back.
fn bends(points: &[(f64, f64)]) -> Vec<f64> {
    let count = points.len();
    let slope = |i: usize| (points[i + 1].1 - points[i].1) / (points[i + 1].0 - points[i].0);
    let (mut factor, mut value) = (vec![0.0; count], vec![0.0; count]);
    for i in 1..count - 1 {
        let (before, after) = (points[i].0 - points[i - 1].0, points[i + 1].0 - points[i].0);
        let pivot = 2.0 * (before + after) - before * factor[i - 1];
        factor[i] = after / pivot;
        value[i] = (6.0 * (slope(i) - slope(i - 1)) - before * value[i - 1]) / pivot;
    }
    for i in (1..count - 1).rev() {
        value[i] -= factor[i] * value[i + 1];
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(curve: &[(f64, f64)], expected: &[f64]) {
        let curve = Curve::new(curve.iter().copied()).unwrap();
        for (ours, theirs) in point_curve(&curve, expected.len()).iter().zip(expected) {
            assert!((ours - theirs).abs() < 1e-6, "{ours} is not {theirs}");
        }
    }

    #[test]
    fn point_curves_match_what_was_recorded() {
        close(
            &[(0.0, 0.0), (64.0, 44.0), (192.0, 214.0), (255.0, 255.0)],
            &[
                0.0, 0.0706373, 0.1715577, 0.323106, 0.5049282, 0.6862536, 0.8363114, 0.934033, 1.0,
            ],
        );
        close(
            &[(20.0, 30.0), (128.0, 128.0), (200.0, 235.0)],
            &[
                0.1176471, 0.1519167, 0.2484314, 0.3605136, 0.4995054, 0.672242, 0.8666618,
                0.9215686, 0.9215686,
            ],
        );
        close(&[(0.0, 0.0), (255.0, 255.0)], &[0.0, 0.25, 0.5, 0.75, 1.0]);
    }

    #[test]
    fn slider_curves_only_ever_rise() {
        for sign in [-100.0, 100.0] {
            let tone = ToneSettings {
                contrast: sign,
                highlights: -sign,
                shadows: sign,
                whites: sign,
                blacks: -sign,
                dehaze: sign,
                ..Default::default()
            };
            let curves = all(&tone, &LookSettings::default());
            assert_eq!(curves.len(), 2 * STEPS + 4 * POINT_STEPS);
            for curve in curves[..2 * STEPS].chunks(STEPS) {
                assert!(curve.windows(2).all(|two| two[1] > two[0]));
            }
        }
    }
}
