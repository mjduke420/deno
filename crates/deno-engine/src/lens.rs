//! What a lens does to a photo, and the numbers `shaders/lens.wgsl` needs to undo it.
//!
//! The profiles were measured by `tools/fit_profile.py` from RAWs and the versions of them
//! Lightroom had corrected.

use deno_core::settings::LensSettings;
use deno_gpu::{Error, Gpu, Kernel, Pass};

use crate::Photo;
use crate::profile::PROFILE;

/// Apertures at which a fixed lens is recorded.
const APERTURES: [f64; KNOTS] = [1.8, 2.8, 4.0, 8.0];
const KNOTS: usize = 4;

// At the sliders' ends.
const MOST_CURVATURE: f64 = 0.35;
const MOST_BRIGHTENING: f64 = 0.8;
/// How far Remove Chromatic Aberration moves red and blue, in pixels of the full photo.
const COLOR_SHIFT: f64 = 3.0;

/// The lens a photo was taken with, as the camera noted it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Lens {
    pub model: Option<String>,
    pub focal_length_mm: Option<f64>,
    pub aperture: Option<f64>,
}

impl Lens {
    /// Whether there are automatic corrections for it.
    pub fn has_profile(&self) -> bool {
        self.table("falloff").is_some() || self.table("distortion").is_some()
    }

    fn table(&self, kind: &str) -> Option<&'static [f32]> {
        PROFILE.find(&format!("{kind}:{}", self.model.as_ref()?))
    }

    /// Row of a table for this shot, blended between the two nearest. Zeros, which do nothing,
    /// if the lens has no such table.
    fn row<const N: usize>(&self, kind: &str) -> [f32; N] {
        let Some(table) = self.table(kind) else {
            return [0.0; N];
        };
        let position = self.position();
        let below = (position as usize).min(KNOTS - 2);
        let share = (position - below as f64) as f32;
        std::array::from_fn(|column| {
            let [low, high] = [below, below + 1].map(|row| table[row * N + column]);
            low + (high - low) * share
        })
    }

    /// Where between the recorded points a shot sits. What a fixed lens does changes mostly with
    /// aperture, and a slow zoom with focal length.
    fn position(&self) -> f64 {
        let zoom = self.model.as_deref().and_then(zoom_range);
        if let (Some((short, long)), Some(focal)) =
            (zoom, self.focal_length_mm.filter(|f| *f > 0.0))
        {
            let reach = (focal.max(short) / short).ln() / (long / short).ln();
            return reach.min(1.0) * (KNOTS - 1) as f64;
        }
        let stops = self.aperture.filter(|a| *a > 0.0).unwrap_or(4.0).log2();
        let knots = APERTURES.map(f64::log2);
        let above = knots
            .iter()
            .position(|knot| stops <= *knot)
            .unwrap_or(KNOTS - 1)
            .max(1);
        let share = (stops - knots[above - 1]) / (knots[above] - knots[above - 1]);
        above as f64 - 1.0 + share.clamp(0.0, 1.0)
    }
}

/// 100 and 400 from "RF100-400mm F5.6-8 IS USM".
fn zoom_range(model: &str) -> Option<(f64, f64)> {
    model.match_indices("mm").find_map(|(end, _)| {
        let (before, long) = model[..end].rsplit_once('-')?;
        let digits = before.len() - before.trim_end_matches(|c: char| c.is_ascii_digit()).len();
        let short: f64 = before[before.len() - digits..].parse().ok()?;
        let long = long.parse::<u32>().ok()?.into();
        (short > 0.0 && long > short).then_some((short, long))
    })
}

/// Mirrors `Lens` in lens.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Numbers {
    size: [u32; 2],
    falloff: [f32; 2],
    distortion: [f32; 3],
    unused: f32,
    fringe: [f32; 2],
    curvature: f32,
    brighten: f32,
    shift: f32,
    unused_too: [f32; 3],
}

pub(crate) struct Corrector {
    apply_profile: Kernel,
    bend_and_brighten: Kernel,
    shift_colors: Kernel,
}

impl Corrector {
    pub fn new(gpu: &Gpu) -> Result<Self, Error> {
        let [apply_profile, bend_and_brighten, shift_colors] = gpu.kernels(
            include_str!("shaders/lens.wgsl"),
            ["apply_profile", "bend_and_brighten", "shift_colors"],
        )?;
        Ok(Self {
            apply_profile,
            bend_and_brighten,
            shift_colors,
        })
    }

    pub fn correct(
        &self,
        gpu: &Gpu,
        photo: &Photo,
        lens: &Lens,
        settings: &LensSettings,
    ) -> Result<Photo, Error> {
        let mut wanted = Vec::new();
        if settings.use_profile && lens.has_profile() {
            wanted.push(&self.apply_profile);
        }
        if settings.distortion != 0.0 || settings.vignetting != 0.0 {
            wanted.push(&self.bend_and_brighten);
        }
        if settings.remove_chromatic_aberration {
            wanted.push(&self.shift_colors);
        }
        if wanted.is_empty() {
            return Ok(photo.clone());
        }
        gpu.checked(|| {
            let numbers = gpu.uniform(
                "lens",
                &Numbers {
                    size: [photo.width, photo.height],
                    falloff: lens.row("falloff"),
                    distortion: lens.row("distortion"),
                    fringe: lens.row("fringe"),
                    curvature: (settings.distortion / 100.0 * MOST_CURVATURE) as f32,
                    brighten: (settings.vignetting / 100.0 * MOST_BRIGHTENING) as f32,
                    shift: (COLOR_SHIFT * photo.scale) as f32,
                    unused: 0.0,
                    unused_too: [0.0; 3],
                },
            );
            let count = photo.width as usize * photo.height as usize * 3;
            let mut latest = photo.pixels.clone();
            let passes: Vec<Pass> = wanted
                .into_iter()
                .map(|kernel| {
                    let next = gpu.numbers("lens corrected", count);
                    let buffers =
                        vec![(0, numbers.clone()), (1, latest.clone()), (2, next.clone())];
                    latest = next;
                    Pass {
                        kernel,
                        buffers,
                        width: photo.width,
                        height: photo.height,
                    }
                })
                .collect();
            gpu.run(&passes);
            Photo {
                pixels: latest,
                ..*photo
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn position(model: &str, focal_length_mm: Option<f64>, aperture: Option<f64>) -> f64 {
        let model = Some(model.to_owned());
        Lens {
            model,
            focal_length_mm,
            aperture,
        }
        .position()
    }

    #[test]
    fn zooms_are_told_from_fixed_lenses() {
        assert_eq!(
            zoom_range("RF100-400mm F5.6-8 IS USM"),
            Some((100.0, 400.0))
        );
        for model in [
            "RF50mm F1.8 STM",
            "",
            "mm",
            "-mm",
            "0-5mm",
            "\u{e9}-\u{e9}mm",
        ] {
            assert_eq!(zoom_range(model), None, "{model}");
        }
    }

    #[test]
    fn shots_sit_between_the_recorded_points() {
        let zoom = "RF100-400mm F5.6-8 IS USM";
        for (focal, expected) in [
            (90.0, 0.0),
            (100.0, 0.0),
            (200.0, 1.5),
            (400.0, 3.0),
            (800.0, 3.0),
        ] {
            assert!(
                (position(zoom, Some(focal), None) - expected).abs() < 1e-9,
                "{focal}"
            );
        }
        let prime = "RF50mm F1.8 STM";
        for (aperture, expected) in [(1.2, 0.0), (1.8, 0.0), (2.8, 1.0), (4.0, 2.0), (22.0, 3.0)] {
            assert!(
                (position(prime, Some(50.0), Some(aperture)) - expected).abs() < 1e-9,
                "{aperture}"
            );
        }
        assert_eq!(position(prime, None, None), 2.0);
        assert!((position(prime, None, Some(3.4)) - 1.5443).abs() < 1e-3);
    }

    #[test]
    fn both_of_mats_lenses_have_profiles() {
        let known = |model: &str| {
            let model = Some(model.to_owned());
            Lens {
                model,
                ..Default::default()
            }
            .has_profile()
        };
        assert!(known("RF50mm F1.8 STM") && known("RF100-400mm F5.6-8 IS USM"));
        assert!(!known("RF24mm F1.8") && !Lens::default().has_profile());
    }
}
