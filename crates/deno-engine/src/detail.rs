//! The Detail sliders, turned into the numbers `shaders/detail.wgsl` works with.
//!
//! Both work in pixels of the photo as taken, so on a preview they shrink with it, and drop out
//! once what they act on is finer than the preview can hold.

use deno_core::settings::LookSettings;

use crate::Photo;

const NOISE_RADIUS: f64 = 5.0;
const NOISE_EDGE: f64 = 0.06;
/// Colour variation taken for noise at amount 25.
const NOISE_VARIANCE: f64 = 0.002;

/// At amount 100, fitted by eye and by edge contrast against Lightroom's exports.
const STRENGTH: f64 = 2.6;
/// Furthest an edge may overshoot at Detail 0, doubled.
const HALO_LIMIT: f64 = 0.06;
/// Edge contrast that Masking 100 still sharpens fully.
const MASK_CONTRAST: f64 = 0.10;

/// Mirrors `Noise` in detail.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Noise {
    size: [u32; 2],
    radius: i32,
    edge: f32,
    level: f32,
    unused: f32,
}

impl Noise {
    /// None if there is nothing to do.
    pub fn new(look: &LookSettings, photo: &Photo) -> Option<Self> {
        let amount = look.color_noise;
        let radius =
            (NOISE_RADIUS * photo.scale * (amount / 25.0).clamp(0.0, 1.0).sqrt()).round_ties_even();
        (radius >= 1.0).then(|| Self {
            size: [photo.width, photo.height],
            radius: radius as i32,
            edge: ((NOISE_EDGE * (amount / 100.0 + 0.25).min(1.0)).powi(2) * 0.25) as f32,
            level: (NOISE_VARIANCE * amount / 25.0) as f32,
            unused: 0.0,
        })
    }
}

/// Mirrors `Sharpen` in detail.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct Sharpen {
    size: [u32; 2],
    reach: [i32; 2],
    sigma: [f32; 2],
    strength: f32,
    limit: f32,
    mask: f32,
    unused: f32,
}

impl Sharpen {
    /// None if there is nothing to do.
    pub fn new(look: &LookSettings, photo: &Photo) -> Option<Self> {
        let sigma = look.sharpen_radius * 0.7 * photo.scale;
        if look.sharpen_amount == 0.0 || sigma < 0.2 {
            return None;
        }
        let mask = look.sharpen_masking / 100.0 * MASK_CONTRAST;
        let wide = (1.5 * photo.scale).max(0.6);
        let reach = |sigma: f64| ((sigma * 3.0).round_ties_even() as i32).max(1);
        Some(Self {
            size: [photo.width, photo.height],
            reach: [reach(sigma), if mask > 0.0 { reach(wide) } else { 0 }],
            sigma: [sigma as f32, wide as f32],
            strength: (look.sharpen_amount / 100.0 * STRENGTH) as f32,
            limit: (HALO_LIMIT * (0.5 + 2.0 * look.sharpen_detail / 100.0)) as f32,
            mask: mask as f32,
            unused: 0.0,
        })
    }
}
