//! Denoise: the network on the sensor values, before the photo is demosaiced.

use eframe::egui::{RichText, Ui};

use super::section;
use crate::slider::Slider;
use crate::theme;

/// `note` says what the denoiser is doing, or why this photo can't be denoised.
pub fn show(ui: &mut Ui, enabled: &mut bool, amount: &mut f64, note: Option<&str>) {
    section(ui, "Denoise", true, |ui| {
        ui.checkbox(enabled, "Enable Denoise");
        let slider = Slider {
            label: "Strength",
            range: 0.0..=100.0,
            neutral: deno_core::settings::DEFAULT_DENOISE_AMOUNT * 100.0,
            decimals: 0,
            signed: false,
        };
        let mut percent = *amount * 100.0;
        // Only written back when moved, so that a stored amount is kept as it is.
        if slider.show(ui, &mut percent) {
            *amount = (percent / 100.0).clamp(0.0, 1.0);
        }
        if let Some(note) = note {
            ui.label(RichText::new(note).color(theme::TEXT_DIM));
        }
    });
}
