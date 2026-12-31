//! Detail and Lens Corrections.

use deno_core::settings::{LensSettings, LookSettings};
use deno_engine::Lens;
use eframe::egui::{RichText, Ui};

use super::{amount, heading, offset, section};
use crate::theme;

pub fn detail(ui: &mut Ui, look: &mut LookSettings) {
    let start = LookSettings::default();
    section(ui, "Detail", false, |ui| {
        heading(ui, "Sharpening");
        for (name, value, low, high, neutral) in [
            (
                "Amount",
                &mut look.sharpen_amount,
                0.0,
                150.0,
                start.sharpen_amount,
            ),
            (
                "Radius",
                &mut look.sharpen_radius,
                0.5,
                3.0,
                start.sharpen_radius,
            ),
            (
                "Detail",
                &mut look.sharpen_detail,
                0.0,
                100.0,
                start.sharpen_detail,
            ),
            (
                "Masking",
                &mut look.sharpen_masking,
                0.0,
                100.0,
                start.sharpen_masking,
            ),
        ] {
            amount(ui, name, value, low, high, neutral);
        }
        heading(ui, "Noise Reduction");
        let noise = &mut look.color_noise;
        amount(ui, "Color", noise, 0.0, 100.0, start.color_noise);
    });
}

pub fn lens(ui: &mut Ui, settings: &mut LensSettings, lens: &Lens) {
    section(ui, "Lens Corrections", true, |ui| {
        let known = lens.has_profile();
        ui.add_enabled_ui(known, |ui| {
            ui.checkbox(&mut settings.use_profile, "Enable Profile Corrections");
        });
        let name = lens.model.as_deref().unwrap_or("Unknown lens");
        let note = if known { "" } else { " (no profile)" };
        ui.label(RichText::new(format!("{name}{note}")).color(theme::TEXT_DIM));
        ui.add_space(4.0);
        offset(ui, "Distortion", &mut settings.distortion);
        offset(ui, "Vignetting", &mut settings.vignetting);
        ui.checkbox(
            &mut settings.remove_chromatic_aberration,
            "Remove Chromatic Aberration",
        );
    });
}
