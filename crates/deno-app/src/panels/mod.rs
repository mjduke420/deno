//! The panels beside the photo, in the order they are shown.

pub mod basic;
pub mod color;
pub mod curve;
pub mod denoise;
pub mod detail;
pub mod histogram;

use eframe::egui::{CollapsingHeader, RichText, Ui};

use crate::slider::{SPACING, Slider};
use crate::theme;

/// Which page of each panel is up. Stays from photo to photo.
#[derive(Default)]
pub struct Pages {
    pub channel: curve::Channel,
    pub mixer: color::MixerPage,
    pub zone: color::Zone,
}

pub fn section(ui: &mut Ui, name: &str, open: bool, content: impl FnOnce(&mut Ui)) {
    CollapsingHeader::new(RichText::new(name).strong())
        .default_open(open)
        .show_unindented(ui, |ui| {
            ui.spacing_mut().item_spacing = SPACING;
            content(ui);
            ui.add_space(8.0);
        });
}

pub fn heading(ui: &mut Ui, text: &str) {
    ui.add_space(6.0);
    ui.label(RichText::new(text).size(11.0).color(theme::TEXT_DIM));
}

/// A slider of -100 to 100 around nothing.
fn offset(ui: &mut Ui, label: &str, value: &mut f64) {
    let slider = Slider {
        label,
        range: -100.0..=100.0,
        neutral: 0.0,
        decimals: 0,
        signed: true,
    };
    slider.show(ui, value);
}

/// A slider for an amount.
fn amount(ui: &mut Ui, label: &str, value: &mut f64, low: f64, high: f64, neutral: f64) {
    let slider = Slider {
        label,
        range: low..=high,
        neutral,
        decimals: usize::from(high < 10.0),
        signed: false,
    };
    slider.show(ui, value);
}

/// Small tabs over what follows them.
fn tabs<T: Copy + PartialEq>(ui: &mut Ui, shown: &mut T, pages: &[(T, &str)]) {
    ui.add_space(2.0);
    ui.horizontal(|ui| {
        for (page, name) in pages {
            ui.selectable_value(shown, *page, *name);
        }
    });
    ui.add_space(4.0);
}
