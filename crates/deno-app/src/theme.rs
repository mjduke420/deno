//! Dark and neutral grey: a bright or coloured interface around a photo biases how its exposure
//! and colour are judged.

use eframe::egui::{Color32, Context, CornerRadius, Stroke, Theme, Visuals};

pub const CANVAS: Color32 = Color32::from_gray(0x14);
pub const BACKGROUND: Color32 = Color32::from_gray(0x1e);
pub const PANEL: Color32 = Color32::from_gray(0x2a);
pub const RAISED: Color32 = Color32::from_gray(0x32);
pub const BORDER: Color32 = Color32::from_gray(0x3c);
pub const TEXT: Color32 = Color32::from_gray(0xd8);
pub const TEXT_DIM: Color32 = Color32::from_gray(0x9a);
pub const ACCENT: Color32 = Color32::from_rgb(0x4a, 0x90, 0xd9);
pub const WARNING: Color32 = Color32::from_rgb(0xe0, 0xa8, 0x4a);

pub fn apply(context: &Context) {
    context.set_theme(Theme::Dark);
    let mut visuals = Visuals::dark();
    visuals.panel_fill = BACKGROUND;
    visuals.window_fill = PANEL;
    visuals.extreme_bg_color = CANVAS;
    visuals.selection.bg_fill = ACCENT;
    visuals.window_stroke = Stroke::new(1.0, BORDER);
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT);
    visuals.widgets.inactive.weak_bg_fill = RAISED;
    for widget in [
        &mut visuals.widgets.inactive,
        &mut visuals.widgets.hovered,
        &mut visuals.widgets.active,
    ] {
        widget.corner_radius = CornerRadius::same(3);
        widget.expansion = 0.0;
    }
    context.set_visuals_of(Theme::Dark, visuals);
}
