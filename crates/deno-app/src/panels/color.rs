//! Color Mixer, Color Grading and Calibration.

use std::f32::consts::TAU;

use deno_core::settings::{HSL_BANDS, LookSettings};
use eframe::egui::{
    self, Align2, Color32, FontId, Mesh, Pos2, Sense, Stroke, Ui, WidgetInfo, ecolor::Hsva, vec2,
};

use super::{amount, heading, offset, section, tabs};
use crate::theme;

#[derive(Clone, Copy, Default, PartialEq)]
pub enum MixerPage {
    #[default]
    Hue,
    Saturation,
    Luminance,
}

#[derive(Clone, Copy, Default, PartialEq)]
pub enum Zone {
    #[default]
    Shadows,
    Midtones,
    Highlights,
    Global,
}

pub fn mixer(ui: &mut Ui, look: &mut LookSettings, page: &mut MixerPage) {
    use MixerPage::{Hue, Luminance, Saturation};
    section(ui, "Color Mixer", true, |ui| {
        let pages = [
            (Hue, "Hue"),
            (Saturation, "Saturation"),
            (Luminance, "Luminance"),
        ];
        tabs(ui, page, &pages);
        let bands = match page {
            Hue => &mut look.hue,
            Saturation => &mut look.saturation,
            Luminance => &mut look.luminance,
        };
        for (name, value) in HSL_BANDS.iter().zip(bands) {
            offset(ui, &capitalized(name), value);
        }
    });
}

pub fn grading(ui: &mut Ui, look: &mut LookSettings, zone: &mut Zone) {
    section(ui, "Color Grading", false, |ui| {
        let zones = [
            (Zone::Shadows, "Shadows"),
            (Zone::Midtones, "Mids"),
            (Zone::Highlights, "Highs"),
            (Zone::Global, "Global"),
        ];
        tabs(ui, zone, &zones);
        let look = &mut *look;
        let (hue, saturation, luminance) = match zone {
            Zone::Shadows => (
                &mut look.shadow_hue,
                &mut look.shadow_sat,
                &mut look.shadow_lum,
            ),
            Zone::Midtones => (
                &mut look.midtone_hue,
                &mut look.midtone_sat,
                &mut look.midtone_lum,
            ),
            Zone::Highlights => (
                &mut look.highlight_hue,
                &mut look.highlight_sat,
                &mut look.highlight_lum,
            ),
            Zone::Global => (
                &mut look.global_hue,
                &mut look.global_sat,
                &mut look.global_lum,
            ),
        };
        wheel(ui, hue, saturation);
        offset(ui, "Luminance", luminance);
        ui.add_space(6.0);
        amount(ui, "Blending", &mut look.grade_blending, 0.0, 100.0, 50.0);
        offset(ui, "Balance", &mut look.grade_balance);
    });
}

pub fn calibration(ui: &mut Ui, look: &mut LookSettings) {
    section(ui, "Calibration", false, |ui| {
        offset(ui, "Shadow Tint", &mut look.shadow_tint);
        for (name, hue, saturation) in [
            ("Red Primary", &mut look.red_hue, &mut look.red_sat),
            ("Green Primary", &mut look.green_hue, &mut look.green_sat),
            ("Blue Primary", &mut look.blue_hue, &mut look.blue_sat),
        ] {
            heading(ui, name);
            offset(ui, "Hue", hue);
            offset(ui, "Saturation", saturation);
        }
    });
}

fn capitalized(name: &str) -> String {
    let (first, rest) = name.split_at(1);
    first.to_uppercase() + rest
}

/// Pick a hue by direction and a saturation by distance.
fn wheel(ui: &mut Ui, hue: &mut f64, saturation: &mut f64) {
    let size = vec2(ui.available_width(), 150.0);
    let (area, response) = ui.allocate_exact_size(size, Sense::click_and_drag());
    let radius = size.min_elem() / 2.0 - 6.0;
    let center = area.center();
    if response.double_clicked() {
        *saturation = 0.0;
    } else if let Some(mouse) = response.interact_pointer_pos()
        && ui.input(|input| input.pointer.primary_down())
    {
        (*hue, *saturation) = picked((mouse - center) / radius);
    }
    response.widget_info(|| {
        let name = format!("Color wheel, hue {hue:.0}, saturation {saturation:.0}");
        WidgetInfo::labeled(egui::Role::Slider, ui.is_enabled(), name)
    });

    const STEPS: u32 = 72;
    let painter = ui.painter();
    let mut disc = Mesh::default();
    disc.colored_vertex(center, Color32::from_gray(110));
    let rim = |step: u32| {
        let share = step as f32 / STEPS as f32;
        let color = Color32::from(Hsva::new(share % 1.0, 0.75, 0.8, 1.0));
        (at(center, radius, share * TAU), color)
    };
    for step in 0..=STEPS {
        let (point, color) = rim(step);
        disc.colored_vertex(point, color);
        if step > 0 {
            disc.add_triangle(0, step, step + 1);
        }
    }
    painter.add(disc);
    // Smooths the edge.
    painter.circle_stroke(center, radius, Stroke::new(1.5, theme::PANEL));

    let reach = radius * (*saturation as f32 / 100.0).sqrt();
    let spot = at(center, reach, (*hue as f32).to_radians());
    let strength = (*saturation as f32 / 60.0).min(1.0);
    let color = Hsva::new((*hue as f32 / 360.0).rem_euclid(1.0), strength, 0.85, 1.0);
    painter.circle(spot, 5.0, color, Stroke::new(2.0, Color32::WHITE));
    painter.text(
        area.left_bottom(),
        Align2::LEFT_BOTTOM,
        format!("H {hue:.0}\nS {saturation:.0}"),
        FontId::proportional(12.0),
        theme::TEXT_DIM,
    );
    response.on_hover_text(
        "Drag from the centre: direction is the hue, distance the strength.\nDouble-click to clear.",
    );
}

/// Counterclockwise from the right.
fn at(center: Pos2, distance: f32, angle: f32) -> Pos2 {
    center + vec2(angle.cos(), -angle.sin()) * distance
}

/// The hue and saturation at a place on the wheel, which has a radius of one.
fn picked(place: egui::Vec2) -> (f64, f64) {
    let angle = f64::from(-place.y).atan2(f64::from(place.x)).to_degrees();
    // Squared, so the gentle tints people use most get most of the wheel.
    let reach = f64::from(place.length().min(1.0)).powi(2);
    (
        angle.rem_euclid(360.0).round() % 360.0,
        (reach * 100.0).round(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_wheel_picks_what_it_shows() {
        for (place, hue, saturation) in [
            (vec2(1.0, 0.0), 0.0, 100.0),
            (vec2(0.0, -0.5), 90.0, 25.0),
            (vec2(-3.0, 0.0), 180.0, 100.0),
            (vec2(0.0, 0.1), 270.0, 1.0),
            (vec2(1.0, 0.001), 0.0, 100.0),
        ] {
            assert_eq!(picked(place), (hue, saturation), "{place:?}");
        }
    }
}
