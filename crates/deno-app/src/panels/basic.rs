//! The Basic panel: white balance, tone and presence.

use deno_core::settings::{
    MAX_TEMPERATURE, MAX_TINT, MIN_TEMPERATURE, NEUTRAL_TEMPERATURE, ToneSettings,
};
use eframe::egui::{CollapsingHeader, RichText, Ui};

use crate::slider::{SPACING, Slider};
use crate::theme;

type Field = fn(&mut ToneSettings) -> &mut f64;

pub struct Control {
    pub label: &'static str,
    pub field: Field,
    pub low: f64,
    pub high: f64,
    neutral: f64,
    decimals: usize,
}

const fn offset(label: &'static str, field: Field, reach: f64, decimals: usize) -> Control {
    Control {
        label,
        field,
        low: -reach,
        high: reach,
        neutral: 0.0,
        decimals,
    }
}

const TEMPERATURE: Control = Control {
    label: "Temp",
    field: |tone| &mut tone.temperature,
    low: MIN_TEMPERATURE,
    high: MAX_TEMPERATURE,
    neutral: NEUTRAL_TEMPERATURE,
    decimals: 0,
};

pub const SECTIONS: [(&str, &[Control]); 3] = [
    (
        "White Balance",
        &[
            TEMPERATURE,
            offset("Tint", |tone| &mut tone.tint, MAX_TINT, 0),
        ],
    ),
    (
        "Tone",
        &[
            offset("Exposure", |tone| &mut tone.exposure, 5.0, 2),
            offset("Contrast", |tone| &mut tone.contrast, 100.0, 0),
            offset("Highlights", |tone| &mut tone.highlights, 100.0, 0),
            offset("Shadows", |tone| &mut tone.shadows, 100.0, 0),
            offset("Whites", |tone| &mut tone.whites, 100.0, 0),
            offset("Blacks", |tone| &mut tone.blacks, 100.0, 0),
        ],
    ),
    (
        "Presence",
        &[
            offset("Texture", |tone| &mut tone.texture, 100.0, 0),
            offset("Clarity", |tone| &mut tone.clarity, 100.0, 0),
            offset("Dehaze", |tone| &mut tone.dehaze, 100.0, 0),
            offset("Vibrance", |tone| &mut tone.vibrance, 100.0, 0),
            offset("Saturation", |tone| &mut tone.saturation, 100.0, 0),
        ],
    ),
];

/// True if anything changed.
pub fn show(ui: &mut Ui, tone: &mut ToneSettings) -> bool {
    let mut changed = false;
    CollapsingHeader::new(RichText::new("Basic").strong())
        .default_open(true)
        .show_unindented(ui, |ui| {
            ui.spacing_mut().item_spacing = SPACING;
            for (index, (heading, controls)) in SECTIONS.iter().enumerate() {
                ui.add_space(if index > 0 { 10.0 } else { 4.0 });
                ui.label(RichText::new(*heading).size(11.0).color(theme::TEXT_DIM));
                for control in *controls {
                    let slider = Slider {
                        label: control.label,
                        range: control.low..=control.high,
                        neutral: control.neutral,
                        decimals: control.decimals,
                        signed: control.neutral == 0.0,
                    };
                    changed |= slider.show(ui, (control.field)(tone));
                }
            }
        });
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::{Event, PointerButton, Pos2, pos2, vec2};
    use egui_kittest::Harness;
    use egui_kittest::kittest::Queryable;

    fn harness() -> Harness<'static, ToneSettings> {
        Harness::builder()
            .with_size(vec2(320.0, 520.0))
            // Quick enough for two clicks to be a double-click.
            .with_step_dt(1.0 / 60.0)
            .build_ui_state(
                |ui, tone| {
                    show(ui, tone);
                },
                ToneSettings::default(),
            )
    }

    fn middle_of(harness: &Harness<ToneSettings>, label: &str) -> Pos2 {
        let slider = harness.get_by(|node| {
            node.role() == eframe::egui::accesskit::Role::Slider
                && node.label().as_deref() == Some(label)
        });
        slider.rect().center()
    }

    fn button(harness: &mut Harness<ToneSettings>, pos: Pos2, pressed: bool) {
        harness.event(Event::PointerMoved(pos));
        harness.event(Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        });
        harness.step();
    }

    #[test]
    fn every_slider_moves_its_own_setting_and_double_click_puts_it_back() {
        for control in SECTIONS.iter().flat_map(|(_, controls)| *controls) {
            let mut harness = harness();
            let start = middle_of(&harness, control.label);
            button(&mut harness, start, true);
            harness.event(Event::PointerMoved(start + vec2(40.0, 0.0)));
            harness.step();
            button(&mut harness, start + vec2(40.0, 0.0), false);

            let mut expected = ToneSettings::default();
            let moved = *(control.field)(harness.state_mut());
            assert!(moved > control.neutral, "{}: {moved}", control.label);
            *(control.field)(&mut expected) = moved;
            assert_eq!(
                *harness.state(),
                expected,
                "{} moved another",
                control.label
            );

            for _ in 0..2 {
                button(&mut harness, start + vec2(40.0, 0.0), true);
                button(&mut harness, start + vec2(40.0, 0.0), false);
            }
            assert_eq!(
                *harness.state(),
                ToneSettings::default(),
                "{}",
                control.label
            );
        }
    }

    #[test]
    fn taking_hold_of_a_knob_off_centre_does_not_move_it() {
        let mut harness = harness();
        let knob = middle_of(&harness, "Contrast") + vec2(3.0, 2.0);
        button(&mut harness, knob, true);
        button(&mut harness, knob, false);
        assert_eq!(harness.state().contrast, 0.0);
    }

    #[test]
    fn dragging_past_the_end_stops_there() {
        let mut harness = harness();
        let start = middle_of(&harness, "Exposure");
        button(&mut harness, start, true);
        harness.event(Event::PointerMoved(pos2(5000.0, start.y)));
        harness.step();
        assert_eq!(harness.state().exposure, 5.0);
    }
}
