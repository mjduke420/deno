//! A labelled slider with its value beside it, the way Lightroom has them: double-click puts it
//! back, and the scroll wheel scrolls the panel rather than changing what is under the mouse.

use std::ops::RangeInclusive;

use eframe::egui::{
    Align2, DragValue, FontId, Key, Pos2, Rect, Response, Sense, Ui, Vec2, WidgetInfo, pos2, vec2,
};

use crate::theme;

const LABEL_WIDTH: f32 = 74.0;
const VALUE_WIDTH: f32 = 46.0;
const HEIGHT: f32 = 20.0;
const KNOB: f32 = 5.5;

pub struct Slider<'a> {
    pub label: &'a str,
    pub range: RangeInclusive<f64>,
    pub neutral: f64,
    pub decimals: usize,
    /// With a plus in front: an offset, not an absolute figure.
    pub signed: bool,
}

impl Slider<'_> {
    /// True if the value changed.
    pub fn show(&self, ui: &mut Ui, value: &mut f64) -> bool {
        let before = *value;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let (label, _) = ui.allocate_exact_size(vec2(LABEL_WIDTH, HEIGHT), Sense::hover());
            ui.painter().text(
                label.left_center(),
                Align2::LEFT_CENTER,
                self.label,
                FontId::proportional(12.5),
                theme::TEXT,
            );
            let width = (ui.available_width() - VALUE_WIDTH - 6.0).max(60.0);
            self.track(ui, width, value);

            let (decimals, signed) = (self.decimals, self.signed);
            let number = DragValue::new(value)
                .range(self.range.clone())
                .speed((self.range.end() - self.range.start()) / 400.0)
                .fixed_decimals(decimals)
                .custom_formatter(move |value, _| format(value, decimals, signed));
            let number = ui.add_sized([VALUE_WIDTH, HEIGHT], number);
            ui.ctx().accesskit_node_builder(number.id, |node| {
                node.set_label(format!("{} value", self.label));
            });
        });
        *value != before
    }

    fn track(&self, ui: &mut Ui, width: f32, value: &mut f64) -> Response {
        let (rect, response) = ui.allocate_exact_size(vec2(width, HEIGHT), Sense::click_and_drag());
        let (low, high) = (*self.range.start(), *self.range.end());
        let line = rect.shrink2(vec2(KNOB, 0.0));
        let x_of = |value: f64| line.left() + ((value - low) / (high - low)) as f32 * line.width();

        // Taking hold of the knob a little off its centre must not move it.
        let grip_id = response.id.with("grip");
        if let Some(pointer) = response.interact_pointer_pos() {
            if ui.input(|input| input.pointer.any_pressed()) {
                let off = pointer.x - x_of(*value);
                let grip = if off.abs() <= KNOB + 2.0 { off } else { 0.0 };
                ui.data_mut(|data| data.insert_temp(grip_id, grip));
            }
            let grip: f32 = ui.data(|data| data.get_temp(grip_id)).unwrap_or(0.0);
            let share = f64::from((pointer.x - grip - line.left()) / line.width());
            *value = self.rounded(low + share.clamp(0.0, 1.0) * (high - low));
        }
        if response.clicked() {
            response.request_focus();
        }
        if response.double_clicked() {
            *value = self.neutral;
        }
        if response.has_focus() {
            let lock = eframe::egui::EventFilter {
                horizontal_arrows: true,
                ..Default::default()
            };
            ui.memory_mut(|memory| memory.set_focus_lock_filter(response.id, lock));
            let step = (high - low) / 200.0;
            let (left, right) = ui.input(|input| {
                (
                    input.num_presses(Key::ArrowLeft),
                    input.num_presses(Key::ArrowRight),
                )
            });
            if left != right {
                let moved = *value + step * (right as f64 - left as f64);
                *value = self.rounded(moved.clamp(low, high));
            }
        }
        response.widget_info(|| WidgetInfo::slider(ui.is_enabled(), *value, self.label));

        let groove = |from: f32, to: f32| {
            Rect::from_x_y_ranges(
                from.min(to)..=from.max(to),
                rect.center().y - 1.5..=rect.center().y + 1.5,
            )
        };
        let painter = ui.painter();
        let grey = eframe::egui::Color32::from_gray;
        painter.rect_filled(groove(line.left(), line.right()), 1.0, grey(0x45));
        painter.rect_filled(groove(x_of(self.neutral), x_of(*value)), 1.0, grey(0x80));
        let bright = response.hovered() || response.dragged() || response.has_focus();
        let knob: Pos2 = pos2(x_of(*value), rect.center().y);
        painter.circle_filled(knob, KNOB, grey(if bright { 0xff } else { 0xd0 }));
        response
    }

    fn rounded(&self, value: f64) -> f64 {
        let steps = 10_f64.powi(self.decimals as i32);
        (value * steps).round() / steps
    }
}

fn format(value: f64, decimals: usize, signed: bool) -> String {
    if signed && value > 0.0 {
        format!("+{value:.decimals$}")
    } else {
        // No "-0".
        format!("{:.decimals$}", if value == 0.0 { 0.0 } else { value })
    }
}

pub const SPACING: Vec2 = vec2(6.0, 3.0);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_read_as_offsets_or_figures() {
        assert_eq!(format(1.5, 2, true), "+1.50");
        assert_eq!(format(-12.0, 0, true), "-12");
        assert_eq!(format(-0.0, 0, true), "0");
        assert_eq!(format(5500.0, 0, false), "5500");
    }
}
