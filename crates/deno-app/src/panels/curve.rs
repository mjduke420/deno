//! Tone Curve: a curve to drag for all colours and for each, and Lightroom's four region sliders.

use deno_core::settings::{Curve, LookSettings};
use deno_engine::point_curve;
use eframe::egui::{Color32, Pos2, Rect, Role, Sense, Shape, Stroke, Ui, WidgetInfo, pos2, vec2};

use super::{offset, section, tabs};

const HEIGHT: f32 = 200.0;
const GRAB_DISTANCE: f32 = 12.0;
/// Between neighbouring points, of 255.
const CLOSEST: f64 = 4.0;
type Point = (f64, f64);

#[derive(Clone, Copy, Default, PartialEq)]
pub enum Channel {
    #[default]
    All,
    Red,
    Green,
    Blue,
}

impl Channel {
    fn color(self) -> Color32 {
        let [red, green, blue] = match self {
            Self::All => [225, 225, 225],
            Self::Red => [235, 90, 90],
            Self::Green => [100, 210, 120],
            Self::Blue => [100, 155, 245],
        };
        Color32::from_rgb(red, green, blue)
    }
}

pub fn show(ui: &mut Ui, look: &mut LookSettings, channel: &mut Channel) {
    section(ui, "Tone Curve", true, |ui| {
        let channels = [
            (Channel::All, "RGB"),
            (Channel::Red, "Red"),
            (Channel::Green, "Green"),
            (Channel::Blue, "Blue"),
        ];
        tabs(ui, channel, &channels);
        let curve = match channel {
            Channel::All => &mut look.curve_master,
            Channel::Red => &mut look.curve_red,
            Channel::Green => &mut look.curve_green,
            Channel::Blue => &mut look.curve_blue,
        };
        ui.push_id(*channel as u8, |ui| edit(ui, curve, channel.color()));
        ui.add_enabled_ui(!curve.is_linear(), |ui| {
            if ui.button("Reset Curve").clicked() {
                *curve = Curve::default();
            }
        });
        ui.add_space(4.0);
        offset(ui, "Highlights", &mut look.curve_highlights);
        offset(ui, "Lights", &mut look.curve_lights);
        offset(ui, "Darks", &mut look.curve_darks);
        offset(ui, "Shadows", &mut look.curve_shadows);
    });
}

fn edit(ui: &mut Ui, curve: &mut Curve, color: Color32) {
    let size = vec2(ui.available_width(), HEIGHT);
    let (whole, response) = ui.allocate_exact_size(size, Sense::click_and_drag());
    response.widget_info(|| WidgetInfo::labeled(Role::Canvas, ui.is_enabled(), "Curve"));
    let area = whole.shrink(6.0);
    let held_id = response.id.with("held");

    if let Some(mouse) = response.interact_pointer_pos() {
        let pressed = ui.input(|input| input.pointer.primary_pressed());
        if pressed {
            let held = match nearest(curve, area, mouse) {
                Some(held) => Some(held),
                None => add(curve, on_curve(area, mouse)),
            };
            ui.data_mut(|data| data.insert_temp(held_id, held));
        }
        let held: Option<usize> = ui.data(|data| data.get_temp(held_id)).flatten();
        if response.double_clicked() {
            if let Some(index) = nearest(curve, area, mouse) {
                remove(curve, index);
            }
            ui.data_mut(|data| data.insert_temp(held_id, None::<usize>));
        } else if let Some(held) = held
            && !pressed
            && response.dragged()
        {
            shift(curve, held, on_curve(area, mouse));
        }
    }

    let painter = ui.painter();
    painter.rect_filled(whole, 0.0, Color32::from_gray(24));
    let faint = Stroke::new(1.0, Color32::from_gray(52));
    for step in 0..=4 {
        let share = step as f32 / 4.0;
        let (x, y) = (
            area.left() + area.width() * share,
            area.top() + area.height() * share,
        );
        painter.line_segment([pos2(x, area.top()), pos2(x, area.bottom())], faint);
        painter.line_segment([pos2(area.left(), y), pos2(area.right(), y)], faint);
    }
    painter.line_segment([area.left_bottom(), area.right_top()], faint);
    let values = point_curve(curve, 128);
    let line = values
        .iter()
        .enumerate()
        .map(|(index, value)| on_screen(area, (index as f64 / 127.0 * 255.0, value * 255.0)));
    painter.add(Shape::line(line.collect(), Stroke::new(1.6, color)));
    for point in curve.points() {
        painter.circle_filled(on_screen(area, *point), 3.5, color);
    }
    response
        .on_hover_text("Click to add a point, drag to move it, double-click a point to remove it.");
}

fn on_screen(area: Rect, (x, y): Point) -> Pos2 {
    pos2(
        area.left() + x as f32 / 255.0 * area.width(),
        area.bottom() - y as f32 / 255.0 * area.height(),
    )
}

fn on_curve(area: Rect, mouse: Pos2) -> Point {
    let x = (mouse.x - area.left()) / area.width();
    let y = (area.bottom() - mouse.y) / area.height();
    let tone = |share: f32| (f64::from(share.clamp(0.0, 1.0)) * 255.0).round();
    (tone(x), tone(y))
}

fn nearest(curve: &Curve, area: Rect, mouse: Pos2) -> Option<usize> {
    let points = curve.points().iter().enumerate();
    points
        .map(|(index, point)| (index, on_screen(area, *point).distance(mouse)))
        .filter(|(_, gap)| *gap <= GRAB_DISTANCE)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(index, _)| index)
}

/// Returns where the new point is, or None if there is no room for it.
fn add(curve: &mut Curve, point: Point) -> Option<usize> {
    let points = curve.points();
    if points.iter().any(|(x, _)| (x - point.0).abs() < CLOSEST) {
        return None;
    }
    let index = points.partition_point(|(x, _)| *x < point.0);
    *curve = Curve::new(points.iter().copied().chain([point]))?;
    Some(index)
}

/// Points keep their order.
fn shift(curve: &mut Curve, index: usize, (x, y): Point) {
    let mut points = curve.points().to_vec();
    if index >= points.len() {
        return;
    }
    let low = if index > 0 {
        points[index - 1].0 + CLOSEST
    } else {
        0.0
    };
    let high = points
        .get(index + 1)
        .map_or(255.0, |(next, _)| next - CLOSEST);
    points[index] = (x.min(high).max(low), y);
    if let Some(moved) = Curve::new(points) {
        *curve = moved;
    }
}

/// The ends stay.
fn remove(curve: &mut Curve, index: usize) {
    let mut points = curve.points().to_vec();
    if index > 0 && index + 1 < points.len() {
        points.remove(index);
        if let Some(left) = Curve::new(points) {
            *curve = left;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::{Event, PointerButton};
    use egui_kittest::Harness;
    use egui_kittest::kittest::Queryable;

    #[test]
    fn points_keep_their_order_and_distance() {
        let mut curve = Curve::default();
        assert_eq!(add(&mut curve, (128.0, 150.0)), Some(1));
        assert_eq!(add(&mut curve, (130.0, 10.0)), None);
        shift(&mut curve, 1, (999.0, 200.0));
        assert_eq!(curve.points()[1], (251.0, 200.0));
        shift(&mut curve, 1, (-5.0, 200.0));
        assert_eq!(curve.points()[1], (4.0, 200.0));
        shift(&mut curve, 0, (90.0, 30.0));
        assert_eq!(curve.points()[0], (0.0, 30.0));
        for end in [0, 2, 9] {
            remove(&mut curve, end);
        }
        assert_eq!(curve.points().len(), 3);
        remove(&mut curve, 1);
        assert_eq!(curve.points(), [(0.0, 30.0), (255.0, 255.0)]);
    }

    #[test]
    fn a_click_adds_a_drag_moves_and_a_double_click_removes() {
        let mut harness = Harness::builder()
            .with_size(vec2(320.0, 500.0))
            .with_step_dt(1.0 / 60.0)
            .build_ui_state(
                |ui, look: &mut LookSettings| show(ui, look, &mut Channel::Red),
                LookSettings::default(),
            );
        let middle = harness.get_by_label("Curve").rect().center();
        let button = |harness: &mut Harness<LookSettings>, pos, pressed| {
            harness.event(Event::PointerMoved(pos));
            harness.event(Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: Default::default(),
            });
            harness.step();
        };
        let up = middle - vec2(0.0, 40.0);
        button(&mut harness, up, true);
        assert_eq!(harness.state().curve_red.points().len(), 3);
        let to = up - vec2(20.0, 20.0);
        harness.event(Event::PointerMoved(to));
        harness.step();
        button(&mut harness, to, false);
        let (x, y) = harness.state().curve_red.points()[1];
        assert!(x < 125.0 && y > 190.0, "{x} {y}");
        let expected = LookSettings {
            curve_red: harness.state().curve_red.clone(),
            ..Default::default()
        };
        assert_eq!(*harness.state(), expected);

        harness.run_steps(40);
        for _ in 0..2 {
            button(&mut harness, to, true);
            button(&mut harness, to, false);
        }
        assert_eq!(*harness.state(), LookSettings::default());
    }
}
