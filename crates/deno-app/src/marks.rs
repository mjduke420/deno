//! Stars, flags and colour labels: their keys, menu and look, the same everywhere.

use std::f32::consts::TAU;

use deno_core::catalog::{Catalog, ColorLabel, Flag, MAX_RATING, Photo};
use eframe::egui::{
    Color32, Context, Key, Mesh, Painter, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind,
    Ui, Vec2, pos2, vec2,
};

use crate::theme;

const STAR: Color32 = Color32::from_rgb(235, 200, 90);
const STAR_WIDTH: f32 = 13.0;
const PICKED: Color32 = Color32::from_rgb(120, 220, 120);
const REJECTED: Color32 = Color32::from_rgb(230, 110, 110);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    Rating(u8),
    Flag(Flag),
    Label(Option<ColorLabel>),
}

impl Mark {
    /// All in one go, however many photos. Returns how many were changed.
    pub fn save(self, catalog: &Catalog, photos: &[i64]) -> deno_core::catalog::Result<usize> {
        match self {
            Self::Rating(rating) => catalog.set_rating(photos, rating),
            Self::Flag(flag) => catalog.set_flag(photos, flag),
            Self::Label(label) => catalog.set_color_label(photos, label),
        }
    }

    pub fn put_on(self, photo: &mut Photo) {
        match self {
            Self::Rating(rating) => photo.rating = rating,
            Self::Flag(flag) => photo.flag = flag,
            Self::Label(label) => photo.color_label = label,
        }
    }

    fn is_on(self, photo: &Photo) -> bool {
        let mut marked = photo.clone();
        self.put_on(&mut marked);
        marked == *photo
    }

    pub fn describe(self) -> String {
        match self {
            Self::Rating(0) => "no stars".into(),
            Self::Rating(1) => "1 star".into(),
            Self::Rating(stars) => format!("{stars} stars"),
            Self::Flag(flag) => flag_name(flag).to_lowercase(),
            Self::Label(None) => "no label".into(),
            Self::Label(Some(label)) => format!("{} label", label.name()),
        }
    }

    /// Lightroom's keys: 0 to 5, P X U, 6 to 9 and the one beside the 1.
    pub fn pressed(context: &Context) -> Option<Self> {
        if context.egui_wants_keyboard_input() && context.text_edit_focused() {
            return None;
        }
        const KEYS: [(Key, Mark); 14] = [
            (Key::Num0, Mark::Rating(0)),
            (Key::Num1, Mark::Rating(1)),
            (Key::Num2, Mark::Rating(2)),
            (Key::Num3, Mark::Rating(3)),
            (Key::Num4, Mark::Rating(4)),
            (Key::Num5, Mark::Rating(5)),
            (Key::P, Mark::Flag(Flag::Pick)),
            (Key::X, Mark::Flag(Flag::Reject)),
            (Key::U, Mark::Flag(Flag::None)),
            (Key::Num6, Mark::Label(Some(ColorLabel::Red))),
            (Key::Num7, Mark::Label(Some(ColorLabel::Yellow))),
            (Key::Num8, Mark::Label(Some(ColorLabel::Green))),
            (Key::Num9, Mark::Label(Some(ColorLabel::Blue))),
            (Key::Backtick, Mark::Label(None)),
        ];
        context.input(|input| {
            if input.modifiers.any() {
                return None;
            }
            let pressed = KEYS.iter().find(|(key, _)| input.key_pressed(*key));
            pressed.map(|(_, mark)| *mark)
        })
    }
}

pub fn flag_name(flag: Flag) -> &'static str {
    match flag {
        Flag::None => "Unflagged",
        Flag::Pick => "Picked",
        Flag::Reject => "Rejected",
    }
}

pub fn label_name(label: Option<ColorLabel>) -> String {
    let Some(label) = label else {
        return "No label".into();
    };
    let (first, rest) = label.name().split_at(1);
    first.to_uppercase() + rest
}

pub fn color_of(label: ColorLabel) -> Color32 {
    let [red, green, blue] = match label {
        ColorLabel::Red => [220, 70, 70],
        ColorLabel::Yellow => [220, 190, 60],
        ColorLabel::Green => [90, 190, 90],
        ColorLabel::Blue => [80, 140, 230],
        ColorLabel::Purple => [160, 100, 210],
    };
    Color32::from_rgb(red, green, blue)
}

/// Drawn, because the font has no stars. Those not earned are dots.
fn paint_stars(painter: &Painter, left_center: Pos2, rating: u8) {
    for place in 0..MAX_RATING {
        let center = left_center + vec2(STAR_WIDTH * (f32::from(place) + 0.5), 0.0);
        if place < rating {
            paint_star(painter, center);
        } else {
            painter.circle_filled(center, 1.2, Color32::from_gray(0x70));
        }
    }
}

fn paint_star(painter: &Painter, center: Pos2) {
    let points: Vec<Pos2> = (0..10)
        .map(|n| {
            let radius = if n % 2 == 0 { 5.8 } else { 2.5 };
            center + Vec2::angled(TAU * (n as f32 / 10.0 - 0.25)) * radius
        })
        .collect();
    let mut inside = Mesh::default();
    inside.colored_vertex(center, STAR);
    for (n, point) in (0..10).zip(&points) {
        inside.colored_vertex(*point, STAR);
        inside.add_triangle(0, n + 1, (n + 1) % 10 + 1);
    }
    painter.add(inside);
    // Smooths the edge.
    painter.add(Shape::closed_line(points, Stroke::new(0.8, STAR)));
}

/// The right-click menu's marks, ticked where all these photos have them.
pub fn menu(ui: &mut Ui, photos: &[&Photo]) -> Option<Mark> {
    ui.set_min_width(170.0);
    let mut chosen = None;
    let mut item = |ui: &mut Ui, mark: Mark, text: RichText| {
        let ticked = !photos.is_empty() && photos.iter().all(|photo| mark.is_on(photo));
        let response = ui.selectable_label(ticked, text);
        if let Mark::Rating(rating @ 1..) = mark {
            let width = STAR_WIDTH * f32::from(MAX_RATING);
            let left = pos2(ui.max_rect().right() - width, response.rect.center().y);
            paint_stars(ui.painter(), left, rating);
        }
        if response.clicked() {
            chosen = Some(mark);
            ui.close();
        }
    };
    for rating in (0..=MAX_RATING).rev() {
        let mark = Mark::Rating(rating);
        let text = if rating == 0 {
            "No stars".into()
        } else {
            mark.describe()
        };
        item(ui, mark, RichText::new(text));
    }
    ui.separator();
    for flag in [Flag::Pick, Flag::Reject, Flag::None] {
        item(ui, Mark::Flag(flag), RichText::new(flag_name(flag)));
    }
    ui.separator();
    for label in ColorLabel::ALL.map(Some).into_iter().chain([None]) {
        let color = label.map_or(theme::TEXT, color_of);
        item(
            ui,
            Mark::Label(label),
            RichText::new(label_name(label)).color(color),
        );
    }
    chosen
}

/// The same marks in one line, for a selection.
pub fn bar(ui: &mut Ui) -> Option<Mark> {
    let mut chosen = None;
    let mut button = |ui: &mut Ui, mark: Mark, text: RichText, hint: &str| {
        if ui.button(text).on_hover_text(hint).clicked() {
            chosen = Some(mark);
        }
    };
    let (star, _) = ui.allocate_exact_size(vec2(STAR_WIDTH, STAR_WIDTH), Sense::hover());
    paint_star(ui.painter(), star.center());
    for rating in 0..=MAX_RATING {
        let mark = Mark::Rating(rating);
        let hint = format!("{} (key {rating})", mark.describe());
        button(ui, mark, RichText::new(rating.to_string()), &hint);
    }
    ui.separator();
    for (flag, text, key) in [
        (Flag::Pick, RichText::new("Pick").color(PICKED), "Key P"),
        (
            Flag::Reject,
            RichText::new("Reject").color(REJECTED),
            "Key X",
        ),
        (Flag::None, RichText::new("Unflag"), "Key U"),
    ] {
        button(ui, Mark::Flag(flag), text, key);
    }
    ui.separator();
    for (label, key) in ColorLabel::ALL
        .into_iter()
        .zip(["Key 6", "Key 7", "Key 8", "Key 9", "No key"])
    {
        let text = RichText::new(label_name(Some(label))).color(color_of(label));
        button(ui, Mark::Label(Some(label)), text, key);
    }
    button(ui, Mark::Label(None), RichText::new("No label"), "Key `");
    chosen
}

/// Stars on the left of a line under the photo and its flag on the right.
pub fn paint_line(painter: &Painter, line: Rect, photo: &Photo) {
    paint_stars(painter, line.left_center(), photo.rating);
    let middle = line.right_center() - vec2(7.0, 0.0);
    match photo.flag {
        Flag::None => {}
        Flag::Pick => {
            let pole = middle.x - 4.0;
            let top = middle.y - 6.0;
            painter.line_segment(
                [pos2(pole, top), pos2(pole, top + 12.0)],
                Stroke::new(1.5, PICKED),
            );
            let cloth = vec![
                pos2(pole, top),
                pos2(pole + 9.0, top + 3.5),
                pos2(pole, top + 7.0),
            ];
            painter.add(Shape::convex_polygon(cloth, PICKED, Stroke::NONE));
        }
        Flag::Reject => {
            for side in [-1.0, 1.0] {
                let arm = vec2(4.5 * side, 4.5);
                painter.line_segment([middle - arm, middle + arm], Stroke::new(2.0, REJECTED));
            }
        }
    }
}

pub fn paint_label(painter: &Painter, corner: Pos2, label: ColorLabel) {
    let square = Rect::from_min_max(corner + vec2(-16.0, 4.0), corner + vec2(-4.0, 16.0));
    painter.rect_filled(square, 2.0, color_of(label));
    let edge = Stroke::new(1.0, Color32::from_gray(0x14));
    painter.rect_stroke(square, 2.0, edge, StrokeKind::Outside);
}
