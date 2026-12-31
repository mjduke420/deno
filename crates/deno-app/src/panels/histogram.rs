//! How often each tone occurs in the picture on screen, with a lamp in each corner that lights
//! when shadows or highlights are cut off.

use deno_engine::Tones;
use eframe::egui::{
    Color32, Mesh, Rect, Role, Sense, Stroke, StrokeKind, Ui, WidgetInfo, pos2, vec2,
};

use crate::theme;

const HEIGHT: f32 = 110.0;
/// A tenth of a percent of the pixels is worth a lamp.
const WORTH_SAYING: f64 = 0.001;
const COLORS: [[u8; 3]; 3] = [[230, 80, 80], [90, 210, 110], [90, 150, 240]];

pub fn show(ui: &mut Ui, tones: Option<&Tones>) {
    let size = vec2(ui.available_width(), HEIGHT);
    let (area, response) = ui.allocate_exact_size(size, Sense::hover());
    let (dark, bright) = tones.map_or((false, false), clipped);
    response.widget_info(|| {
        let name = match (dark, bright) {
            (false, false) => "Histogram",
            (true, false) => "Histogram, shadows clipped",
            (false, true) => "Histogram, highlights clipped",
            (true, true) => "Histogram, shadows and highlights clipped",
        };
        WidgetInfo::labeled(Role::Image, true, name)
    });
    let painter = ui.painter().with_clip_rect(area);
    painter.rect_filled(area, 0.0, Color32::from_gray(24));
    for quarter in 1..4 {
        let x = area.left() + area.width() * quarter as f32 / 4.0;
        let line = Stroke::new(1.0, Color32::from_gray(48));
        painter.line_segment([pos2(x, area.top()), pos2(x, area.bottom())], line);
    }
    if let Some(tones) = tones {
        // Square roots, or the commonest tone would flatten all the others.
        let most = tones.counts.iter().flatten().max().copied().unwrap_or(0);
        let most = f64::from(most.max(1)).sqrt();
        for (counts, [red, green, blue]) in tones.counts.iter().zip(COLORS) {
            let color = Color32::from_rgba_unmultiplied(red, green, blue, 110);
            let mut hill = Mesh::default();
            for (tone, count) in (0_u32..).zip(counts) {
                let x = area.left() + area.width() * tone as f32 / 255.0;
                let height = (f64::from(*count).sqrt() / most) as f32 * area.height();
                hill.colored_vertex(pos2(x, area.bottom()), color);
                hill.colored_vertex(pos2(x, area.bottom() - height), color);
                if tone > 0 {
                    let first = (tone - 1) * 2;
                    hill.add_triangle(first, first + 1, first + 2);
                    hill.add_triangle(first + 1, first + 2, first + 3);
                }
            }
            painter.add(hill);
        }
    }
    let border = Stroke::new(1.0, theme::BORDER);
    for (lit, left) in [(dark, area.left() + 4.0), (bright, area.right() - 13.0)] {
        let lamp = Rect::from_min_size(pos2(left, area.top() + 4.0), vec2(9.0, 9.0));
        painter.rect_filled(lamp, 0.0, Color32::from_gray(if lit { 245 } else { 70 }));
        painter.rect_stroke(lamp, 0.0, border, StrokeKind::Outside);
    }
    painter.rect_stroke(area, 0.0, border, StrokeKind::Inside);
    response.on_hover_text(
        "The tones in the picture on screen.\nThe squares light up when shadows or highlights are cut off.",
    );
}

fn clipped(tones: &Tones) -> (bool, bool) {
    (tones.crushed > WORTH_SAYING, tones.blown > WORTH_SAYING)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_few_pixels_light_no_lamp() {
        let tones = |crushed, blown| Tones {
            counts: Default::default(),
            crushed,
            blown,
        };
        assert_eq!(clipped(&tones(0.0009, 0.0)), (false, false));
        assert_eq!(clipped(&tones(0.002, 0.0)), (true, false));
        assert_eq!(clipped(&tones(0.0, 0.5)), (false, true));
    }
}
