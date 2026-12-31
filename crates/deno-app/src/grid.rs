//! Photos in rows: where each one goes, and how it is drawn.

use deno_core::catalog::Photo;
use eframe::egui::{
    Align2, Color32, FontId, Painter, Pos2, Rect, Stroke, StrokeKind, Vec2, pos2, vec2,
};

use crate::thumbs::Thumbs;
use crate::{marks, theme};

/// Longer side of a thumbnail in the grid. Most photos lie flat, so a cell is as high as those
/// need; upright ones are smaller in the same cell.
pub const THUMB: f32 = 220.0;
const CELL: Vec2 = vec2(THUMB + 12.0, THUMB * 0.68 + 12.0 + LINE);
const LINE: f32 = 20.0;
const GAP: f32 = 4.0;

/// Cells of one size, filling rows from the left. Positions are from the first cell's corner.
#[derive(Clone, Copy, Debug)]
pub struct Cells {
    pub columns: usize,
    pub count: usize,
    pub size: Vec2,
}

impl Cells {
    pub fn grid(width: f32, count: usize) -> Self {
        let columns = ((width / CELL.x) as usize).max(1);
        // The columns share what is left over, so the right edge is even.
        let size = vec2((width / columns as f32).floor(), CELL.y);
        Self {
            columns,
            count,
            size,
        }
    }

    pub fn strip(height: f32, count: usize) -> Self {
        Self {
            columns: count.max(1),
            count,
            size: vec2((height - LINE) * 1.5, height),
        }
    }

    pub fn total(&self) -> Vec2 {
        let rows = self.count.div_ceil(self.columns);
        self.size * vec2(self.columns as f32, rows as f32)
    }

    pub fn rect(&self, index: usize) -> Rect {
        let place = vec2((index % self.columns) as f32, (index / self.columns) as f32);
        Rect::from_min_size((place * self.size).to_pos2(), self.size)
    }

    pub fn at(&self, pos: Pos2) -> Option<usize> {
        if pos.x < 0.0 || pos.y < 0.0 {
            return None;
        }
        let (column, row) = (
            (pos.x / self.size.x) as usize,
            (pos.y / self.size.y) as usize,
        );
        let index = row * self.columns + column;
        (column < self.columns && index < self.count).then_some(index)
    }

    /// Those a box touches, in order.
    pub fn covered(&self, area: Rect) -> Vec<usize> {
        let first = (area.top().max(0.0) / self.size.y) as usize;
        let last = (area.bottom().max(0.0) / self.size.y) as usize;
        let end = last
            .saturating_add(1)
            .saturating_mul(self.columns)
            .min(self.count);
        let rows = first.saturating_mul(self.columns)..end;
        rows.filter(|index| self.rect(*index).shrink(GAP).intersects(area))
            .collect()
    }
}

/// How a photo stands out.
#[derive(Clone, Copy, Debug, Default)]
pub struct Emphasis {
    pub selected: bool,
    pub current: bool,
}

pub fn paint(
    painter: &Painter,
    cell: Rect,
    photo: &Photo,
    thumbs: &mut Thumbs,
    emphasis: Emphasis,
) {
    let cell = cell.shrink(GAP / 2.0);
    let fill = if emphasis.selected {
        Color32::from_rgb(0x2f, 0x4d, 0x6e)
    } else {
        Color32::from_gray(0x26)
    };
    painter.rect_filled(cell, 3.0, fill);
    if emphasis.current {
        painter.rect_stroke(
            cell,
            3.0,
            Stroke::new(2.0, theme::ACCENT),
            StrokeKind::Inside,
        );
    }
    let inner = cell.shrink(4.0);
    let line = Rect::from_min_max(
        pos2(inner.left() + 2.0, inner.bottom() - LINE + 4.0),
        inner.max,
    );
    let area = Rect::from_min_max(inner.min, pos2(inner.right(), line.top() - 2.0));

    let mut place = area;
    if let Some((texture, size)) = thumbs.get(&photo.path) {
        let share = (area.size() / size).min_elem();
        place = Rect::from_center_size(area.center(), size * share);
        let whole = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
        let tint = if photo.is_missing {
            Color32::from_white_alpha(80)
        } else {
            Color32::WHITE
        };
        painter.image(texture, place, whole, tint);
    } else {
        painter.rect_filled(area, 2.0, Color32::from_gray(0x2e));
    }
    let trouble = if photo.is_missing {
        Some("file missing")
    } else {
        thumbs.has_failed(&photo.path).then_some("can't be read")
    };
    if let Some(text) = trouble {
        let font = FontId::proportional(12.0);
        painter.text(
            area.center(),
            Align2::CENTER_CENTER,
            text,
            font,
            theme::WARNING,
        );
    }
    if let Some(label) = photo.color_label {
        marks::paint_label(painter, place.right_top(), label);
    }
    marks::paint_line(painter, line, photo);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cells_fill_the_width_and_are_found_again() {
        let cells = Cells::grid(1000.0, 10);
        assert_eq!((cells.columns, cells.size.x), (4, 250.0));
        for index in 0..10 {
            assert_eq!(cells.at(cells.rect(index).center()), Some(index));
        }
        assert_eq!(cells.at(cells.rect(10).center()), None);
        assert_eq!(cells.at(pos2(-1.0, 5.0)), None);
        assert_eq!(cells.at(pos2(1001.0, 5.0)), None);
        assert_eq!(cells.total(), vec2(1000.0, cells.size.y * 3.0));
        assert_eq!(Cells::grid(10.0, 0).total().y, 0.0);
    }

    #[test]
    fn a_box_covers_what_it_touches() {
        let cells = Cells::grid(1000.0, 10);
        let area = Rect::from_two_pos(cells.rect(6).center(), cells.rect(1).center());
        assert_eq!(cells.covered(area), [1, 2, 5, 6]);
        let below = Rect::from_min_max(pos2(0.0, 1e5), pos2(1e3, 1e6));
        assert!(cells.covered(below).is_empty());
        assert_eq!(cells.covered(Rect::EVERYTHING).len(), 10);
    }
}
