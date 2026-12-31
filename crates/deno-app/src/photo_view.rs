//! Where the photo is on screen: fitted or zoomed, and moved about.
//!
//! Works in physical pixels, so that at 100% one pixel of the photo is one of the screen.

use eframe::egui::{Pos2, Rect, Vec2, pos2, vec2};

const MOST_ZOOM: f32 = 8.0;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PhotoView {
    /// Screen pixels per photo pixel, and the point of the photo in the middle. None while the
    /// whole photo is fitted, which it then stays as the window changes size.
    zoomed: Option<(f32, Pos2)>,
}

/// The canvas and the photo it shows.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub canvas: Rect,
    pub photo: Vec2,
}

impl Frame {
    fn fitting_zoom(&self) -> f32 {
        let share = self.canvas.size() / self.photo;
        share.x.min(share.y).max(1e-4)
    }
}

impl PhotoView {
    pub fn is_fitted(&self) -> bool {
        self.zoomed.is_none()
    }

    pub fn zoom(&self, frame: &Frame) -> f32 {
        self.zoomed.map_or(frame.fitting_zoom(), |(zoom, _)| zoom)
    }

    /// Where the photo goes, on whole pixels: half a pixel off would blur it.
    pub fn place(&self, frame: &Frame) -> Rect {
        let (zoom, middle) = match self.zoomed {
            Some((zoom, middle)) => (zoom, held_in(middle, zoom, frame)),
            None => (frame.fitting_zoom(), (frame.photo / 2.0).to_pos2()),
        };
        let size = (frame.photo * zoom).round();
        let corner = frame.canvas.center() - middle.to_vec2() * zoom;
        Rect::from_min_size(corner.round(), size)
    }

    /// Zoom by a factor and keep what is under the mouse there.
    pub fn zoom_at(&mut self, frame: &Frame, mouse: Pos2, factor: f32) {
        let zoom = self.zoom(frame) * factor;
        self.zoom_to(frame, mouse, zoom);
    }

    /// Between the whole photo and 100%.
    pub fn toggle(&mut self, frame: &Frame, mouse: Pos2) {
        if self.is_fitted() {
            self.zoom_to(frame, mouse, 1.0);
        } else {
            self.zoomed = None;
        }
    }

    fn zoom_to(&mut self, frame: &Frame, mouse: Pos2, zoom: f32) {
        let fitting = frame.fitting_zoom();
        let zoom = zoom.min(MOST_ZOOM.max(fitting));
        if zoom <= fitting {
            self.zoomed = None;
            return;
        }
        let place = self.place(frame);
        let mouse = mouse.clamp(place.min, place.max);
        let under = (mouse - place.min) / self.zoom(frame);
        let middle = under + (frame.canvas.center() - mouse) / zoom;
        self.zoomed = Some((zoom, held_in(middle.to_pos2(), zoom, frame)));
    }

    pub fn drag(&mut self, frame: &Frame, by: Vec2) {
        if let Some((zoom, middle)) = self.zoomed {
            self.zoomed = Some((zoom, held_in(middle - by / zoom, zoom, frame)));
        }
    }
}

/// The nearest middle that leaves no gap beside the photo, or centres it if there has to be one.
fn held_in(middle: Pos2, zoom: f32, frame: &Frame) -> Pos2 {
    let hold = |middle: f32, canvas: f32, photo: f32| {
        let half = canvas / zoom / 2.0;
        if half * 2.0 >= photo {
            photo / 2.0
        } else {
            middle.clamp(half, photo - half)
        }
    };
    let canvas = frame.canvas.size();
    pos2(
        hold(middle.x, canvas.x, frame.photo.x),
        hold(middle.y, canvas.y, frame.photo.y),
    )
}

/// The size to render at for a zoom: a pixel for each one on screen, but never more than the
/// photo has.
pub fn render_size(photo: Vec2, zoom: f32) -> [u32; 2] {
    let size = (photo * zoom.min(1.0)).round().max(vec2(1.0, 1.0));
    [size.x as u32, size.y as u32]
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME: Frame = Frame {
        canvas: Rect {
            min: pos2(100.0, 50.0),
            max: pos2(1600.0, 1050.0),
        },
        photo: vec2(6000.0, 4000.0),
    };

    #[test]
    fn a_fitted_photo_fills_the_canvas_and_follows_it() {
        let view = PhotoView::default();
        assert_eq!(view.place(&FRAME), FRAME.canvas);
        let portrait = Frame {
            photo: vec2(4000.0, 6000.0),
            ..FRAME
        };
        let place = view.place(&portrait);
        assert_eq!(place.height(), 1000.0);
        assert_eq!(place.center().x, FRAME.canvas.center().x + 0.5);
        assert_eq!(render_size(FRAME.photo, view.zoom(&FRAME)), [1500, 1000]);
    }

    #[test]
    fn double_click_goes_to_100_percent_where_the_mouse_is_and_back() {
        let mut view = PhotoView::default();
        let mouse = pos2(700.0, 450.0);
        view.toggle(&FRAME, mouse);
        assert_eq!(view.zoom(&FRAME), 1.0);
        // A quarter of a pixel per screen pixel before: that spot was at (2400, 1600).
        let place = view.place(&FRAME);
        assert_eq!(mouse - place.min, vec2(2400.0, 1600.0));
        assert_eq!(place.size(), FRAME.photo);
        view.toggle(&FRAME, mouse);
        assert!(view.is_fitted());
    }

    #[test]
    fn zooming_keeps_what_is_under_the_mouse() {
        let mut view = PhotoView::default();
        view.zoom_at(&FRAME, FRAME.canvas.center(), 6.0);
        let mouse = pos2(900.0, 700.0);
        let under = |view: &PhotoView| (mouse - view.place(&FRAME).min) / view.zoom(&FRAME);
        let before = under(&view);
        view.zoom_at(&FRAME, mouse, 1.25);
        assert!((under(&view) - before).length() < 1.0);
    }

    #[test]
    fn a_photo_cannot_be_lost_off_the_edge_or_zoomed_away() {
        let mut view = PhotoView::default();
        view.drag(&FRAME, vec2(500.0, 500.0));
        assert!(view.is_fitted());
        view.toggle(&FRAME, FRAME.canvas.center());
        view.drag(&FRAME, vec2(1e6, -1e6));
        let place = view.place(&FRAME);
        assert_eq!(place.left(), FRAME.canvas.left());
        assert_eq!(place.bottom(), FRAME.canvas.bottom());
        view.zoom_at(&FRAME, FRAME.canvas.center(), 1000.0);
        assert_eq!(view.zoom(&FRAME), MOST_ZOOM);
        assert_eq!(render_size(FRAME.photo, MOST_ZOOM), [6000, 4000]);
        view.zoom_at(&FRAME, FRAME.canvas.center(), 0.0001);
        assert!(view.is_fitted());
    }

    #[test]
    fn a_canvas_with_no_room_is_survived() {
        let none = Frame {
            canvas: Rect::from_min_size(pos2(5.0, 5.0), Vec2::ZERO),
            ..FRAME
        };
        let mut view = PhotoView::default();
        view.zoom_at(&none, pos2(5.0, 5.0), 2.0);
        view.toggle(&none, pos2(5.0, 5.0));
        assert!(view.place(&none).is_finite());
        assert_eq!(render_size(none.photo, view.zoom(&none).min(1e-9)), [1, 1]);
    }
}
