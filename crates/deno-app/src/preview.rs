//! Renders what the window shows, on the same card that draws the window.

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

use deno_core::settings::{EditState, LensSettings};
use deno_engine::{Counting, Engine, Lens, Photo, Tones};
use deno_gpu::{Error, Gpu};
use eframe::egui::TextureId;
use eframe::egui_wgpu::RenderState;

use crate::loading::RETRY;

/// How long a slider or a zoom has to rest before a large render.
const SETTLE: Duration = Duration::from_millis(150);
/// Renders up to this many pixels are quick enough to do on every move: about 8 ms on an RTX
/// 3090 for 2.5 million.
const QUICK: u64 = 5_000_000;

pub struct Preview {
    gpu: Arc<Gpu>,
    engine: Engine,
    window: RenderState,
    source: Option<(Photo, Lens)>,
    /// Straightened copies at the sizes last used, which a slider does not change.
    straight: Vec<(LensSettings, Photo)>,
    texture: Option<TextureId>,
    shown: Option<Shown>,
    moved: Instant,
    /// After the card had no room: when to try again.
    retry: Option<Instant>,
    pub problem: Option<String>,
    counting: VecDeque<Counting>,
    /// Of the picture on screen, a frame or so behind it.
    pub tones: Option<Tones>,
}

#[derive(Clone, PartialEq)]
struct Shown {
    size: [u32; 2],
    edits: EditState,
}

/// What to do about the picture on screen.
#[derive(Debug, PartialEq)]
enum Plan {
    Nothing,
    Render([u32; 2]),
    Wait(Duration),
}

/// `wanted` is the sharpest useful size and `fitted` the size of the whole photo on screen.
fn plan(
    shown: Option<&Shown>,
    edits: &EditState,
    wanted: [u32; 2],
    fitted: [u32; 2],
    rested: Duration,
) -> Plan {
    let quick = |[width, height]: [u32; 2]| u64::from(width) * u64::from(height) <= QUICK;
    match shown {
        Some(shown) if shown.edits == *edits && shown.size == wanted => Plan::Nothing,
        // Another size only makes it sharper, so it can wait for the zoom to come to rest.
        Some(shown) if shown.edits == *edits => match SETTLE.checked_sub(rested) {
            Some(left) if !left.is_zero() => Plan::Wait(left),
            _ => Plan::Render(wanted),
        },
        _ if quick(wanted) => Plan::Render(wanted),
        _ => Plan::Render(fitted),
    }
}

impl Preview {
    pub fn new(gpu: Arc<Gpu>, window: RenderState) -> Result<Self, Error> {
        Ok(Self {
            engine: Engine::new(&gpu)?,
            gpu,
            window,
            source: None,
            straight: Vec::new(),
            texture: None,
            shown: None,
            moved: Instant::now(),
            retry: None,
            problem: None,
            counting: VecDeque::new(),
            tones: None,
        })
    }

    pub fn open(&mut self, photo: Photo, lens: Lens) {
        self.source = Some((photo, lens));
        self.straight.clear();
        self.shown = None;
        self.retry = None;
        self.problem = None;
        self.counting.clear();
        self.tones = None;
    }

    pub fn close(&mut self) {
        self.source = None;
        self.straight.clear();
        self.shown = None;
        self.retry = None;
        self.problem = None;
        self.counting.clear();
        self.tones = None;
    }

    /// The zoom or the window's size changed.
    pub fn stir(&mut self) {
        self.moved = Instant::now();
    }

    /// Bring the picture up to date. Returns when to look again, if it is not finished.
    pub fn update(
        &mut self,
        edits: &EditState,
        wanted: [u32; 2],
        fitted: [u32; 2],
    ) -> Option<Duration> {
        self.receive_tones();
        let wait = self.update_picture(edits, wanted, fitted);
        if self.counting.is_empty() {
            return wait;
        }
        let soon = Duration::from_millis(4);
        Some(wait.map_or(soon, |wait| wait.min(soon)))
    }

    fn receive_tones(&mut self) {
        while let Some(counting) = self.counting.front()
            && let Some(tones) = counting.tones(&self.gpu)
        {
            // Without them there is no histogram for a moment, which is no reason to complain.
            self.tones = tones.ok().or(self.tones.take());
            self.counting.pop_front();
        }
    }

    fn update_picture(
        &mut self,
        edits: &EditState,
        wanted: [u32; 2],
        fitted: [u32; 2],
    ) -> Option<Duration> {
        self.source.as_ref()?;
        let now = Instant::now();
        if let Some(wait) = self.retry.and_then(|at| at.checked_duration_since(now)) {
            return Some(wait);
        }
        self.retry = None;
        let changed = self
            .shown
            .as_ref()
            .is_some_and(|shown| shown.edits != *edits);
        if changed {
            self.moved = now;
        }
        match plan(self.shown.as_ref(), edits, wanted, fitted, now - self.moved) {
            Plan::Nothing => None,
            Plan::Wait(time) => Some(time),
            Plan::Render(size) => match self.render(edits, size) {
                Ok(()) => {
                    self.problem = None;
                    self.shown = Some(Shown {
                        size,
                        edits: edits.clone(),
                    });
                    (size != wanted).then_some(SETTLE)
                }
                Err(error) => {
                    // The last picture stays up. Other programs come and go on the card.
                    self.straight.clear();
                    self.problem = Some(error.to_string());
                    self.retry = Some(Instant::now() + RETRY);
                    Some(RETRY)
                }
            },
        }
    }

    pub fn texture(&self) -> Option<TextureId> {
        self.shown.as_ref().and(self.texture)
    }

    /// Whether what is on screen is as sharp as it will get.
    pub fn is_finished(&self, edits: &EditState, wanted: [u32; 2]) -> bool {
        let shown = self.shown.as_ref();
        shown.is_some_and(|shown| shown.size == wanted && shown.edits == *edits)
            && self.counting.is_empty()
    }

    fn render(&mut self, edits: &EditState, size: [u32; 2]) -> Result<(), Error> {
        let straight = self.straight(&edits.lens, size)?;
        let developed = self
            .engine
            .develop(&self.gpu, &straight, &edits.tone, &edits.look)?;
        let texture = self.engine.texture(&self.gpu, &developed)?;
        self.counting
            .push_back(self.engine.count_tones(&self.gpu, &developed)?);
        let view = texture.create_view(&Default::default());
        let mut renderer = self.window.renderer.write();
        let (device, filter) = (&self.gpu.device, wgpu::FilterMode::Linear);
        match self.texture {
            Some(id) => renderer.update_egui_texture_from_wgpu_texture(device, &view, filter, id),
            None => self.texture = Some(renderer.register_native_texture(device, &view, filter)),
        }
        Ok(())
    }

    fn straight(&mut self, settings: &LensSettings, size: [u32; 2]) -> Result<Photo, Error> {
        let known = self
            .straight
            .iter()
            .position(|(lens, photo)| lens == settings && [photo.width, photo.height] == size);
        let found = match known {
            Some(index) => self.straight.remove(index),
            None => {
                let Some((photo, lens)) = &self.source else {
                    return Err(Error::Failed("no photo is open".into()));
                };
                let small = self.engine.reduced(&self.gpu, photo, size[0], size[1])?;
                let straight = self
                    .engine
                    .correct_lens(&self.gpu, &small, lens, settings)?;
                (settings.clone(), straight)
            }
        };
        // The latest first; the second is for going back and forth between a quick render and a
        // sharp one.
        let photo = found.1.clone();
        self.straight.insert(0, found);
        self.straight.truncate(2);
        Ok(photo)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FITTED: [u32; 2] = [1500, 1000];
    const FULL: [u32; 2] = [6000, 4000];

    fn shown(size: [u32; 2]) -> Shown {
        Shown {
            size,
            edits: EditState::default(),
        }
    }

    fn brighter() -> EditState {
        let mut edits = EditState::default();
        edits.tone.exposure = 1.0;
        edits
    }

    #[test]
    fn a_slider_renders_at_once_and_small_while_zoomed_in() {
        let now = Duration::ZERO;
        let plan = |shown, wanted| plan(Some(&shown), &brighter(), wanted, FITTED, now);
        assert_eq!(plan(shown(FITTED), FITTED), Plan::Render(FITTED));
        assert_eq!(plan(shown(FULL), FULL), Plan::Render(FITTED));
    }

    #[test]
    fn the_sharp_picture_follows_once_things_rest() {
        let edits = EditState::default();
        let plan = |rested| plan(Some(&shown(FITTED)), &edits, FULL, FITTED, rested);
        assert_eq!(plan(SETTLE / 3), Plan::Wait(SETTLE - SETTLE / 3));
        assert_eq!(plan(SETTLE), Plan::Render(FULL));
        assert_eq!(plan(SETTLE * 9), Plan::Render(FULL));
    }

    #[test]
    fn nothing_is_rendered_twice_and_a_new_photo_does_not_wait() {
        let edits = EditState::default();
        let rested = SETTLE * 9;
        let same = plan(Some(&shown(FULL)), &edits, FULL, FITTED, rested);
        assert_eq!(same, Plan::Nothing);
        let first = plan(None, &edits, FITTED, FITTED, Duration::ZERO);
        assert_eq!(first, Plan::Render(FITTED));
    }
}
