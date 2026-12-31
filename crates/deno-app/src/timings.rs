//! `--timings`: moves every Basic slider, or scrolls through the library, and measures what each
//! move costs.

use std::time::Instant;

use deno_core::settings::EditState;

use crate::panels::basic::SECTIONS;

const MOVES: usize = 30;

pub struct Timings {
    step: usize,
    last_frame: Option<Instant>,
    /// For the plain photo, then with every slider in use: rendering, and whole frames.
    renders: [Vec<f64>; 2],
    frames: [Vec<f64>; 2],
}

impl Timings {
    pub fn new() -> Self {
        Self {
            step: 0,
            last_frame: None,
            renders: Default::default(),
            frames: Default::default(),
        }
    }

    fn sliders() -> usize {
        SECTIONS.iter().map(|(_, controls)| controls.len()).sum()
    }

    /// The next move, or None when all are done.
    pub fn next(&mut self) -> Option<EditState> {
        let total = Self::sliders() * MOVES;
        let round = self.step / total;
        if round >= 2 {
            return None;
        }
        let now = Instant::now();
        if let Some(last) = self.last_frame.replace(now)
            && !self.step.is_multiple_of(total)
        {
            self.frames[round].push((now - last).as_secs_f64() * 1000.0);
        }
        let (slider, move_) = (self.step % total / MOVES, self.step % MOVES);
        self.step += 1;

        let mut edits = EditState::default();
        let controls = || SECTIONS.iter().flat_map(|(_, controls)| *controls);
        if round == 1 {
            for control in controls() {
                *(control.field)(&mut edits.tone) =
                    control.low + (control.high - control.low) * 0.6;
            }
            edits.look.hue = [20.0; 8];
            edits.look.shadow_sat = 20.0;
            edits.look.sharpen_masking = 50.0;
        }
        let control = controls().nth(slider)?;
        let share = (move_ + 1) as f64 / (MOVES + 1) as f64;
        *(control.field)(&mut edits.tone) = control.low + (control.high - control.low) * share;
        Some(edits)
    }

    pub fn rendered(&mut self, milliseconds: f64) {
        let round = (self.step.saturating_sub(1)) / (Self::sliders() * MOVES);
        self.renders[round.min(1)].push(milliseconds);
    }

    pub fn report(mut self, card: &str, render: [u32; 2], window: [u32; 2]) -> String {
        let mut text = format!(
            "window {} x {}, photo rendered at {} x {}, on {card}\n",
            window[0], window[1], render[0], render[1]
        );
        for (round, name) in ["one slider in use", "every slider in use"]
            .iter()
            .enumerate()
        {
            text += &format!("{name}:\n");
            for (what, times) in [
                ("render", &mut self.renders[round]),
                ("whole frame", &mut self.frames[round]),
            ] {
                times.sort_by(f64::total_cmp);
                let at = |share: f64| {
                    times
                        .get(((times.len() as f64 - 1.0) * share) as usize)
                        .copied()
                        .unwrap_or(f64::NAN)
                };
                let (typical, most, slowest) = (at(0.5), at(0.99), at(1.0));
                text += &format!(
                    "  {what:<12} typical {typical:5.1} ms, 99 of 100 under {most:5.1} ms, slowest {slowest:5.1} ms ({} moves)\n",
                    times.len()
                );
            }
        }
        text
    }
}

const SCROLL_FRAMES: usize = 900;

/// The whole library from top to bottom, faster than anyone can look at it.
pub struct Scrolling {
    step: usize,
    last_frame: Option<Instant>,
    frames: Vec<f64>,
}

impl Scrolling {
    pub fn new() -> Self {
        Self {
            step: 0,
            last_frame: None,
            frames: Vec::new(),
        }
    }

    /// How far down to be next, as a share of the whole, or None when at the end.
    pub fn next(&mut self) -> Option<f32> {
        let now = Instant::now();
        if let Some(last) = self.last_frame.replace(now) {
            self.frames.push((now - last).as_secs_f64() * 1000.0);
        }
        self.step += 1;
        (self.step <= SCROLL_FRAMES).then(|| self.step as f32 / SCROLL_FRAMES as f32)
    }

    pub fn report(mut self, photos: &str, height: f32) -> String {
        self.frames.sort_by(f64::total_cmp);
        let at = |share: f64| self.frames[((self.frames.len() - 1) as f64 * share) as usize];
        format!(
            "scrolled past {photos}, {:.0} points a frame\n  whole frame  typical {:.1} ms, 99 of 100 under {:.1} ms, slowest {:.1} ms\n",
            height / SCROLL_FRAMES as f32,
            at(0.5),
            at(0.99),
            at(1.0)
        )
    }
}
