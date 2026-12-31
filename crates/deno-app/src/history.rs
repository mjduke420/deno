//! The open photo's settings, with undo.

use std::time::{Duration, Instant};

use deno_core::settings::EditState;

/// How long things have to rest before a change counts as one step.
const REST: Duration = Duration::from_millis(400);
const MOST: usize = 200;

pub struct History {
    /// What the controls change.
    pub edits: EditState,
    steps: Vec<EditState>,
    position: usize,
    /// The edits when last looked at, and when they last moved.
    seen: EditState,
    moved: Instant,
}

impl History {
    pub fn new(edits: EditState) -> Self {
        Self {
            steps: vec![edits.clone()],
            position: 0,
            seen: edits.clone(),
            moved: Instant::now(),
            edits,
        }
    }

    pub fn is_recorded(&self) -> bool {
        self.edits == self.steps[self.position]
    }

    /// To be called every frame: makes a step once a change has come to rest. `held` while the
    /// mouse button is down. Returns when to call again.
    pub fn settle(&mut self, now: Instant, held: bool) -> Option<Duration> {
        if self.edits != self.seen {
            self.seen = self.edits.clone();
            self.moved = now;
        }
        if self.is_recorded() {
            return None;
        }
        let left = REST.saturating_sub(now.saturating_duration_since(self.moved));
        if held || !left.is_zero() {
            return Some(left.max(Duration::from_millis(20)));
        }
        self.record();
        None
    }

    /// Make a step now.
    pub fn record(&mut self) {
        if self.is_recorded() {
            return;
        }
        self.steps.truncate(self.position + 1);
        self.steps.push(self.edits.clone());
        let extra = self.steps.len().saturating_sub(MOST);
        self.steps.drain(..extra);
        self.position = self.steps.len() - 1;
    }

    /// Replace everything, as one step.
    pub fn change(&mut self, edits: EditState) {
        self.record(); // what was still moving is a step of its own
        self.edits = edits;
        self.record();
    }

    pub fn undo(&mut self) {
        self.record();
        self.go_to(self.position.checked_sub(1));
    }

    pub fn redo(&mut self) {
        self.record();
        self.go_to(Some(self.position + 1));
    }

    fn go_to(&mut self, position: Option<usize>) {
        if let Some(position) = position
            && let Some(edits) = self.steps.get(position)
        {
            self.position = position;
            self.edits = edits.clone();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exposure(history: &History) -> f64 {
        history.edits.tone.exposure
    }

    #[test]
    fn one_drag_is_one_step() {
        let start = Instant::now();
        let mut history = History::new(EditState::default());
        for n in 1..=30 {
            history.edits.tone.exposure = f64::from(n) / 10.0;
            let now = start + REST * n; // slower than the rest, but the button is held
            assert!(history.settle(now, true).is_some());
        }
        assert!(!history.is_recorded());
        assert!(history.settle(start + REST * 31, false).is_none());
        assert!(history.is_recorded());
        history.undo();
        assert_eq!(exposure(&history), 0.0);
        history.redo();
        assert_eq!(exposure(&history), 3.0);
    }

    #[test]
    fn a_change_still_moving_is_the_one_taken_back() {
        let mut history = History::new(EditState::default());
        history.edits.tone.exposure = 1.0;
        history.record();
        history.edits.tone.exposure = 2.0;
        history.undo();
        assert_eq!(exposure(&history), 1.0);
        history.undo();
        history.undo();
        assert_eq!(exposure(&history), 0.0);
        history.redo();
        history.redo();
        history.redo();
        assert_eq!(exposure(&history), 2.0);
    }

    #[test]
    fn something_new_after_undo_drops_what_was_undone() {
        let mut history = History::new(EditState::default());
        for n in 1..=3 {
            history.edits.tone.exposure = f64::from(n);
            history.record();
        }
        history.undo();
        history.undo();
        let mut other = EditState::default();
        other.tone.contrast = 9.0;
        history.change(other.clone());
        history.redo();
        assert_eq!(history.edits, other);
        history.undo();
        assert_eq!(exposure(&history), 1.0);
    }

    #[test]
    fn it_does_not_grow_without_end() {
        let mut history = History::new(EditState::default());
        for n in 1..=MOST * 2 {
            history.edits.tone.contrast = n as f64;
            history.record();
        }
        assert_eq!(history.steps.len(), MOST);
        for _ in 0..MOST * 2 {
            history.undo();
        }
        assert_eq!(history.edits.tone.contrast, (MOST + 1) as f64);
    }
}
