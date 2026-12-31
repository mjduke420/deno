//! Which photos are selected, and which one of them is the current one.

use std::collections::HashSet;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Selection {
    ids: HashSet<i64>,
    /// The one last pointed at, which Enter opens and the arrow keys start from.
    current: Option<i64>,
    /// Where a Shift+click measures from.
    anchor: Option<i64>,
}

/// How a click treats what is selected already.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Click {
    Only,
    /// Ctrl: in or out, the rest stays.
    Toggle,
    /// Shift: everything from the anchor to here.
    Range,
}

impl Selection {
    pub fn contains(&self, id: i64) -> bool {
        self.ids.contains(&id)
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn current(&self) -> Option<i64> {
        self.current
    }

    /// The selected ones, in the order they are shown.
    pub fn in_order(&self, shown: &[i64]) -> Vec<i64> {
        let selected = shown.iter().copied();
        selected.filter(|id| self.contains(*id)).collect()
    }

    pub fn only(&mut self, id: i64) {
        self.ids = HashSet::from([id]);
        self.current = Some(id);
        self.anchor = Some(id);
    }

    pub fn clear(&mut self) {
        self.ids.clear();
        self.anchor = None;
        self.current = None;
    }

    pub fn all(&mut self, shown: &[i64]) {
        self.ids = shown.iter().copied().collect();
        self.current = self.current.or(shown.first().copied());
    }

    /// Forget what is no longer shown: nobody should rate a photo they can't see.
    pub fn keep_shown(&mut self, shown: &[i64]) {
        let shown: HashSet<i64> = shown.iter().copied().collect();
        self.ids.retain(|id| shown.contains(id));
        for one in [&mut self.current, &mut self.anchor] {
            *one = one.filter(|id| shown.contains(id));
        }
    }

    pub fn click(&mut self, shown: &[i64], id: i64, how: Click) {
        match how {
            Click::Only => self.only(id),
            Click::Toggle => {
                if !self.ids.remove(&id) {
                    self.ids.insert(id);
                }
                self.current = Some(id);
                self.anchor = Some(id);
            }
            Click::Range => {
                let place = |id: i64| shown.iter().position(|known| *known == id);
                let anchor = self.anchor.and_then(place);
                let (Some(from), Some(to)) = (anchor, place(id)) else {
                    return self.only(id);
                };
                self.ids = shown[from.min(to)..=from.max(to)].iter().copied().collect();
                self.current = Some(id);
            }
        }
    }

    /// A right-click acts on the selection it lands in; outside it, it selects that photo first.
    pub fn right_click(&mut self, id: i64) {
        if !self.contains(id) {
            self.only(id);
        }
    }

    /// What a box drawn with the mouse covers, on top of what was selected `before` if Ctrl is
    /// held.
    pub fn boxed(&mut self, before: Option<&Selection>, covered: &[i64]) {
        self.ids = before.map(|before| before.ids.clone()).unwrap_or_default();
        self.ids.extend(covered);
        if let Some(first) = covered.first() {
            self.anchor = Some(*first);
            self.current = Some(*first);
        }
    }

    /// Arrow keys. Returns where it went.
    pub fn step(&mut self, shown: &[i64], by: isize, extend: bool) -> Option<i64> {
        let last = shown.len().checked_sub(1)?;
        let from = self
            .current
            .and_then(|id| shown.iter().position(|known| *known == id));
        let to = match from {
            Some(from) => {
                let to = from.saturating_add_signed(by).min(last);
                // A step down from the row above a short last row goes nowhere.
                if from as isize + by < 0 { from } else { to }
            }
            None => 0,
        };
        let how = if extend { Click::Range } else { Click::Only };
        self.click(shown, shown[to], how);
        Some(shown[to])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHOWN: [i64; 8] = [10, 11, 12, 13, 14, 15, 16, 17];

    fn clicked(clicks: &[(i64, Click)]) -> Selection {
        let mut selection = Selection::default();
        for (id, how) in clicks {
            selection.click(&SHOWN, *id, *how);
        }
        selection
    }

    #[test]
    fn clicks_with_and_without_ctrl_and_shift() {
        use Click::*;
        for (clicks, expected) in [
            (vec![(12, Only), (15, Only)], vec![15]),
            (vec![(12, Only), (15, Toggle)], vec![12, 15]),
            (vec![(12, Only), (15, Toggle), (12, Toggle)], vec![15]),
            (vec![(12, Only), (15, Range)], vec![12, 13, 14, 15]),
            // The anchor stays, so a second Shift+click measures from the same photo.
            (vec![(13, Only), (16, Range), (11, Range)], vec![11, 12, 13]),
            (vec![(14, Range)], vec![14]),
        ] {
            assert_eq!(clicked(&clicks).in_order(&SHOWN), expected, "{clicks:?}");
        }
    }

    #[test]
    fn a_right_click_outside_the_selection_leaves_it_behind() {
        let mut selection = clicked(&[(11, Click::Only), (13, Click::Range)]);
        selection.right_click(12);
        assert_eq!(selection.len(), 3);
        selection.right_click(16);
        assert_eq!(selection.in_order(&SHOWN), [16]);
    }

    #[test]
    fn photos_that_are_filtered_out_leave_the_selection() {
        let mut selection = Selection::default();
        selection.all(&SHOWN);
        selection.keep_shown(&[12, 99]);
        assert_eq!(selection.in_order(&SHOWN), [12]);
        assert_eq!(selection.current(), None);
    }

    #[test]
    fn a_box_replaces_the_selection_or_adds_to_it() {
        let before = clicked(&[(10, Click::Only)]);
        let mut selection = before.clone();
        selection.boxed(None, &[14, 15]);
        assert_eq!(selection.in_order(&SHOWN), [14, 15]);
        selection.boxed(Some(&before), &[14]);
        assert_eq!(selection.in_order(&SHOWN), [10, 14]);
        selection.boxed(Some(&before), &[]);
        assert_eq!(selection.in_order(&SHOWN), [10]);
    }

    #[test]
    fn arrow_keys_move_and_stop_at_the_ends() {
        let mut selection = Selection::default();
        assert_eq!(selection.step(&SHOWN, 1, false), Some(10));
        assert_eq!(selection.step(&SHOWN, 3, false), Some(13));
        assert_eq!(selection.step(&SHOWN, 1, true), Some(14));
        assert_eq!(selection.in_order(&SHOWN), [13, 14]);
        assert_eq!(selection.step(&SHOWN, 5, false), Some(17));
        assert_eq!(selection.step(&SHOWN, -20, false), Some(17));
        assert_eq!(selection.step(&[], 1, false), None);
    }
}
