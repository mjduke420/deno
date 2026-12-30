//! Edits written by the Python version are read in full and written back the same.

use deno_core::settings::EditState;
use serde_json::Value;

#[test]
fn nothing_is_lost_between_the_two_versions() {
    // `every_adjustment(3)` from tools/make_reference.py: every setting away from its default.
    let python = include_str!("python_edits.json");
    let edits = EditState::from_json(Some(python));
    assert!(!edits.is_default());

    let before: Value = serde_json::from_str(python).unwrap();
    let after: Value = serde_json::from_str(&edits.to_json()).unwrap();
    assert_eq!(before, after);
}
