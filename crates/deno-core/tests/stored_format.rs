//! Edits as they are in catalogs today are read in full and written back the same.

use deno_core::settings::EditState;
use serde_json::Value;

#[test]
fn nothing_is_lost_from_stored_edits() {
    // Every setting away from its default.
    let stored = include_str!("stored_edits.json");
    let edits = EditState::from_json(Some(stored));
    assert!(!edits.is_default());

    let before: Value = serde_json::from_str(stored).unwrap();
    let after: Value = serde_json::from_str(&edits.to_json()).unwrap();
    assert_eq!(before, after);
}
