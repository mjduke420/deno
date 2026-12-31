//! Presets shipped with the application.
//!
//! Added once to a catalog and ordinary presets afterwards, so one that was deleted stays
//! deleted.

use crate::catalog::{Catalog, Result};
use crate::settings::{EditState, ToneSettings};

const SEEDED_MARKER: &str = "builtin_presets_seeded";

fn builtin() -> [(&'static str, EditState); 1] {
    // Transcribed from Lightroom's Basic panel.
    let skittles = ToneSettings {
        temperature: 5850.0,
        tint: -8.0,
        contrast: 30.0,
        highlights: -100.0,
        shadows: 74.0,
        whites: 38.0,
        blacks: -20.0,
        clarity: 15.0,
        dehaze: 30.0,
        vibrance: 40.0,
        saturation: -5.0,
        ..Default::default()
    };
    [(
        "Skittles",
        EditState {
            tone: skittles,
            ..Default::default()
        },
    )]
}

/// Give a catalog the built-in presets, unless it has had them. Returns how many were added.
pub fn seed_builtin(catalog: &Catalog) -> Result<usize> {
    if catalog.setting(SEEDED_MARKER)?.is_some() {
        return Ok(0);
    }
    let mut added = 0;
    for (name, edits) in builtin() {
        if catalog.preset_by_name(name)?.is_none() {
            catalog.save_preset(name, &edits)?;
            added += 1;
        }
    }
    catalog.set_setting(SEEDED_MARKER, "1")?;
    Ok(added)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_deleted_builtin_stays_deleted() {
        let catalog = Catalog::in_memory().unwrap();
        assert_eq!(seed_builtin(&catalog).unwrap(), 1);
        let preset = catalog.preset_by_name("skittles").unwrap().unwrap();
        assert_eq!(preset.edits().tone.shadows, 74.0);

        catalog.delete_preset(preset.id).unwrap();
        assert_eq!(seed_builtin(&catalog).unwrap(), 0);
        assert!(catalog.presets().unwrap().is_empty());
    }
}
