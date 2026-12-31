//! The numbers fitted to Lightroom's exports: `core/profile.npz`, repacked by
//! `tools/export_profile.py`.

use std::collections::HashMap;
use std::sync::LazyLock;

#[derive(serde::Deserialize)]
struct Place {
    start: usize,
    shape: Vec<usize>,
}

pub(crate) struct Profile {
    index: HashMap<String, Place>,
    numbers: Vec<f32>,
}

/// It is part of the program, so if it can't be read the build is broken, not the photo.
pub(crate) static PROFILE: LazyLock<Profile> = LazyLock::new(|| {
    let file = include_bytes!("profile.bin");
    let line = file
        .iter()
        .position(|&byte| byte == b'\n')
        .expect("profile.bin starts with a line of JSON");
    Profile {
        index: serde_json::from_slice(&file[..line]).expect("profile.bin has a readable index"),
        numbers: file[line + 1..]
            .as_chunks()
            .0
            .iter()
            .map(|&bytes| f32::from_le_bytes(bytes))
            .collect(),
    }
});

impl Profile {
    /// All of a table's numbers, last axis first.
    pub fn table(&self, name: &str) -> &[f32] {
        self.find(name)
            .unwrap_or_else(|| panic!("profile.bin has no {name}"))
    }

    pub fn find(&self, name: &str) -> Option<&[f32]> {
        let place = self.index.get(name)?;
        Some(&self.numbers[place.start..][..place.shape.iter().product()])
    }

    pub fn number(&self, name: &str) -> f64 {
        f64::from(self.table(name)[0])
    }
}
