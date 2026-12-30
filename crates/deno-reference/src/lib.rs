//! What the Python version rendered, recorded by `tools/make_reference.py`. For tests only, so
//! anything wrong with the files is a panic that says what to do about it.

use std::path::{Path, PathBuf};

use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct Info {
    pub path: PathBuf,
    pub width: usize,
    pub height: usize,
    pub lens_model: Option<String>,
    pub focal_length_mm: Option<f64>,
    pub aperture: Option<f64>,
    pub iso: Option<f64>,
    /// How large `*_small` files are compared with the photo.
    pub pixel_scale: f64,
    /// The settings behind `edited_*` and `stages/`, as the catalog stores them.
    pub edits: serde_json::Value,
}

pub struct Reference {
    folder: PathBuf,
    pub name: String,
    pub info: Info,
}

/// Rows of RGB pixels.
pub struct Pixels {
    pub width: usize,
    pub height: usize,
    pub values: Vec<f32>,
}

/// Those whose RAW file is still there, for tests that have to read it.
pub fn with_photos() -> Vec<Reference> {
    let (found, gone): (Vec<_>, Vec<_>) = all()
        .into_iter()
        .partition(|reference| reference.info.path.exists());
    for reference in gone {
        println!("{:<14} not tested: the photo is gone", reference.name);
    }
    found
}

/// Every photo recorded, in order.
pub fn all() -> Vec<Reference> {
    let folder = std::env::var_os("DENO_REFERENCE").map_or_else(
        || {
            std::env::home_dir()
                .expect("no home directory")
                .join(".local/share/deno-reference")
        },
        PathBuf::from,
    );
    // Written last, so it is only there when the set is complete.
    assert!(
        folder.join("manifest.json").exists(),
        "no references in {}: run `.venv/bin/python -m tools.make_reference`",
        folder.display()
    );
    let mut found: Vec<Reference> = std::fs::read_dir(&folder)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.is_dir())
        .map(|folder| {
            let info = std::fs::read(folder.join("info.json")).unwrap();
            Reference {
                name: folder.file_name().unwrap().to_string_lossy().into_owned(),
                info: serde_json::from_slice(&info).unwrap(),
                folder,
            }
        })
        .collect();
    found.sort_by(|a, b| a.name.cmp(&b.name));
    found
}

impl Reference {
    /// Pixels as recorded: 0..1 for float files, 0..255 or 0..65535 for the others.
    pub fn pixels(&self, file: &str) -> Pixels {
        read_npy(&self.folder.join(file))
    }

    pub fn text(&self, file: &str) -> String {
        std::fs::read_to_string(self.folder.join(file)).unwrap()
    }

    /// The names in a folder, without what comes after the dot. Empty if there is no folder.
    pub fn list(&self, folder: &str) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(self.folder.join(folder))
            .into_iter()
            .flatten()
            .map(|entry| entry.unwrap().path())
            .map(|path| path.file_stem().unwrap().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names.dedup();
        names
    }
}

fn read_npy(path: &Path) -> Pixels {
    let bytes = std::fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    assert_eq!(
        &bytes[..8],
        b"\x93NUMPY\x01\x00",
        "{}: not a version 1 .npy file",
        path.display()
    );
    let data = 10 + usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
    let header = std::str::from_utf8(&bytes[10..data]).unwrap();
    assert!(header.contains("'fortran_order': False"), "{header}");
    let between = |start: &str, end: char| {
        let rest = &header[header.find(start).unwrap() + start.len()..];
        &rest[..rest.find(end).unwrap()]
    };
    let shape: Vec<usize> = between("'shape': (", ')')
        .split(',')
        .filter_map(|size| size.trim().parse().ok())
        .collect();
    let [height, width, 3] = shape[..] else {
        panic!("{}: expected rows of RGB, got {shape:?}", path.display());
    };
    let data = &bytes[data..];
    let values: Vec<f32> = match between("'descr': '", '\'') {
        "|u1" => data.iter().map(|&value| f32::from(value)).collect(),
        "<u2" => data
            .as_chunks()
            .0
            .iter()
            .map(|&value| f32::from(u16::from_le_bytes(value)))
            .collect(),
        "<f4" => data
            .as_chunks()
            .0
            .iter()
            .map(|&value| f32::from_le_bytes(value))
            .collect(),
        other => panic!("{}: unexpected number type {other}", path.display()),
    };
    assert_eq!(values.len(), width * height * 3, "{}", path.display());
    Pixels {
        width,
        height,
        values,
    }
}
