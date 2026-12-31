//! Where thumbnails are kept. The same files the Python version uses: JPEGs of up to 512 pixels.

use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

/// Longer side in pixels.
pub const SIZE: usize = 512;
pub const QUALITY: u8 = 85;

/// The file for a photo's thumbnail, whether or not it exists yet. A photo that has changed gets
/// another one, so an old thumbnail is never shown for it.
pub fn path_for(folder: &Path, photo: &Path) -> std::io::Result<PathBuf> {
    Ok(folder.join(format!("{}.jpg", key(photo)?)))
}

/// What everything kept for a photo is named after: its path, time and size.
pub fn key(photo: &Path) -> std::io::Result<String> {
    let photo = photo.canonicalize()?;
    let file = photo.metadata()?;
    let modified = i128::from(file.mtime()) * 1_000_000_000 + i128::from(file.mtime_nsec());
    let identity = format!("{}|{modified}|{}", photo.display(), file.len());
    Ok(Sha256::digest(identity.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

/// Forget a photo's thumbnail. Nothing to do if the photo's file is already gone.
pub fn discard(folder: &Path, photo: &Path) {
    if let Ok(path) = path_for(folder, photo) {
        let _ = std::fs::remove_file(path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_changed_photo_gets_another_thumbnail() {
        let folder = tempfile::tempdir().unwrap();
        let photo = folder.path().join("a.CR3");
        std::fs::write(&photo, "one").unwrap();
        let first = path_for(folder.path(), &photo).unwrap();
        assert_eq!(first, path_for(folder.path(), &photo).unwrap());
        std::fs::write(&photo, "another").unwrap();
        assert_ne!(first, path_for(folder.path(), &photo).unwrap());
        assert!(path_for(folder.path(), &folder.path().join("b.CR3")).is_err());
    }
}
