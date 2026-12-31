//! Where denoised photos are kept, so that the network runs once per photo: in the library's
//! `denoise` folder, named after the photo as its thumbnail is.

use std::path::{Path, PathBuf};

use crate::thumbnails;

/// What the file's name ends in. The format is in deno-export's `cache.rs`.
pub const ENDING: &str = "denoised";

/// The file for a photo's denoised sensor values, whether or not it exists yet. A photo that
/// has changed gets another one.
pub fn path_for(library: &Path, photo: &Path) -> std::io::Result<PathBuf> {
    let key = thumbnails::key(photo)?;
    Ok(library.join("denoise").join(format!("{key}.{ENDING}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_is_in_the_denoise_folder_and_named_like_the_thumbnail() {
        let folder = tempfile::tempdir().unwrap();
        let photo = folder.path().join("a.CR3");
        std::fs::write(&photo, "one").unwrap();
        let file = path_for(folder.path(), &photo).unwrap();
        let thumb = thumbnails::path_for(folder.path(), &photo).unwrap();
        assert_eq!(file.parent().unwrap(), folder.path().join("denoise"));
        assert_eq!(file.file_stem(), thumb.file_stem());
        assert_eq!(file.extension().unwrap(), ENDING);
    }
}
