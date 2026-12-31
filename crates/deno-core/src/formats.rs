//! Which files deno treats as photos: Canon RAW files only.
//!
//! JPEGs are what deno exports, so the ones lying next to the RAWs are ignored.

use std::path::Path;

pub const RAW_SUFFIXES: [&str; 2] = ["cr2", "cr3"];

pub fn is_photo(path: &Path) -> bool {
    path.extension()
        .and_then(|suffix| suffix.to_str())
        .is_some_and(|suffix| {
            RAW_SUFFIXES
                .iter()
                .any(|raw| raw.eq_ignore_ascii_case(suffix))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_raw_files_are_photos() {
        assert!(is_photo(Path::new("/a/IMG_1.CR3")));
        assert!(is_photo(Path::new("p.cr2")));
        assert!(!is_photo(Path::new("p.orf")));
        assert!(!is_photo(Path::new("IMG_1.jpg")));
        assert!(!is_photo(Path::new("IMG_1.CR3.xmp")));
        assert!(!is_photo(Path::new("cr3")));
    }
}
