//! Puts a folder's photos in the catalog.

use std::collections::HashSet;
use std::ops::ControlFlow;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use crate::catalog::{Catalog, Error, FileInfo, PhotoFilter, Result};
use crate::formats::is_photo;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    pub added: usize,
    /// In the catalog already, and the file is as it was.
    pub unchanged: usize,
    pub updated: usize,
    pub failed: usize,
    /// In the catalog, but the file is gone.
    pub missing: usize,
    /// Removed from deno earlier, so not added again.
    pub left_out: usize,
    pub cancelled: bool,
}

/// RAW files under a folder, in order. Hidden files and folders in it (.git, the ._ stubs macOS
/// leaves on cards) are skipped.
pub fn find_photos(folder: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    let mut folders = vec![folder.to_path_buf()];
    let mut first = true;
    while let Some(folder) = folders.pop() {
        let entries = match std::fs::read_dir(&folder) {
            Ok(entries) => entries,
            // The folder asked for has to be there; one inside it may be off limits.
            Err(error) if first => return Err(error),
            Err(_) => continue,
        };
        first = false;
        for entry in entries.flatten() {
            if entry.file_name().to_string_lossy().starts_with('.') {
                continue;
            }
            let path = entry.path();
            match entry.file_type() {
                // Not through links, which can lead in circles.
                Ok(kind) if kind.is_dir() => folders.push(path),
                Ok(_) if is_photo(&path) && path.is_file() => found.push(path),
                _ => {}
            }
        }
    }
    found.sort();
    Ok(found)
}

/// Catalog every photo under a folder. Doing it again is safe and quick: only files that are new
/// or have changed are read, and ratings and edits are never touched. `read` gets what the camera
/// noted. Photos that were removed from deno stay out. `progress` hears how many of how many are done and can stop it.
pub fn scan(
    catalog: &Catalog,
    folder: &Path,
    read: impl Fn(&Path) -> std::result::Result<FileInfo, String>,
    mut progress: impl FnMut(usize, usize) -> ControlFlow<()>,
) -> Result<Outcome> {
    let not_found = |source| Error::File {
        path: folder.to_path_buf(),
        source,
    };
    // First, so that a drive that isn't there doesn't mark its photos as missing.
    let files = find_photos(folder).map_err(not_found)?;
    let folder = folder.canonicalize().map_err(not_found)?;
    let folder_id = catalog.add_folder(&folder)?;

    let known = catalog.photos(&PhotoFilter::default())?;
    let known: std::collections::HashMap<&str, _> = known
        .iter()
        .map(|photo| (photo.path.as_str(), photo))
        .collect();
    let removed = catalog.removed_photos()?;
    let mut outcome = Outcome::default();
    let mut seen = HashSet::new();
    for (index, path) in files.iter().enumerate() {
        if progress(index, files.len()).is_break() {
            outcome.cancelled = true;
            return Ok(outcome);
        }
        // One unreadable file must not stop thousands.
        let Ok(real) = path.canonicalize() else {
            outcome.failed += 1;
            continue;
        };
        let known = real.to_str().and_then(|path| known.get(path));
        seen.insert(real.clone());
        let Ok(file) = std::fs::metadata(&real) else {
            outcome.failed += 1;
            continue;
        };
        let modified = file.mtime() as f64 + file.mtime_nsec() as f64 / 1e9;
        let size = file.len() as i64;
        if known.is_some_and(|photo| {
            let info = &photo.info;
            !photo.is_missing
                && info.file_size == Some(size)
                && info
                    .file_mtime
                    .is_some_and(|known| (known - modified).abs() < 1e-3)
        }) {
            outcome.unchanged += 1;
            continue;
        }
        // Another photo may have come to have the same name, or one may be back from the Trash.
        let removed = real.to_str().and_then(|path| removed.get(path));
        if known.is_none()
            && removed.is_some_and(|removed| {
                !removed.in_trash && removed.file_size.is_none_or(|known| known == size)
            })
        {
            outcome.left_out += 1;
            continue;
        }
        let Ok(info) = read(&real) else {
            outcome.failed += 1;
            continue;
        };
        let info = FileInfo {
            file_mtime: Some(modified),
            file_size: Some(size),
            ..info
        };
        match catalog.upsert_photo(folder_id, &real, &info) {
            Ok(_) if known.is_some() => outcome.updated += 1,
            Ok(_) => {
                outcome.added += 1;
                if let (Some(_), Some(path)) = (removed, real.to_str()) {
                    catalog.forget_removed(path)?;
                }
            }
            Err(Error::PathNotText(_)) => outcome.failed += 1,
            Err(error) => return Err(error),
        }
    }
    let _ = progress(files.len(), files.len());

    let gone: Vec<i64> = known
        .values()
        .filter(|photo| {
            let path = Path::new(&photo.path);
            path.starts_with(&folder) && !seen.contains(path) && !path.exists()
        })
        .map(|photo| photo.id)
        .collect();
    outcome.missing = catalog.set_missing(&gone, true)?;
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(path: &Path) -> std::result::Result<FileInfo, String> {
        match std::fs::read(path).unwrap().as_slice() {
            b"damaged" => Err("damaged".into()),
            _ => Ok(FileInfo {
                iso: Some(100.0),
                ..Default::default()
            }),
        }
    }

    fn write(folder: &Path, name: &str, content: &str) {
        let path = folder.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, content).unwrap();
    }

    fn go(catalog: &Catalog, folder: &Path) -> Outcome {
        scan(catalog, folder, read, |_, _| ControlFlow::Continue(())).unwrap()
    }

    #[test]
    fn only_photos_that_are_not_hidden_are_found() {
        let folder = tempfile::tempdir().unwrap();
        for name in [
            "b.CR3",
            "sub/deeper/a.cr2",
            "x.jpg",
            "x.CR3.xmp",
            "y.ORF",
            "._b.CR3",
            ".trash/c.CR3",
        ] {
            write(folder.path(), name, "raw");
        }
        let found = find_photos(folder.path()).unwrap();
        let names: Vec<_> = found
            .iter()
            .map(|path| path.strip_prefix(folder.path()).unwrap())
            .collect();
        assert_eq!(names, [Path::new("b.CR3"), Path::new("sub/deeper/a.cr2")]);
        assert!(find_photos(&folder.path().join("nope")).is_err());
    }

    #[test]
    fn a_second_scan_reads_only_what_changed_and_keeps_the_ratings() {
        let folder = tempfile::tempdir().unwrap();
        for name in ["a.CR3", "b.CR3", "c.CR3"] {
            write(folder.path(), name, "raw");
        }
        let catalog = Catalog::in_memory().unwrap();
        assert_eq!(go(&catalog, folder.path()).added, 3);
        let ids: Vec<i64> = catalog
            .photos(&PhotoFilter::default())
            .unwrap()
            .iter()
            .map(|p| p.id)
            .collect();
        catalog.set_rating(&ids, 4).unwrap();

        write(folder.path(), "b.CR3", "another raw");
        write(folder.path(), "d.CR3", "raw");
        std::fs::remove_file(folder.path().join("c.CR3")).unwrap();
        let expected = Outcome {
            added: 1,
            unchanged: 1,
            updated: 1,
            missing: 1,
            ..Default::default()
        };
        assert_eq!(go(&catalog, folder.path()), expected);
        let photos = catalog.photos(&PhotoFilter::default()).unwrap();
        let state = |name: &str| {
            let photo = photos.iter().find(|photo| photo.filename == name).unwrap();
            (photo.rating, photo.is_missing)
        };
        assert_eq!(
            [
                state("a.CR3"),
                state("b.CR3"),
                state("c.CR3"),
                state("d.CR3")
            ],
            [(4, false), (4, false), (4, true), (0, false)]
        );

        write(folder.path(), "c.CR3", "raw"); // back again
        assert_eq!(go(&catalog, folder.path()).updated, 1);
        assert_eq!(
            catalog
                .photos(&PhotoFilter {
                    include_missing: false,
                    ..Default::default()
                })
                .unwrap()
                .len(),
            4
        );
    }

    #[test]
    fn a_damaged_photo_does_not_stop_the_rest() {
        let folder = tempfile::tempdir().unwrap();
        write(folder.path(), "a.CR3", "damaged");
        write(folder.path(), "b.CR3", "raw");
        let outcome = go(&Catalog::in_memory().unwrap(), folder.path());
        assert_eq!((outcome.added, outcome.failed), (1, 1));
    }

    #[test]
    fn a_folder_that_is_not_there_marks_nothing_missing() {
        let folder = tempfile::tempdir().unwrap();
        let drive = folder.path().join("drive");
        write(&drive, "a.CR3", "raw");
        let catalog = Catalog::in_memory().unwrap();
        go(&catalog, &drive);
        std::fs::rename(&drive, folder.path().join("away")).unwrap();
        assert!(scan(&catalog, &drive, read, |_, _| ControlFlow::Continue(())).is_err());
        assert!(!catalog.photos(&PhotoFilter::default()).unwrap()[0].is_missing);
    }

    #[test]
    fn it_can_be_stopped() {
        let folder = tempfile::tempdir().unwrap();
        for n in 0..5 {
            write(folder.path(), &format!("{n}.CR3"), "raw");
        }
        let catalog = Catalog::in_memory().unwrap();
        let outcome = scan(&catalog, folder.path(), read, |done, _| {
            if done == 2 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .unwrap();
        assert!(outcome.cancelled && outcome.added == 2 && outcome.missing == 0);
    }
}
