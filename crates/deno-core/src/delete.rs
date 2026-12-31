//! Deletes photos: to the desktop's Trash, or out of the catalog only.
//!
//! Nothing here erases a RAW file. One that can't go to the Trash stays where it is, and stays in
//! the catalog.

use std::io::ErrorKind;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::catalog::{Catalog, Photo};
use crate::formats::is_photo;
use crate::thumbnails;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    /// The RAW file goes to the Trash. A JPEG or .xmp beside it stays.
    Trash,
    /// Only out of the catalog. The file stays.
    CatalogOnly,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Outcome {
    pub deleted: Vec<i64>,
    pub kept: Vec<Kept>,
    pub cancelled: bool,
}

/// A photo that could not be deleted.
#[derive(Clone, Debug, PartialEq)]
pub struct Kept {
    pub filename: String,
    pub reason: String,
}

/// Delete photos one after the other. `library` is deno's own folder, `trash` puts one file in the
/// Trash (see `to_trash`), and `progress` hears how many are done and can stop it.
pub fn delete(
    catalog: &Catalog,
    library: &Path,
    photos: &[Photo],
    how: How,
    trash: impl Fn(&Path) -> Result<(), String>,
    mut progress: impl FnMut(usize) -> ControlFlow<()>,
) -> Outcome {
    let mut outcome = Outcome::default();
    for (index, photo) in photos.iter().enumerate() {
        if progress(index).is_break() {
            outcome.cancelled = true;
            break;
        }
        match one(catalog, library, photo, how, &trash) {
            Ok(()) => outcome.deleted.push(photo.id),
            Err(reason) => outcome.kept.push(Kept {
                filename: photo.filename.clone(),
                reason,
            }),
        }
    }
    outcome
}

fn one(
    catalog: &Catalog,
    library: &Path,
    photo: &Photo,
    how: How,
    trash: impl Fn(&Path) -> Result<(), String>,
) -> Result<(), String> {
    let path = Path::new(&photo.path);
    // While the file is still there, since the names are made from it.
    let made = made_files(library, path);
    if how == How::Trash {
        match path.symlink_metadata() {
            Ok(file) if file.is_file() && is_photo(path) => {}
            Ok(_) => return Err("not a photo file".into()),
            Err(error) if error.kind() == ErrorKind::NotFound => {
                return Err("the file is missing, so it can only be removed from deno".into());
            }
            Err(error) => return Err(error.to_string()),
        }
        trash(path)?;
        if path.symlink_metadata().is_ok() {
            return Err("the Trash did not take it".into());
        }
    }
    catalog
        .remove_photo(photo, how == How::Trash)
        .map_err(|error| match how {
            How::Trash => format!("in the Trash, but still in the library: {error}"),
            How::CatalogOnly => error.to_string(),
        })?;
    for file in made {
        let _ = std::fs::remove_file(file);
    }
    Ok(())
}

/// The thumbnail and denoise results deno made for a photo.
fn made_files(library: &Path, photo: &Path) -> Vec<PathBuf> {
    let Ok(key) = thumbnails::key(photo) else {
        return Vec::new();
    };
    let denoise = library.join("denoise");
    let mut files = vec![library.join("thumbs").join(format!("{key}.jpg"))];
    for ending in [
        "12bit.png",
        "wide.12bit.png",
        "png",
        crate::denoised::ENDING,
    ] {
        files.push(denoise.join(format!("{key}.{ending}")));
    }
    files
}

/// Put a file in the desktop's Trash, from where the Files application can restore it.
pub fn to_trash(path: &Path) -> Result<(), String> {
    run_gio(Command::new("gio"), path)
}

fn run_gio(mut gio: Command, path: &Path) -> Result<(), String> {
    if !path.is_absolute() {
        return Err("not a full path".into());
    }
    let answer = gio
        .arg("trash")
        .arg(path)
        .output()
        .map_err(|error| format!("the Trash can't be used, gio: {error}"))?;
    if answer.status.success() {
        return Ok(());
    }
    // "gio: file:///a/b.CR3: Unable to trash file /a/b.CR3: Permission denied"
    let text = String::from_utf8_lossy(&answer.stderr);
    let reason = text.trim().rsplit(": ").next().unwrap_or_default();
    Err(format!("the Trash did not take it: {reason}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::{FileInfo, PhotoFilter};
    use crate::scan::scan;
    use crate::settings::EditState;
    use std::os::unix::fs::PermissionsExt;

    /// A scratch folder with photos in `raw`, deno's own folder in `deno` and a Trash in `data`.
    struct Place {
        folder: tempfile::TempDir,
        catalog: Catalog,
    }

    impl Place {
        fn new(names: &[&str]) -> Self {
            // In the build folder and not in /tmp, which is in memory and has no Trash.
            let build = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target");
            let build = build.canonicalize().unwrap();
            let folder = tempfile::tempdir_in(build).unwrap();
            for sub in ["raw", "deno/thumbs", "deno/denoise", "data"] {
                std::fs::create_dir_all(folder.path().join(sub)).unwrap();
            }
            let place = Self {
                folder,
                catalog: Catalog::in_memory().unwrap(),
            };
            for name in names {
                std::fs::write(place.raw(name), format!("raw data of {name}")).unwrap();
            }
            place.scan();
            for photo in place.photos() {
                for file in made_files(&place.deno(), Path::new(&photo.path)) {
                    std::fs::write(file, "made").unwrap();
                }
            }
            place
        }

        fn raw(&self, name: &str) -> PathBuf {
            self.folder.path().join("raw").join(name)
        }

        fn deno(&self) -> PathBuf {
            self.folder.path().join("deno")
        }

        fn scan(&self) -> crate::scan::Outcome {
            let read = |_: &Path| Ok(FileInfo::default());
            let go_on = |_, _| ControlFlow::Continue(());
            scan(&self.catalog, &self.raw(""), read, go_on).unwrap()
        }

        fn photos(&self) -> Vec<Photo> {
            self.catalog.photos(&PhotoFilter::default()).unwrap()
        }

        fn names(&self) -> Vec<String> {
            self.photos()
                .into_iter()
                .map(|photo| photo.filename)
                .collect()
        }

        /// The real `gio trash`, with a Trash of its own.
        fn trash(&self) -> impl Fn(&Path) -> Result<(), String> {
            let data = self.folder.path().join("data");
            move |path| {
                assert!(path.starts_with(data.parent().unwrap()));
                let mut gio = Command::new("gio");
                gio.env("XDG_DATA_HOME", &data).env("GIO_USE_VFS", "local");
                run_gio(gio, path)
            }
        }

        fn delete(&self, how: How) -> Outcome {
            let go_on = |_| ControlFlow::Continue(());
            delete(
                &self.catalog,
                &self.deno(),
                &self.photos(),
                how,
                self.trash(),
                go_on,
            )
        }

        fn made(&self) -> usize {
            let count = |sub: &str| std::fs::read_dir(self.deno().join(sub)).unwrap().count();
            count("thumbs") + count("denoise")
        }
    }

    #[test]
    fn a_trashed_file_is_restored_byte_for_byte() {
        let name = "a b%\u{e9}.CR3";
        let place = Place::new(&[name]);
        for beside in ["a b%\u{e9}.JPG", "a b%\u{e9}.CR3.xmp"] {
            std::fs::write(place.raw(beside), "beside").unwrap();
        }
        assert_eq!(place.made(), 5);
        let outcome = place.delete(How::Trash);
        assert_eq!(
            (outcome.deleted.len(), outcome.kept.len()),
            (1, 0),
            "{outcome:?}"
        );
        assert!(!place.raw(name).exists() && place.names().is_empty());
        assert_eq!(place.made(), 0);
        assert_eq!(std::fs::read_dir(place.raw("")).unwrap().count(), 2);
        let removed = place.catalog.removed_photos().unwrap();
        assert!(
            removed
                .values()
                .all(|photo| photo.in_trash && photo.filename == name)
        );

        // Restored the way the desktop does it: from the note beside the file in the Trash.
        let trash = place.folder.path().join("data/Trash");
        let note = std::fs::read_to_string(trash.join(format!("info/{name}.trashinfo"))).unwrap();
        assert!(note.contains("a%20b%25%C3%A9.CR3"), "{note}");
        std::fs::rename(trash.join("files").join(name), place.raw(name)).unwrap();
        let content = std::fs::read_to_string(place.raw(name)).unwrap();
        assert_eq!(content, format!("raw data of {name}"));

        // And a photo that was restored is found again.
        assert_eq!(place.scan().added, 1);
        assert!(place.catalog.removed_photos().unwrap().is_empty());
    }

    #[test]
    fn a_file_the_trash_refuses_stays_with_its_rating_and_edits() {
        let place = Place::new(&["1.CR3", "2.CR3", "3.CR3", "4.CR3", "5.CR3"]);
        let third = place.photos()[2].clone();
        let mut edits = EditState::default();
        edits.tone.exposure = 1.5;
        place.catalog.set_rating(&[third.id], 4).unwrap();
        place.catalog.save_edits(third.id, &edits).unwrap();
        let trash = place.trash();
        let refusing = |path: &Path| match path.ends_with("3.CR3") {
            true => Err("full".to_owned()),
            false => trash(path),
        };
        let go_on = |_| ControlFlow::Continue(());
        let photos = place.photos();
        let outcome = delete(
            &place.catalog,
            &place.deno(),
            &photos,
            How::Trash,
            refusing,
            go_on,
        );
        assert_eq!(outcome.deleted.len(), 4);
        assert_eq!(outcome.kept.len(), 1);
        assert_eq!(
            (&*outcome.kept[0].filename, &*outcome.kept[0].reason),
            ("3.CR3", "full")
        );
        assert_eq!(place.names(), ["3.CR3"]);
        let left = &place.photos()[0];
        assert_eq!((left.rating, left.edits()), (4, edits));
        assert!(place.raw("3.CR3").exists());
        assert_eq!(place.made(), 5);
    }

    #[test]
    fn a_folder_that_can_not_be_changed_keeps_its_photos() {
        let place = Place::new(&["a.CR3"]);
        let allow = |mode| std::fs::set_permissions(place.raw(""), PermissionsExt::from_mode(mode));
        allow(0o555).unwrap();
        let outcome = place.delete(How::Trash);
        allow(0o755).unwrap();
        assert!(
            outcome.kept[0].reason.contains("Permission denied"),
            "{outcome:?}"
        );
        assert!(place.raw("a.CR3").exists());
        assert_eq!((place.names().len(), place.made()), (1, 5));
    }

    #[test]
    fn a_trash_that_only_says_so_is_not_believed() {
        let place = Place::new(&["a.CR3"]);
        let go_on = |_| ControlFlow::Continue(());
        let photos = place.photos();
        let outcome = delete(
            &place.catalog,
            &place.deno(),
            &photos,
            How::Trash,
            |_| Ok(()),
            go_on,
        );
        assert_eq!((outcome.kept.len(), place.names().len()), (1, 1));
    }

    #[test]
    fn removed_from_deno_only_stays_out_until_it_is_asked_back() {
        let place = Place::new(&["a.CR3", "b.CR3"]);
        let photo = place.photos().remove(0);
        let go_on = |_| ControlFlow::Continue(());
        let never = |_: &Path| -> Result<(), String> { panic!("the file must stay") };
        let photos = [photo];
        let only = How::CatalogOnly;
        let outcome = delete(&place.catalog, &place.deno(), &photos, only, never, go_on);
        assert_eq!(outcome.deleted.len(), 1);
        assert!(place.raw("a.CR3").exists());
        assert_eq!(place.made(), 5);
        for _ in 0..2 {
            let again = place.scan();
            assert_eq!((again.added, again.left_out, again.unchanged), (0, 1, 1));
        }
        assert_eq!(place.names(), ["b.CR3"]);

        // Not for a folder whose name only begins the same.
        let elsewhere = place.folder.path().join("ra");
        assert_eq!(place.catalog.bring_back(&elsewhere).unwrap(), 0);
        assert_eq!(place.catalog.bring_back(&place.raw("")).unwrap(), 1);
        assert_eq!(place.scan().added, 1);
        assert_eq!(place.names(), ["a.CR3", "b.CR3"]);
    }

    #[test]
    fn another_photo_with_the_name_of_a_removed_one_is_added() {
        let place = Place::new(&["a.CR3"]);
        place.delete(How::CatalogOnly);
        std::fs::write(place.raw("a.CR3"), "quite another photo").unwrap();
        assert_eq!(place.scan().added, 1);
        assert!(place.catalog.removed_photos().unwrap().is_empty());
    }

    #[test]
    fn a_missing_file_can_only_be_removed_from_deno() {
        let place = Place::new(&["a.CR3"]);
        std::fs::remove_file(place.raw("a.CR3")).unwrap();
        assert_eq!(place.delete(How::Trash).kept.len(), 1);
        assert_eq!(place.names().len(), 1);
        assert_eq!(place.delete(How::CatalogOnly).deleted.len(), 1);
        assert!(place.names().is_empty());
    }

    #[test]
    fn it_can_be_stopped() {
        let place = Place::new(&["1.CR3", "2.CR3", "3.CR3"]);
        let stop = |done| match done {
            1 => ControlFlow::Break(()),
            _ => ControlFlow::Continue(()),
        };
        let photos = place.photos();
        let outcome = delete(
            &place.catalog,
            &place.deno(),
            &photos,
            How::Trash,
            place.trash(),
            stop,
        );
        assert!(outcome.cancelled);
        assert_eq!(place.names(), ["2.CR3", "3.CR3"]);
        assert!(place.raw("2.CR3").exists() && place.raw("3.CR3").exists());
    }
}
