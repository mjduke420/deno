//! What the library needs from a photo's file.

use std::path::{Path, PathBuf};

use deno_core::catalog::FileInfo;
use deno_core::thumbnails::{QUALITY, SIZE, path_for};
use deno_raw::Picture;
use jpeg_encoder::{ColorType, Encoder, SamplingFactor};

/// The camera's notes, the way the catalog keeps them.
pub fn file_info(path: &Path) -> Result<FileInfo, String> {
    let shot = deno_raw::shot(path).map_err(|error| error.to_string())?;
    let data = shot.metadata;
    // "Canon" and "EOS R8", or "Canon" and "Canon EOS R8" from some cameras.
    let (make, model) = (data.camera_make.trim(), data.camera_model.trim());
    let named = model.to_lowercase().starts_with(&make.to_lowercase());
    let camera = if named {
        model.to_owned()
    } else {
        format!("{make} {model}")
    };
    Ok(FileInfo {
        captured_at: data.captured_at.as_deref().and_then(catalog_time),
        camera_model: (!camera.trim().is_empty()).then_some(camera),
        lens_model: data.lens_model,
        iso: data.iso,
        aperture: data.aperture,
        shutter_speed: data.shutter_speed,
        focal_length_mm: data.focal_length_mm,
        width: Some(shot.width as i64),
        height: Some(shot.height as i64),
        ..Default::default()
    })
}

/// "2026:07:20 14:03:59" to "2026-07-20 14:03:59". Cameras without a clock write zeros.
fn catalog_time(exif: &str) -> Option<String> {
    let (date, time) = exif.trim().split_once(' ')?;
    let parts: Vec<u32> = date
        .split(':')
        .chain(time.split(':'))
        .map(|part| part.parse().ok())
        .collect::<Option<_>>()?;
    let [year, month, day, hour, minute, second] = parts[..] else {
        return None;
    };
    let real = year > 0 && (1..=12).contains(&month) && (1..=31).contains(&day) && hour < 24;
    real.then(|| format!("{year:04}-{month:02}-{day:02} {hour:02}:{minute:02}:{second:02}"))
}

/// A photo's thumbnail, from the folder of them or else made and put there.
pub fn thumbnail(folder: &Path, photo: &Path) -> Result<Picture, String> {
    let text = |error: std::io::Error| error.to_string();
    let path = path_for(folder, photo).map_err(text)?;
    if let Ok(file) = std::fs::read(&path)
        && let Ok(picture) = deno_raw::jpeg(&file)
    {
        return Ok(picture);
    }
    let picture = deno_raw::preview(photo, SIZE).map_err(|error| error.to_string())?;
    // One that can't be kept can still be shown.
    if let Err(error) = keep(&path, &picture) {
        eprintln!("{}: {error}", path.display());
    }
    Ok(picture)
}

fn keep(path: &Path, picture: &Picture) -> Result<(), Box<dyn std::error::Error>> {
    let mut file = Vec::new();
    let mut encoder = Encoder::new(&mut file, QUALITY);
    encoder.set_sampling_factor(SamplingFactor::R_4_2_0);
    let (width, height) = (picture.width.try_into()?, picture.height.try_into()?);
    encoder.encode(&picture.rgb, width, height, ColorType::Rgb)?;
    if let Some(folder) = path.parent() {
        std::fs::create_dir_all(folder)?;
    }
    // Under another name first, so that a half-written one is never taken for a thumbnail.
    let unfinished: PathBuf =
        path.with_extension(format!("{:?}.partial", std::thread::current().id()));
    std::fs::write(&unfinished, file)?;
    std::fs::rename(&unfinished, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use deno_core::catalog::{Catalog, PhotoFilter};
    use std::time::Instant;

    #[test]
    fn times_are_written_the_catalogs_way() {
        assert_eq!(
            catalog_time("2026:07:20 14:03:59").as_deref(),
            Some("2026-07-20 14:03:59")
        );
        for wrong in [
            "",
            "0000:00:00 00:00:00",
            "2026:07:20",
            "a:b:c d:e:f",
            "2026-07-20 14:03",
        ] {
            assert_eq!(catalog_time(wrong), None, "{wrong}");
        }
    }

    #[test]
    fn a_file_that_is_no_photo_is_an_error() {
        let folder = tempfile::tempdir().unwrap();
        let photo = folder.path().join("a.CR3");
        std::fs::write(&photo, "not a photo").unwrap();
        assert!(file_info(&photo).is_err());
        assert!(thumbnail(folder.path(), &photo).is_err());
        assert!(thumbnail(folder.path(), Path::new("/nowhere.CR3")).is_err());
        assert_eq!(std::fs::read_dir(folder.path()).unwrap().count(), 1);
    }

    /// Reads the real catalog (a copy of it) and every 40th photo in it. Writes nothing there.
    #[test]
    #[ignore = "needs Mat's catalog and photos"]
    fn files_say_what_the_python_version_catalogued() {
        let library = std::env::home_dir().unwrap().join("RawDenoise");
        let scratch = tempfile::tempdir().unwrap();
        std::fs::copy(
            library.join("catalog.db"),
            scratch.path().join("catalog.db"),
        )
        .unwrap();
        let catalog = Catalog::open(&scratch.path().join("catalog.db")).unwrap();
        let photos = catalog
            .photos(&PhotoFilter {
                include_missing: false,
                ..Default::default()
            })
            .unwrap();
        let (mut compared, mut same_name) = (0, 0);
        let (mut reading, mut making) = (0.0, 0.0);
        for photo in photos.iter().step_by(40) {
            let path = Path::new(&photo.path);
            let start = Instant::now();
            let ours = file_info(path).unwrap();
            reading += start.elapsed().as_secs_f64();
            let theirs = &photo.info;
            let close = |a: Option<f64>, b: Option<f64>| match (a, b) {
                (Some(a), Some(b)) => (a - b).abs() <= b.abs() * 1e-3,
                (a, b) => a == b,
            };
            assert!(
                ours.captured_at == theirs.captured_at
                    && ours.camera_model == theirs.camera_model
                    && ours.lens_model == theirs.lens_model
                    && (ours.width, ours.height) == (theirs.width, theirs.height)
                    && close(ours.iso, theirs.iso)
                    && close(ours.aperture, theirs.aperture)
                    && close(ours.shutter_speed, theirs.shutter_speed)
                    && close(ours.focal_length_mm, theirs.focal_length_mm),
                "{}: {ours:?} is not {theirs:?}",
                photo.path
            );
            let start = Instant::now();
            let made = thumbnail(scratch.path(), path).unwrap();
            making += start.elapsed().as_secs_f64();
            assert_eq!(made.width.max(made.height), SIZE);
            if let Ok(file) = std::fs::read(path_for(&library.join("thumbs"), path).unwrap()) {
                let known = deno_raw::jpeg(&file).unwrap();
                assert_eq!(
                    (made.width, made.height),
                    (known.width, known.height),
                    "{}",
                    photo.path
                );
                let off: u64 = made
                    .rgb
                    .iter()
                    .zip(&known.rgb)
                    .map(|(a, b)| u64::from(a.abs_diff(*b)))
                    .sum();
                let off = off as f64 / made.rgb.len() as f64;
                assert!(off < 6.0, "{}: {off} levels off", photo.path);
                same_name += 1;
            }
            compared += 1;
        }
        let each = 1000.0 / f64::from(compared);
        println!(
            "{compared} photos: notes {:.1} ms, thumbnail {:.1} ms each; {same_name} thumbnails shared with Python",
            reading * each,
            making * each
        );
        assert!(compared > 100 && same_name > 0);
    }

    /// Looks at every photo in the real library, with a copy of its catalog.
    #[test]
    #[ignore = "needs Mat's catalog and photos"]
    fn ratings_survive_a_restart_and_a_rescan() {
        let library = std::env::home_dir().unwrap().join("RawDenoise");
        let scratch = tempfile::tempdir().unwrap();
        std::fs::copy(
            library.join("catalog.db"),
            scratch.path().join("catalog.db"),
        )
        .unwrap();
        let all = PhotoFilter::default();
        let before = {
            let catalog = Catalog::open_library(scratch.path()).unwrap();
            let photos = catalog.photos(&all).unwrap();
            let ids: Vec<i64> = photos.iter().map(|photo| photo.id).collect();
            for (n, ids) in ids.chunks(500).enumerate() {
                catalog.set_rating(ids, (n % 6) as u8).unwrap();
            }
            catalog.photos(&all).unwrap()
        };
        let catalog = Catalog::open_library(scratch.path()).unwrap();
        for folder in catalog.folders().unwrap() {
            let start = Instant::now();
            let go_on = |_, _| std::ops::ControlFlow::Continue(());
            let outcome =
                deno_core::scan::scan(&catalog, Path::new(&folder.path), file_info, go_on).unwrap();
            println!(
                "{} in {:.2} s: {outcome:?}",
                folder.path,
                start.elapsed().as_secs_f64()
            );
            assert!(outcome.unchanged > outcome.updated + outcome.added);
        }
        let after = catalog.photos(&all).unwrap();
        for photo in before {
            let now = after.iter().find(|now| now.id == photo.id).unwrap();
            assert_eq!((&now.path, now.rating), (&photo.path, photo.rating));
        }
    }
}
