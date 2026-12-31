//! From RAW file to JPEG.

use std::path::Path;
use std::sync::LazyLock;

use deno_core::lightroom;
use deno_core::settings::EditState;
use deno_export::{Error, Finished, Renderer, jpeg};
use deno_raw::{Bayer, Image, Metadata, Noise, RawPhoto, Sensor, Turn};
use exif::{In, Tag};
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;

static RENDERER: LazyLock<Renderer> = LazyLock::new(|| Renderer::new().unwrap());

fn metadata() -> Metadata {
    Metadata {
        camera_make: "Canon".into(),
        camera_model: "EOS R8".into(),
        lens_model: Some("RF50mm F1.8 STM".into()),
        iso: Some(102_400.0),
        aperture: Some(2.8),
        shutter_speed: Some(1.0 / 320.0),
        focal_length_mm: Some(50.0),
        captured_at: Some("2026:07:20 14:03:59".into()),
        ..Default::default()
    }
}

/// Decoded pixels, and the tags as text.
fn open(file: &[u8]) -> (Finished, exif::Exif) {
    let mut decoder = JpegDecoder::new(ZCursor::new(file));
    let rgb = decoder.decode().unwrap();
    let (width, height) = decoder.dimensions().unwrap();
    let tags = exif::Reader::new()
        .read_from_container(&mut std::io::Cursor::new(file))
        .unwrap();
    (Finished { width, height, rgb }, tags)
}

#[test]
fn a_jpeg_keeps_colours_profile_and_tags() {
    // Single red pixels on grey: halved colour resolution would smear them.
    let (width, height) = (48, 32);
    let rgb: Vec<u8> = (0..width * height)
        .flat_map(|n| {
            if n % 4 == 0 {
                [220, 30, 30]
            } else {
                [120, 120, 120]
            }
        })
        .collect();
    let photo = Finished { width, height, rgb };
    let file = jpeg(&photo, 100, &metadata()).unwrap();
    assert!(file.windows(11).any(|part| part == b"ICC_PROFILE"));

    let (back, tags) = open(&file);
    assert_eq!((back.width, back.height), (width, height));
    for (before, after) in photo.rgb.iter().zip(&back.rgb) {
        assert!(before.abs_diff(*after) <= 4, "{before} became {after}");
    }
    let shown = |tag| {
        let field = tags.get_field(tag, In::PRIMARY).unwrap();
        field.display_value().to_string()
    };
    assert_eq!(shown(Tag::Model), "\"EOS R8\"");
    assert_eq!(shown(Tag::LensModel), "\"RF50mm F1.8 STM\"");
    assert_eq!(shown(Tag::ExposureTime), "1/320");
    assert_eq!(shown(Tag::FNumber), "2.8");
    assert_eq!(shown(Tag::FocalLength), "50");
    assert_eq!(shown(Tag::RecommendedExposureIndex), "102400");
    assert_eq!(shown(Tag::DateTimeOriginal), "2026-07-20 14:03:59");
    let turn = tags.get_field(Tag::Orientation, In::PRIMARY).unwrap();
    assert_eq!(turn.value.get_uint(0), Some(1));
}

#[test]
fn a_shot_the_camera_noted_nothing_about_still_exports() {
    let photo = Finished {
        width: 9,
        height: 7,
        rgb: vec![90; 9 * 7 * 3],
    };
    let small = jpeg(&photo, 10, &Metadata::default()).unwrap();
    assert_eq!(open(&small).0.width, 9);
}

fn tiny(turn: Turn) -> RawPhoto {
    RawPhoto {
        metadata: metadata(),
        turn,
        bayer: Bayer {
            width: 40,
            height: 24,
            pattern: [[0, 1], [1, 2]],
            values: vec![0.3; 40 * 24],
        },
        to_prophoto: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        sensor: None,
    }
}

#[test]
fn portraits_come_out_upright() {
    let photo = RENDERER
        .render(&tiny(Turn::Left), &EditState::default())
        .unwrap();
    assert_eq!((photo.width, photo.height), (24, 40));
}

#[test]
fn a_photo_read_without_its_sensor_values_is_not_exported_noisy() {
    let edits = EditState {
        denoise_enabled: true,
        ..Default::default()
    };
    let result = RENDERER.render(&tiny(Turn::None), &edits);
    assert!(matches!(result, Err(Error::NeedsDenoise)));
}

/// A made up photo as `deno_raw::read_for_denoise` gives it: smooth shapes in DN, and the
/// same with noise as an R8 at ISO 6400 has. Not a photo.
fn synthetic(noisy: bool) -> RawPhoto {
    let (width, height) = (96, 80); // per channel
    let noise = Noise {
        a: [11.7, 11.3, 11.2, 13.6],
        b: [151.0, 137.0, 142.0, 196.0],
        measured: false,
    };
    let mut seed = 12345_u64;
    let mut uniform = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let packed: Vec<f32> = (0..4 * width * height)
        .map(|n| {
            let (channel, x, y) = (n / (width * height), n % width, n / width % height);
            let (x, y) = (x as f64, y as f64);
            let level = [0.6, 1.0, 1.0, 0.7][channel];
            let disc = if (x - 50.0).hypot(y - 40.0) < 22.0 {
                1500.0
            } else {
                0.0
            };
            let clean = level * (400.0 + 25.0 * x + disc);
            let deviation =
                (f64::from(noise.a[channel]) * clean + f64::from(noise.b[channel])).sqrt();
            // Box and Muller: one normal number from two uniform ones.
            let normal = (-2.0 * uniform().ln()).sqrt() * (std::f64::consts::TAU * uniform()).cos();
            (clean + if noisy { deviation * normal } else { 0.0 }) as f32
        })
        .collect();
    let balance = [2.0, 1.0, 1.0, 1.6];
    let sensor = Sensor {
        width,
        height,
        gains: balance.map(|gain| gain / 16000.0),
        balance,
        packed,
        noise,
    };
    RawPhoto {
        metadata: metadata(),
        turn: Turn::None,
        bayer: sensor.to_bayer(&sensor.packed),
        to_prophoto: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        sensor: Some(sensor),
    }
}

/// Mean difference in levels of 255.
fn apart(one: &Finished, other: &Finished) -> f64 {
    let pairs = one.rgb.iter().zip(&other.rgb);
    let count = pairs.len() as f64;
    pairs.map(|(a, b)| f64::from(a.abs_diff(*b))).sum::<f64>() / count
}

#[test]
fn a_noisy_photo_exports_denoised_by_the_amount_asked() {
    let photo = synthetic(true);
    let render = |amount: Option<f64>| {
        let edits = EditState {
            denoise_enabled: amount.is_some(),
            denoise_amount: amount.unwrap_or(0.75),
            ..Default::default()
        };
        RENDERER.render(&photo, &edits).unwrap()
    };
    let clean = RENDERER
        .render(&synthetic(false), &EditState::default())
        .unwrap();
    let noisy = render(None);
    assert_eq!((noisy.width, noisy.height), (192, 160));
    // None of it: what export made without denoise, to the bit.
    assert_eq!(render(Some(0.0)).rgb, noisy.rgb);
    let full = render(Some(1.0));
    let some = render(Some(0.5));
    let (before, after) = (apart(&noisy, &clean), apart(&full, &clean));
    println!(
        "from the clean photo: noisy {before:.2}, half {:.2}, denoised {after:.2}",
        apart(&some, &clean)
    );
    assert!(
        after < before * 0.7,
        "denoised {after} against noisy {before}"
    );
    assert!(apart(&some, &clean) < before && apart(&some, &clean) > after);
}

#[test]
fn a_denoised_photo_is_kept_and_used_again() {
    let folder = tempfile::tempdir().unwrap();
    let kept = folder.path().join("denoise").join("photo.denoised");
    let photo = synthetic(true);
    let sensor = photo.sensor.as_ref().unwrap();
    let first = RENDERER.denoised(sensor, Some(&kept)).unwrap();
    assert!(kept.exists());
    // Other values but the same noise: only the kept file can give the first result back.
    let mut changed = sensor.clone();
    changed.packed.iter_mut().for_each(|value| *value += 100.0);
    let again = RENDERER.denoised(&changed, Some(&kept)).unwrap();
    for (first, again) in first.iter().zip(&again) {
        assert!((first - again).abs() <= first.abs() / 1024.0 + 1e-3);
    }
    // Other noise: made again.
    changed.noise.b[0] += 1.0;
    let fresh = RENDERER.denoised(&changed, Some(&kept)).unwrap();
    assert!(
        fresh
            .iter()
            .zip(&first)
            .any(|(fresh, first)| (fresh - first).abs() > 50.0)
    );

    let edits = EditState {
        denoise_enabled: true,
        ..Default::default()
    };
    let from_kept = RENDERER.render_kept(&photo, &edits, Some(&kept)).unwrap();
    assert_eq!(from_kept.width, 192);
}

/// Mean difference at 1500 pixels, in levels of 255.
fn difference(ours: &Finished, theirs: &[f32]) -> f64 {
    let (width, height) = (ours.width, ours.height);
    let long = width.max(height) as f64 / 1500.0;
    let small = |values: Vec<f32>| {
        let image = Image {
            width,
            height,
            pixels: values.as_chunks().0.to_vec(),
        };
        image.reduced(
            (width as f64 / long) as usize,
            (height as f64 / long) as usize,
        )
    };
    let ours = small(ours.rgb.iter().map(|value| f32::from(*value)).collect());
    let theirs = small(theirs.to_vec());
    let pairs = ours
        .pixels
        .as_flattened()
        .iter()
        .zip(theirs.pixels.as_flattened());
    let count = pairs.len() as f64;
    pairs.map(|(a, b)| f64::from((a - b).abs())).sum::<f64>() / count
}

#[test]
#[ignore = "needs the recorded references: see crates/deno-reference/README.md"]
fn whole_photos_match_the_recorded_ones() {
    let mut wrong = Vec::new();
    for reference in deno_reference::all() {
        let raw = deno_raw::read(&reference.info.path).unwrap();
        let edited = EditState::from_json(Some(&reference.info.edits.to_string()));
        let mut line = String::new();
        for (name, edits) in [("default", EditState::default()), ("edited", edited)] {
            let ours = RENDERER.render(&raw, &edits).unwrap();
            let theirs = reference.pixels(&format!("{name}_full.npy"));
            assert_eq!((ours.width, ours.height), (theirs.width, theirs.height));
            let mean = difference(&ours, &theirs.values);
            line += &format!("  {name} {mean:.3}");
            // The engines agree to 0.01 from the same decode, so what is left is how the colours
            // between pixels are filled in. In dark photos at high ISO that treats noise cut off
            // at black differently: see "Colour" in docs/plans/roadmap.md.
            let limit = if reference.info.iso.unwrap() > 12800.0 {
                6.0
            } else {
                1.0
            };
            if mean > limit {
                wrong.push(format!("{} {name}: {mean:.3}", reference.name));
            }
        }
        println!(
            "{:<14} ISO {:<6}{line}",
            reference.name,
            reference.info.iso.unwrap()
        );
    }
    assert!(wrong.is_empty(), "too far off: {wrong:#?}");
}

/// The one photo Mat has both the RAW and Lightroom's export of here.
#[test]
#[ignore = "needs IMG_6870.CR3 and its Lightroom export"]
fn the_rose_is_as_close_to_lightroom_as_it_was() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let lightroom_file = folder.join("IMG_6870.jpg");
    let raw = deno_raw::read(&folder.join("IMG_6870.CR3")).unwrap();
    let settings = lightroom::read(&lightroom_file).unwrap().unwrap();
    let edits = settings.edits_for(raw.metadata.white_balance);
    let ours = RENDERER.render(&raw, &edits).unwrap();
    let theirs = open(&std::fs::read(lightroom_file).unwrap()).0;
    let theirs: Vec<f32> = theirs.rgb.iter().map(|value| f32::from(*value)).collect();
    let mean = difference(&ours, &theirs);
    println!("{mean:.3} levels from Lightroom at 1500 pixels");
    assert!(mean < 5.7, "{mean} levels off, and it was 5.50");
}
