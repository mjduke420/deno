use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};

use rawler::analyze::FormatDump;
use rawler::decoders::{Decoder, FormatHint, RawDecodeParams};
use rawler::exif::Exif;
use rawler::formats::tiff::reader::TiffReader;
use rawler::formats::tiff::{Rational, Value};
use rawler::imgop::xyz::Illuminant;
use rawler::rawimage::RawPhotometricInterpretation;
use rawler::rawsource::RawSource;
use rawler::tags::ExifTag;
use rayon::prelude::*;

use crate::Image;
use crate::cameras;
use crate::color::{Matrix, apply, camera_to_prophoto, camera_to_srgb};
use crate::noise::{self, Noise};
use crate::sensor::{Sensor, pack};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{path}: {source}")]
    File {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("{path}: {reason}")]
    Unreadable { path: PathBuf, reason: String },
}

/// How a photo has to be turned to be upright.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Turn {
    #[default]
    None,
    Half,
    Left,
    Right,
}

/// What the camera noted about the shot.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Metadata {
    pub camera_make: String,
    pub camera_model: String,
    pub lens_model: Option<String>,
    pub iso: Option<f64>,
    pub aperture: Option<f64>,
    /// Seconds.
    pub shutter_speed: Option<f64>,
    pub focal_length_mm: Option<f64>,
    /// The camera's gains for red, green and blue.
    pub white_balance: [f64; 3],
    /// "2026:07:20 14:03:59", as in the file.
    pub captured_at: Option<String>,
}

/// The photo's part of the sensor: one value per pixel, each behind a colour filter.
/// White balanced and scaled to 0..1, with clipped highlights at 1.
#[derive(Clone, Debug)]
pub struct Bayer {
    pub width: usize,
    pub height: usize,
    /// Channel (0 red, 1 green, 2 blue) of the first two pixels of the first two rows.
    pub pattern: [[usize; 2]; 2],
    pub values: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct RawPhoto {
    pub metadata: Metadata,
    pub turn: Turn,
    pub bayer: Bayer,
    /// From `bayer`'s colours to linear ProPhoto.
    pub to_prophoto: Matrix,
    /// The values before scaling, for denoising. Only from `read_for_denoise`.
    pub sensor: Option<Sensor>,
}

impl RawPhoto {
    /// Width and height of the photo once it is upright.
    pub fn size(&self) -> (usize, usize) {
        match self.turn {
            Turn::None | Turn::Half => (self.bayer.width, self.bayer.height),
            Turn::Left | Turn::Right => (self.bayer.height, self.bayer.width),
        }
    }
}

/// Read a RAW file.
pub fn read(path: &Path) -> Result<RawPhoto, Error> {
    read_keeping(path, false)
}

/// Read a RAW file and keep its sensor values for denoising. An error if the photo can't be
/// denoised.
pub fn read_for_denoise(path: &Path) -> Result<RawPhoto, Error> {
    read_keeping(path, true)
}

fn read_keeping(path: &Path, keep_sensor: bool) -> Result<RawPhoto, Error> {
    let source = RawSource::new(path).map_err(|source| Error::File {
        path: path.to_path_buf(),
        source,
    })?;
    // rawler panics on some damaged files. One bad photo must not take the application down.
    catch_unwind(AssertUnwindSafe(|| decode(&source, keep_sensor)))
        .unwrap_or_else(|_| Err("the file is damaged".into()))
        .map_err(|reason| Error::Unreadable {
            path: path.to_path_buf(),
            reason,
        })
}

fn decode(source: &RawSource, keep_sensor: bool) -> Result<RawPhoto, String> {
    let params = RawDecodeParams::default();
    let text = |error: rawler::RawlerError| error.to_string();
    let decoder = rawler::get_decoder(source).map_err(text)?;
    let raw = decoder.raw_image(source, &params, false).map_err(text)?;
    let exif = decoder.raw_metadata(source, &params).map_err(text)?.exif;

    let RawPhotometricInterpretation::Cfa(filter) = &raw.photometric else {
        return Err("only photos straight from a sensor are supported".into());
    };
    if (filter.cfa.width, filter.cfa.height, raw.cpp) != (2, 2, 1) {
        return Err(format!(
            "{}'s sensor layout is not supported",
            raw.clean_model
        ));
    }
    let known = cameras::find(&raw.clean_make, &raw.clean_model);

    let whole = [0, 0, raw.width, raw.height];
    let sides = |area: rawler::imgop::Rect| [area.p.x, area.p.y, area.d.w, area.d.h];
    let active = known.map_or(raw.active_area.map_or(whole, sides), |camera| camera.active);
    let frame = raw.crop_area.map_or(active, sides);
    for [left, top, width, height] in [active, frame] {
        if width < 2 || height < 2 || left + width > raw.width || top + height > raw.height {
            return Err("the photo's size does not fit its data".into());
        }
    }

    let sensor = raw.data.as_f32();
    let black = raw.blacklevel.as_bayer_array();
    let white = known.map_or(raw.whitelevel.as_bayer_array()[0], |camera| camera.white);
    let range = brightest(&sensor, raw.width, active, black, white);

    // Scaled so that the weakest channel is left as it is and the others only get brighter,
    // which keeps clipped highlights white.
    let balance = [raw.wb_coeffs[0], raw.wb_coeffs[1], raw.wb_coeffs[2]];
    if !balance.iter().all(|gain| gain.is_finite() && *gain > 0.0) {
        return Err("the file has no white balance".into());
    }
    let weakest = balance.into_iter().fold(f32::INFINITY, f32::min);
    let gains = balance.map(|gain| gain / weakest / range);

    let [left, top, width, height] = [frame[0], frame[1], frame[2] & !1, frame[3] & !1];
    let mut values = vec![0.0; width * height];
    values
        .par_chunks_mut(width)
        .enumerate()
        .for_each(|(y, row)| {
            let y = top + y;
            let source = &sensor[y * raw.width + left..][..width];
            for (x, (out, value)) in row.iter_mut().zip(source).enumerate() {
                let x = left + x;
                let gain = gains[filter.cfa.color_at(y, x).min(2)];
                *out = ((value - black[(y % 2) * 2 + x % 2]) * gain).clamp(0.0, 1.0);
            }
        });

    let to_srgb = published_matrix(&raw)
        .ok_or_else(|| format!("no colour matrix for {}", raw.clean_model))?;

    let turn = turn_from(exif.orientation);
    let metadata = Metadata {
        white_balance: balance.map(f64::from),
        ..metadata_from(&raw, exif, decoder.as_ref())
    };
    let pattern = [0, 1].map(|y| [0, 1].map(|x| filter.cfa.color_at(top + y, left + x).min(2)));
    let frame = [left, top, width, height];
    let sensor = if keep_sensor {
        let margin = known.and_then(|camera| camera.margin).filter(|margin| {
            margin[0] + margin[2] <= raw.width && margin[1] + margin[3] <= raw.height
        });
        let place = Place {
            stride: raw.width,
            frame,
            black,
            margin,
        };
        Some(keep(&sensor, place, pattern, balance, gains, metadata.iso)?)
    } else {
        None
    };

    Ok(RawPhoto {
        turn,
        metadata,
        bayer: Bayer {
            width,
            height,
            pattern,
            values,
        },
        to_prophoto: camera_to_prophoto(&to_srgb),
        sensor,
    })
}

/// Where the photo lies in the whole sensor.
struct Place {
    stride: usize,
    /// Left, top, width and height, width and height even.
    frame: [usize; 4],
    black: [f32; 4],
    /// The masked margin, if the camera's is known.
    margin: Option<[usize; 4]>,
}

/// The sensor values before scaling, and their noise.
fn keep(
    sensor: &[f32],
    place: Place,
    pattern: [[usize; 2]; 2],
    balance: [f32; 3],
    gains: [f32; 3],
    iso: Option<f64>,
) -> Result<Sensor, String> {
    // The network takes red at the top left. Other layouts would need the frame moved.
    if pattern != [[0, 1], [1, 2]] {
        return Err("only photos with red at the top left can be denoised".into());
    }
    let iso = iso.ok_or("the file does not say its ISO, which denoising needs")?;
    let (a, table_b) = noise::from_table(iso);
    let [left, top, width, height] = place.frame;
    // Read noise changes from shot to shot (the R8 has more than one mode), so it is measured
    // from the masked margin where that is known. Elsewhere the table's is the best there is,
    // though it is the R8's and for its usual mode only.
    let (b, measured) = match place.margin {
        Some(margin) => (
            noise::from_margin(sensor, place.stride, margin, [top, left]),
            true,
        ),
        None => (table_b, false),
    };
    let colours = [0, 1, 1, 2];
    Ok(Sensor {
        width: width / 2,
        height: height / 2,
        packed: pack(sensor, place.stride, place.frame, place.black),
        gains: colours.map(|colour| gains[colour]),
        balance: colours.map(|colour| balance[colour] / balance[1]),
        noise: Noise { a, b, measured },
    })
}

pub(crate) fn turn_from(orientation: Option<u16>) -> Turn {
    match orientation {
        Some(3) => Turn::Half,
        Some(6) => Turn::Right,
        Some(8) => Turn::Left,
        _ => Turn::None,
    }
}

/// Everything but the white balance.
pub(crate) fn metadata_from(raw: &rawler::RawImage, exif: Exif, decoder: &dyn Decoder) -> Metadata {
    let lens_model = if decoder.format_hint() == FormatHint::CR3 {
        lens_as_written(decoder)
    } else {
        exif.lens_model
    }
    .filter(|name| !name.trim().is_empty());
    let number = |value: Option<Rational>| {
        value
            .filter(|value| value.n > 0 && value.d > 0)
            .map(|value| f64::from(value.n) / f64::from(value.d))
    };
    // The short field stops at 65535; brighter ISOs are in the long ones.
    let iso = match exif.iso_speed_ratings {
        None | Some(0 | u16::MAX) => exif.recommended_exposure_index.or(exif.iso_speed),
        Some(iso) => Some(iso.into()),
    };
    Metadata {
        camera_make: raw.clean_make.clone(),
        camera_model: raw.clean_model.clone(),
        lens_model,
        iso: iso.map(f64::from),
        white_balance: [1.0; 3],
        aperture: number(exif.fnumber),
        shutter_speed: number(exif.exposure_time),
        focal_length_mm: number(exif.focal_length),
        captured_at: exif.date_time_original,
    }
}

/// The lens as the camera spells it, "RF50mm F1.8 STM", which is how the catalog and the lens
/// profiles know it. rawler replaces it with its own "RF 50mm F1.8 STM".
fn lens_as_written(decoder: &dyn Decoder) -> Option<String> {
    let FormatDump::Cr3(file) = decoder.format_dump() else {
        return None;
    };
    let exif = file.filebox.moov.cr3desc?.cmt2.tiff;
    match &exif.root_ifd().get_entry(ExifTag::LensModel)?.value {
        Value::Ascii(text) => text.strings().first().cloned(),
        _ => None,
    }
}

/// The span from black to white. If the photo's brightest pixel is not far under white, that
/// counts as white, as in LibRaw: most sensors stop a little short of their limit, and clipped
/// highlights would come out grey.
fn brightest(sensor: &[f32], stride: usize, area: [usize; 4], black: [f32; 4], white: f32) -> f32 {
    let [left, top, width, height] = area;
    let most = (top..top + height)
        .into_par_iter()
        .map(|y| {
            sensor[y * stride + left..][..width]
                .iter()
                .enumerate()
                .map(|(x, value)| value - black[(y % 2) * 2 + (left + x) % 2])
                .fold(0.0, f32::max)
        })
        .reduce(|| 0.0, f32::max);
    let range = (white - black.into_iter().fold(f32::INFINITY, f32::min)).max(1.0);
    if most > range * 0.75 && most < range {
        most
    } else {
        range
    }
}

fn published_matrix(raw: &rawler::RawImage) -> Option<Matrix> {
    let matrix = raw.color_matrix.get(&Illuminant::D65)?;
    let rows: Vec<[f32; 3]> = matrix.as_chunks().0.to_vec();
    camera_to_srgb(&rows.try_into().ok()?)
}

impl RawPhoto {
    /// Upright, at half size: every two by two pixels hold all three colours, so nothing has
    /// to be guessed.
    pub fn half_size(&self) -> Image {
        let Bayer {
            width,
            height,
            pattern,
            values,
        } = &self.bayer;
        let (half_width, half_height) = (width / 2, height / 2);
        let mut pixels = vec![[0.0; 3]; half_width * half_height];
        pixels
            .par_chunks_mut(half_width)
            .enumerate()
            .for_each(|(y, row)| {
                for (x, pixel) in row.iter_mut().enumerate() {
                    let mut camera = [0.0; 3];
                    for (down, colors) in pattern.iter().enumerate() {
                        for (across, &color) in colors.iter().enumerate() {
                            let value = values[(y * 2 + down) * width + x * 2 + across];
                            camera[color] += if color == 1 { value / 2.0 } else { value };
                        }
                    }
                    *pixel = apply(&self.to_prophoto, camera).map(|value| value.clamp(0.0, 1.0));
                }
            });
        Image {
            width: half_width,
            height: half_height,
            pixels,
        }
        .turned(self.turn)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn white_follows_the_photo_only_when_it_is_close() {
        let level = |top: f32| {
            brightest(
                &[100.0, top, 300.0, 100.0],
                2,
                [0, 0, 2, 2],
                [100.0; 4],
                1100.0,
            )
        };
        assert_eq!(level(500.0), 1000.0); // a dark photo stays dark
        assert_eq!(level(1000.0), 900.0);
        assert_eq!(level(1100.0), 1000.0);
    }

    #[test]
    fn half_size_takes_each_colour_from_its_own_pixels() {
        let photo = RawPhoto {
            metadata: Metadata::default(),
            turn: Turn::None,
            bayer: Bayer {
                width: 2,
                height: 2,
                pattern: [[1, 0], [2, 1]],
                values: vec![0.2, 0.5, 0.7, 0.4],
            },
            to_prophoto: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            sensor: None,
        };
        let [red, green, blue] = photo.half_size().pixels[0];
        assert_eq!((red, blue), (0.5, 0.7));
        assert!((green - 0.3).abs() < 1e-6);
    }

    #[test]
    fn files_that_are_not_photos_are_errors() {
        let missing = read(Path::new("/nowhere/a.CR3")).unwrap_err();
        assert!(matches!(missing, Error::File { .. }));
        let not_raw = read(Path::new("Cargo.toml"));
        assert!(matches!(not_raw, Err(Error::Unreadable { .. })));
    }
}
