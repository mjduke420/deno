//! For the lab: packed sensor values, such as a denoiser's output on a test crop, developed by
//! deno itself, so that denoisers can be scored on what a user would see.

use std::error::Error;
use std::fs::File;
use std::io::{BufReader, Write};
use std::path::Path;

use deno_core::settings::EditState;
use deno_export::Renderer;
use deno_raw::{Metadata, Noise, RawPhoto, Sensor, Turn};

use crate::{create, npy, read};

/// What each crop is developed with, one row of the settings file.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CropSettings {
    /// DN from black to white.
    pub white: f32,
    /// Camera white balance with green 1.
    pub red: f32,
    pub blue: f32,
    /// Stops, on the Exposure slider.
    pub exposure: f32,
}

/// Columns of the settings file, in this order.
const COLUMNS: usize = 4;

impl CropSettings {
    fn from_row(row: &[f32]) -> Result<Self, String> {
        let &[white, red, blue, exposure] = row else {
            return Err(format!(
                "a settings row has {} numbers, not {COLUMNS}",
                row.len()
            ));
        };
        let settings = Self {
            white,
            red,
            blue,
            exposure,
        };
        let positive = [white, red, blue].iter().all(|n| n.is_finite() && *n > 0.0);
        if !positive || !(-5.0..=5.0).contains(&exposure) {
            return Err(format!("settings out of range: {settings:?}"));
        }
        Ok(settings)
    }

    /// What decoding would multiply R, G1, G2 and B by, as `deno_raw` does: balanced so that
    /// the weakest channel keeps its value, and scaled to 0..1.
    fn gains(&self) -> [f32; 4] {
        let balance = [self.red, 1.0, self.blue];
        let weakest = balance.into_iter().fold(f32::INFINITY, f32::min);
        [0, 1, 1, 2].map(|colour| balance[colour] / weakest / self.white)
    }

    /// The edits: deno's defaults for a RAW file, the exposure given, and no lens correction,
    /// which a crop can't have. Nothing in them depends on the photo, so a noisy crop and a
    /// clean one are developed alike.
    fn edits(&self) -> EditState {
        let mut edits = EditState::default();
        edits.tone.exposure = f64::from(self.exposure);
        edits.lens.use_profile = false;
        edits
    }
}

/// One crop in packed form (R, G1, G2 and B planes of `width` x `height`, DN less black) as a
/// photo ready to develop, scaled and clipped as decoding does.
fn crop_photo(
    packed: Vec<f32>,
    width: usize,
    height: usize,
    settings: &CropSettings,
    reference: &RawPhoto,
) -> RawPhoto {
    let sensor = Sensor {
        width,
        height,
        packed,
        gains: settings.gains(),
        balance: [settings.red, 1.0, 1.0, settings.blue],
        noise: Noise {
            a: [0.0; 4],
            b: [0.0; 4],
            measured: false,
        },
    };
    RawPhoto {
        metadata: Metadata {
            lens_model: None,
            ..reference.metadata.clone()
        },
        turn: Turn::None,
        bayer: sensor.to_bayer(&sensor.packed),
        to_prophoto: reference.to_prophoto,
        sensor: None,
    }
}

/// `bayer` is float32 shaped (N, 4, H, W) or (4, H, W); `settings` float32 (N, 4), each row
/// white, red balance, blue balance and exposure. The colour matrix comes from `reference`, a
/// RAW file of the same camera. Writes 16-bit sRGB shaped (N, 2H, 2W, 3).
pub fn rendered_bayer(
    reference: &Path,
    bayer: &Path,
    settings: &Path,
    out: &Path,
) -> Result<(), Box<dyn Error>> {
    let reference = read(reference)?;
    let open = |path: &Path| {
        File::open(path)
            .map(BufReader::new)
            .map_err(|error| format!("{}: {error}", path.display()))
    };
    let mut rows = open(settings)?;
    let shape = npy::read_f32_header(&mut rows)?;
    let [count, COLUMNS] = shape[..] else {
        return Err(format!("settings: shape {shape:?}, not (N, {COLUMNS})").into());
    };
    let rows = npy::read_f32(&mut rows, count * COLUMNS)?;
    let mut input = open(bayer)?;
    let shape = npy::read_f32_header(&mut input)?;
    let (crops, height, width) = match shape[..] {
        [crops, 4, height, width] => (crops, height, width),
        [4, height, width] => (1, height, width),
        _ => return Err(format!("bayer: shape {shape:?}, not (N, 4, H, W)").into()),
    };
    if crops != count {
        return Err(format!("{crops} crops but {count} rows of settings").into());
    }
    let mut target = create(out)?;
    npy::write_header(&mut target, "<u2", &[crops, height * 2, width * 2, 3])?;
    let renderer = Renderer::new()?;
    for row in rows.as_chunks::<COLUMNS>().0 {
        let settings = CropSettings::from_row(row)?;
        let packed = npy::read_f32(&mut input, 4 * height * width)?;
        let photo = crop_photo(packed, width, height, &settings, &reference);
        let values = renderer.render_values(&photo, &settings.edits())?;
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| to_u16(*value).to_le_bytes())
            .collect();
        target.write_all(&bytes)?;
    }
    println!("rendered {crops} crops on {}", renderer.gpu.name);
    Ok(target.flush()?)
}

fn to_u16(value: f32) -> u16 {
    (value.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> CropSettings {
        CropSettings {
            white: 1000.0,
            red: 2.0,
            blue: 1.5,
            exposure: 1.0,
        }
    }

    fn reference() -> RawPhoto {
        RawPhoto {
            metadata: Metadata {
                lens_model: Some("RF50mm F1.8 STM".into()),
                ..Metadata::default()
            },
            turn: Turn::Right,
            bayer: deno_raw::Bayer {
                width: 2,
                height: 2,
                pattern: [[0, 1], [1, 2]],
                values: vec![0.0; 4],
            },
            to_prophoto: [[0.9, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.1, 0.9]],
            sensor: None,
        }
    }

    #[test]
    fn rows_are_checked() {
        assert_eq!(
            CropSettings::from_row(&[1000.0, 2.0, 1.5, 1.0]).unwrap(),
            settings()
        );
        assert!(CropSettings::from_row(&[1000.0, 2.0, 1.5]).is_err());
        assert!(CropSettings::from_row(&[0.0, 2.0, 1.5, 0.0]).is_err());
        assert!(CropSettings::from_row(&[1000.0, f32::NAN, 1.5, 0.0]).is_err());
        assert!(CropSettings::from_row(&[1000.0, 2.0, 1.5, 6.0]).is_err());
    }

    #[test]
    fn gains_balance_from_the_weakest_channel() {
        assert_eq!(settings().gains(), [0.002, 0.001, 0.001, 0.0015]);
        let blue_weakest = CropSettings {
            blue: 0.5,
            ..settings()
        };
        assert_eq!(blue_weakest.gains(), [0.004, 0.002, 0.002, 0.001]);
    }

    #[test]
    fn edits_are_fixed_but_for_exposure() {
        let edits = settings().edits();
        let mut expected = EditState::default();
        expected.tone.exposure = 1.0;
        expected.lens.use_profile = false;
        assert_eq!(edits.tone, expected.tone);
        assert_eq!(edits.look, expected.look);
        assert_eq!(edits.lens, expected.lens);
        assert!(!edits.denoise_enabled);
    }

    #[test]
    fn crops_are_unpacked_scaled_and_clipped_like_decoding() {
        // 2 x 1 per plane: R, G1, G2, B.
        let packed = vec![100.0, 600.0, 200.0, -5.0, 300.0, 400.0, 500.0, 900.0];
        let photo = crop_photo(packed, 2, 1, &settings(), &reference());
        assert_eq!((photo.bayer.width, photo.bayer.height), (4, 2));
        assert_eq!(photo.bayer.pattern, [[0, 1], [1, 2]]);
        let expected = [0.2, 0.2, 1.0, 0.0, 0.3, 0.75, 0.4, 1.0];
        for (got, want) in photo.bayer.values.iter().zip(expected) {
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        }
        assert_eq!(photo.turn, Turn::None);
        assert_eq!(photo.metadata.lens_model, None);
        assert_eq!(photo.to_prophoto, reference().to_prophoto);
    }

    #[test]
    fn values_become_16_bits() {
        assert_eq!(to_u16(0.0), 0);
        assert_eq!(to_u16(1.0), 65535);
        assert_eq!(to_u16(1.5), 65535);
        assert_eq!(to_u16(-0.1), 0);
        assert_eq!(to_u16(0.5), 32768);
    }

    /// The whole way on the card: a flat grey crop comes out flat, and a darker crop with the
    /// exposure raised to match comes out as the bright one.
    #[test]
    fn exposure_brings_a_dark_crop_back() {
        let grey = |level: f32, exposure: f32| {
            let settings = CropSettings {
                exposure,
                ..settings()
            };
            let packed: Vec<f32> = [1.0 / 2.0, 1.0, 1.0, 1.0 / 1.5]
                .iter()
                .flat_map(|scale| [level * scale; 16 * 16])
                .collect();
            let photo = crop_photo(packed, 16, 16, &settings, &reference());
            RENDERER.render_values(&photo, &settings.edits()).unwrap()
        };
        let bright = grey(200.0, 0.0);
        assert_eq!(bright.len(), 32 * 32 * 3);
        // Flat: every pixel as the first, channel by channel.
        let spread = bright
            .iter()
            .enumerate()
            .fold(0.0_f32, |most, (n, v)| most.max((v - bright[n % 3]).abs()));
        assert!(spread < 1e-3, "{spread}");
        assert!(bright[0] > 0.2 && bright[0] < 0.9, "{}", bright[0]);
        let dark = grey(50.0, 2.0);
        for (a, b) in bright.iter().zip(&dark) {
            assert!((a - b).abs() < 2e-3, "{a} vs {b}");
        }
    }

    static RENDERER: std::sync::LazyLock<Renderer> =
        std::sync::LazyLock::new(|| Renderer::new().unwrap());
}
