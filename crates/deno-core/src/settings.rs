//! Everything that can be adjusted on a photo, and how it is stored.
//!
//! Edits are read and written as one JSON blob per photo, in the format every
//! version so far has used. Reading is tolerant: anything missing, unknown or of the wrong type falls back to its
//! default, so a damaged or newer catalog never stops the library from opening.

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub const DEFAULT_DENOISE_AMOUNT: f64 = 0.75;
/// White balance at which the sliders do nothing, in Kelvin.
pub const NEUTRAL_TEMPERATURE: f64 = 5500.0;
pub const MIN_TEMPERATURE: f64 = 2000.0;
pub const MAX_TEMPERATURE: f64 = 12000.0;
/// Either way.
pub const MAX_TINT: f64 = 150.0;

/// The first engine there was. No longer here.
pub const ENGINE_LEGACY: i64 = 1;
/// The engine this version renders with, the third there was.
pub const ENGINE_CURRENT: i64 = 3;

/// The Basic panel. -100..100 unless noted.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToneSettings {
    /// Kelvin, on top of the camera's own white balance.
    pub temperature: f64,
    /// -150..150, green to magenta.
    pub tint: f64,
    /// Stops, -5..5.
    pub exposure: f64,
    pub contrast: f64,
    pub highlights: f64,
    pub shadows: f64,
    pub whites: f64,
    pub blacks: f64,
    pub clarity: f64,
    pub vibrance: f64,
    pub saturation: f64,
    pub dehaze: f64,
    pub texture: f64,
    /// Which engine these numbers were chosen with.
    pub engine: i64,
}

impl Default for ToneSettings {
    fn default() -> Self {
        Self {
            temperature: NEUTRAL_TEMPERATURE,
            tint: 0.0,
            exposure: 0.0,
            contrast: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            whites: 0.0,
            blacks: 0.0,
            clarity: 0.0,
            vibrance: 0.0,
            saturation: 0.0,
            dehaze: 0.0,
            texture: 0.0,
            engine: ENGINE_CURRENT,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LensSettings {
    /// -100..100, negative pulls the corners in.
    pub distortion: f64,
    /// -100..100, negative darkens the corners.
    pub vignetting: f64,
    pub remove_chromatic_aberration: bool,
    /// Automatic corrections, for the lenses the profile knows.
    pub use_profile: bool,
}

impl Default for LensSettings {
    fn default() -> Self {
        Self {
            distortion: 0.0,
            vignetting: 0.0,
            remove_chromatic_aberration: false,
            use_profile: true,
        }
    }
}

/// The colours of the mixer, in the order their values are stored.
pub const HSL_BANDS: [&str; 8] = [
    "red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta",
];
pub type Bands = [f64; HSL_BANDS.len()];

/// Points of a tone curve as (input, output), 0..255, inputs strictly ascending.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Curve(Vec<(f64, f64)>);

impl Curve {
    /// Sorts the points and drops repeated inputs. None if fewer than two are left.
    pub fn new(points: impl IntoIterator<Item = (f64, f64)>) -> Option<Self> {
        let mut points: Vec<_> = points
            .into_iter()
            .map(|(x, y)| (x.clamp(0.0, 255.0), y.clamp(0.0, 255.0)))
            .collect();
        if points.iter().any(|(x, y)| x.is_nan() || y.is_nan()) {
            return None;
        }
        points.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        points.dedup_by(|later, earlier| later.0 == earlier.0);
        (points.len() >= 2).then_some(Self(points))
    }

    pub fn points(&self) -> &[(f64, f64)] {
        &self.0
    }

    pub fn is_linear(&self) -> bool {
        *self == Self::default()
    }

    fn from_json(value: &Value) -> Option<Self> {
        let points: Option<Vec<_>> = value
            .as_array()?
            .iter()
            .map(|point| match point.as_array()?.as_slice() {
                [x, y] => Some((x.as_f64()?, y.as_f64()?)),
                _ => None,
            })
            .collect();
        Self::new(points?)
    }
}

impl Default for Curve {
    fn default() -> Self {
        Self(vec![(0.0, 0.0), (255.0, 255.0)])
    }
}

/// Everything beyond the Basic panel, named and scaled like Lightroom's own controls.
/// -100..100 unless noted.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LookSettings {
    pub curve_shadows: f64,
    pub curve_darks: f64,
    pub curve_lights: f64,
    pub curve_highlights: f64,
    pub curve_master: Curve,
    pub curve_red: Curve,
    pub curve_green: Curve,
    pub curve_blue: Curve,

    /// Colour mixer, one value per `HSL_BANDS` entry.
    pub hue: Bands,
    pub saturation: Bands,
    pub luminance: Bands,

    /// Colour grading. Hues are degrees, saturations 0..100.
    pub shadow_hue: f64,
    pub shadow_sat: f64,
    pub shadow_lum: f64,
    pub midtone_hue: f64,
    pub midtone_sat: f64,
    pub midtone_lum: f64,
    pub highlight_hue: f64,
    pub highlight_sat: f64,
    pub highlight_lum: f64,
    pub global_hue: f64,
    pub global_sat: f64,
    pub global_lum: f64,
    /// 0..100.
    pub grade_blending: f64,
    pub grade_balance: f64,

    /// Calibration.
    pub shadow_tint: f64,
    pub red_hue: f64,
    pub red_sat: f64,
    pub green_hue: f64,
    pub green_sat: f64,
    pub blue_hue: f64,
    pub blue_sat: f64,

    /// 0..150.
    pub sharpen_amount: f64,
    /// 0.5..3 pixels.
    pub sharpen_radius: f64,
    /// 0..100.
    pub sharpen_detail: f64,
    /// 0..100.
    pub sharpen_masking: f64,
    /// 0..100.
    pub color_noise: f64,
}

impl Default for LookSettings {
    fn default() -> Self {
        Self {
            curve_shadows: 0.0,
            curve_darks: 0.0,
            curve_lights: 0.0,
            curve_highlights: 0.0,
            curve_master: Curve::default(),
            curve_red: Curve::default(),
            curve_green: Curve::default(),
            curve_blue: Curve::default(),
            hue: Bands::default(),
            saturation: Bands::default(),
            luminance: Bands::default(),
            shadow_hue: 0.0,
            shadow_sat: 0.0,
            shadow_lum: 0.0,
            midtone_hue: 0.0,
            midtone_sat: 0.0,
            midtone_lum: 0.0,
            highlight_hue: 0.0,
            highlight_sat: 0.0,
            highlight_lum: 0.0,
            global_hue: 0.0,
            global_sat: 0.0,
            global_lum: 0.0,
            grade_blending: 50.0,
            grade_balance: 0.0,
            shadow_tint: 0.0,
            red_hue: 0.0,
            red_sat: 0.0,
            green_hue: 0.0,
            green_sat: 0.0,
            blue_hue: 0.0,
            blue_sat: 0.0,
            // Lightroom's own starting point for a RAW file.
            sharpen_amount: 40.0,
            sharpen_radius: 1.0,
            sharpen_detail: 25.0,
            sharpen_masking: 0.0,
            color_noise: 25.0,
        }
    }
}

/// A photo's complete adjustments.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct EditState {
    pub tone: ToneSettings,
    pub lens: LensSettings,
    pub look: LookSettings,
    pub denoise_enabled: bool,
    /// How much of the denoise result to blend in, 0..1. Full strength scrubs fine detail
    /// along with the noise, so the default holds back a little.
    pub denoise_amount: f64,
}

impl Default for EditState {
    fn default() -> Self {
        Self {
            tone: ToneSettings::default(),
            lens: LensSettings::default(),
            look: LookSettings::default(),
            denoise_enabled: false,
            denoise_amount: DEFAULT_DENOISE_AMOUNT,
        }
    }
}

impl EditState {
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("settings are plain numbers and always serialise")
    }

    /// Rebuild from stored JSON, with defaults for anything missing or unreadable.
    pub fn from_json(raw: Option<&str>) -> Self {
        let Some(Ok(Value::Object(data))) = raw.map(serde_json::from_str) else {
            return Self::default();
        };
        let mut state = Self {
            tone: tolerant(data.get("tone")),
            lens: tolerant(data.get("lens")),
            look: tolerant(data.get("look")),
            denoise_enabled: data.get("denoise_enabled").is_some_and(is_truthy),
            denoise_amount: data
                .get("denoise_amount")
                .and_then(Value::as_f64)
                .map_or(DEFAULT_DENOISE_AMOUNT, |amount| amount.clamp(0.0, 1.0)),
        };

        let has_engine = data
            .get("tone")
            .is_some_and(|tone| tone.get("engine").is_some());
        let mut current = state.clone();
        current.tone.engine = ENGINE_CURRENT;
        let untouched = Self {
            denoise_amount: DEFAULT_DENOISE_AMOUNT,
            ..current.clone()
        }
        .is_default();
        if untouched {
            // Opened but never edited: no look to protect.
            state = current;
        } else if !has_engine {
            // Saved before engines were numbered.
            state.tone.engine = ENGINE_LEGACY;
        }
        state
    }

    /// The same look without denoise, which is decided per photo and not part of a preset.
    pub fn without_denoise(&self) -> Self {
        Self {
            denoise_enabled: false,
            denoise_amount: DEFAULT_DENOISE_AMOUNT,
            ..self.clone()
        }
    }

    /// This state's look, keeping `other`'s denoise settings and engine.
    pub fn merged_with(&self, other: &Self) -> Self {
        let mut merged = Self {
            denoise_enabled: other.denoise_enabled,
            denoise_amount: other.denoise_amount,
            ..self.clone()
        };
        merged.tone.engine = other.tone.engine;
        merged
    }

    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// Settings from JSON: starts from the defaults and takes over each stored value that has the
/// right shape.
fn tolerant<T: Default + Serialize + DeserializeOwned>(stored: Option<&Value>) -> T {
    let Some(Value::Object(stored)) = stored else {
        return T::default();
    };
    let Ok(Value::Object(defaults)) = serde_json::to_value(T::default()) else {
        return T::default();
    };
    let merged: Map<String, Value> = defaults
        .into_iter()
        .map(|(name, default)| {
            let usable = stored
                .get(&name)
                .and_then(|value| usable(&name, &default, value));
            (name, usable.unwrap_or(default))
        })
        .collect();
    serde_json::from_value(Value::Object(merged)).unwrap_or_default()
}

fn usable(name: &str, default: &Value, stored: &Value) -> Option<Value> {
    match default {
        Value::Bool(_) => Some(is_truthy(stored).into()),
        Value::Number(number) if number.is_i64() => stored.as_i64().map(Value::from),
        Value::Number(_) => stored.as_f64().map(Value::from),
        Value::Array(_) if name.starts_with("curve_") => {
            serde_json::to_value(Curve::from_json(stored)?).ok()
        }
        Value::Array(bands) => {
            let values: Option<Vec<f64>> = stored.as_array()?.iter().map(Value::as_f64).collect();
            values
                .filter(|values| values.len() == bands.len())
                .map(Value::from)
        }
        _ => None,
    }
}

/// Whether a stored value counts as a yes: anything but nothing, zero and empty.
fn is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(number) => number.as_f64() != Some(0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(json: &str) -> EditState {
        EditState::from_json(Some(json))
    }

    fn with_tone(change: impl FnOnce(&mut ToneSettings)) -> EditState {
        let mut state = EditState::default();
        change(&mut state.tone);
        state
    }

    #[test]
    fn default_state_round_trips() {
        assert_eq!(read(&EditState::default().to_json()), EditState::default());
    }

    #[test]
    fn populated_state_round_trips() {
        let mut state = with_tone(|tone| {
            tone.exposure = 1.1;
            tone.highlights = -30.3;
        });
        state.lens.remove_chromatic_aberration = true;
        state.lens.use_profile = false;
        state.look.curve_red = Curve::new([(0.0, 30.0), (128.0, 120.7), (255.0, 235.0)]).unwrap();
        state.look.hue[3] = -12.5;
        state.look.color_noise = 0.0;
        state.denoise_enabled = true;
        state.denoise_amount = 0.1 + 0.2;
        assert_eq!(read(&state.to_json()), state);
    }

    #[test]
    fn nothing_or_nonsense_yields_defaults() {
        assert_eq!(EditState::from_json(None), EditState::default());
        for json in [
            "",
            "{not valid json",
            "[1, 2, 3]",
            "null",
            r#"{"tone": 5, "look": []}"#,
        ] {
            assert_eq!(read(json).tone.exposure, 0.0, "{json}");
            assert_eq!(read(json).look, LookSettings::default(), "{json}");
        }
    }

    #[test]
    fn missing_and_unknown_keys_are_harmless() {
        let state = read(r#"{"tone": {"exposure": 2, "future_slider": 99.0}, "new_section": {}}"#);
        assert_eq!(state.tone.exposure, 2.0);
        assert_eq!(state.tone.contrast, 0.0);
        assert_eq!(state.lens, LensSettings::default());
        assert!(!state.denoise_enabled);
    }

    #[test]
    fn one_wrong_value_does_not_spoil_the_rest() {
        let state = read(
            r#"{"tone": {"exposure": "bright", "contrast": 20, "engine": 3},
                "look": {"hue": [1, 2], "saturation": [1, 2, 3, 4, 5, 6, 7, 8],
                         "curve_red": "x", "curve_blue": [[255, 200], [0, 10], [0, 40]],
                         "color_noise": true, "red_sat": 7},
                "denoise_amount": 7}"#,
        );
        assert_eq!((state.tone.exposure, state.tone.contrast), (0.0, 20.0));
        assert_eq!(state.look.hue, Bands::default());
        assert_eq!(
            state.look.saturation,
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        );
        assert!(state.look.curve_red.is_linear());
        assert_eq!(
            state.look.curve_blue.points(),
            [(0.0, 10.0), (255.0, 200.0)]
        );
        assert_eq!((state.look.color_noise, state.look.red_sat), (25.0, 7.0));
        assert_eq!(state.denoise_amount, 1.0);
    }

    #[test]
    fn edits_from_before_engines_were_numbered_count_as_legacy() {
        for json in [
            r#"{"tone": {"exposure": 2.0}}"#,
            r#"{"lens": {"vignetting": 20.0}}"#,
            r#"{"denoise_enabled": true}"#,
        ] {
            assert_eq!(read(json).tone.engine, ENGINE_LEGACY, "{json}");
        }
    }

    #[test]
    fn untouched_photos_move_to_the_current_engine() {
        assert!(read(r#"{"tone": {"exposure": 0.0}, "denoise_amount": 0.75}"#).is_default());
        assert_eq!(read(r#"{"tone": {"engine": 1}}"#), EditState::default());
    }

    #[test]
    fn a_preset_keeps_the_photos_engine_and_denoise() {
        let preset = with_tone(|tone| tone.contrast = 30.0);
        let mut photo = with_tone(|tone| tone.engine = ENGINE_LEGACY);
        photo.denoise_enabled = true;
        let merged = preset.merged_with(&photo);
        assert_eq!(merged.tone.contrast, 30.0);
        assert_eq!(merged.tone.engine, ENGINE_LEGACY);
        assert!(merged.denoise_enabled);
        assert!(!merged.without_denoise().denoise_enabled);
    }
}
