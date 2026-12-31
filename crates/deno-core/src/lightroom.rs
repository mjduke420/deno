//! Reads the develop settings Lightroom leaves in its files.
//!
//! Lightroom writes every slider into the JPEGs it exports, and into .xmp sidecars when asked
//! to. Both use the same Camera Raw fields, so either can hand its look to a photo here.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use roxmltree::{Document, Node};

use crate::settings::{
    Bands, Curve, EditState, HSL_BANDS, LookSettings, MAX_TEMPERATURE, MAX_TINT, MIN_TEMPERATURE,
    NEUTRAL_TEMPERATURE, ToneSettings,
};

const CRS: &str = "http://ns.adobe.com/camera-raw-settings/1.0/";
const RDF: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";

#[derive(Clone, Debug, PartialEq)]
pub struct LightroomSettings {
    pub tone: ToneSettings,
    pub look: LookSettings,
    /// Kelvin and tint, or None when the photo used the camera's own.
    pub white_balance: Option<(f64, f64)>,
    /// Things in the file that have no equivalent here.
    pub not_supported: Vec<&'static str>,
}

/// The settings in an exported JPEG or an .xmp sidecar, or None if it has none.
pub fn read(path: &Path) -> std::io::Result<Option<LightroomSettings>> {
    let bytes = std::fs::read(path)?;
    let find = |what: &[u8], from: usize| {
        let place = bytes[from..].windows(what.len()).position(|w| w == what);
        place.map(|place| from + place)
    };
    let end = b"</x:xmpmeta>";
    let packet = find(b"<x:xmpmeta", 0)
        .and_then(|start| Some(&bytes[start..find(end, start)? + end.len()]))
        .and_then(|packet| std::str::from_utf8(packet).ok());
    Ok(packet.and_then(parse))
}

fn parse(packet: &str) -> Option<LightroomSettings> {
    let document = Document::parse(packet).ok()?;
    let is = |node: &Node, space, name| node.has_tag_name((space, name));

    // The top-level description only: a nested one belongs to the camera profile (its own curve
    // and so on), which is not something the user set.
    let mut values: HashMap<&str, &str> = HashMap::new();
    let mut curves: HashMap<&str, Curve> = HashMap::new();
    let mut nested: HashSet<&str> = HashSet::new();
    for description in document
        .root_element()
        .children()
        .filter(|node| is(node, RDF, "RDF"))
        .flat_map(|rdf| rdf.children())
        .filter(|node| is(node, RDF, "Description"))
    {
        for attribute in description.attributes() {
            if attribute.namespace() == Some(CRS) {
                values.insert(attribute.name(), attribute.value());
            }
        }
        for child in description.children().filter(Node::is_element) {
            let name = child.tag_name().name();
            if child.tag_name().namespace() != Some(CRS) {
                continue;
            }
            if name.starts_with("ToneCurvePV2012") {
                let points: Option<Vec<_>> = child
                    .descendants()
                    .filter(|node| is(node, RDF, "li"))
                    .map(|point| {
                        let (x, y) = point.text()?.split_once(',')?;
                        Some((number(x)?, number(y)?))
                    })
                    .collect();
                if let Some(curve) = points.and_then(Curve::new) {
                    curves.insert(name, curve);
                }
            } else if let (None, Some(text)) = (child.first_element_child(), child.text()) {
                values.insert(name, text);
            } else {
                nested.insert(name);
            }
        }
    }
    if !values.contains_key("ProcessVersion") {
        return None;
    }

    let value = |key: &str| values.get(key).copied().and_then(number);
    let white_balance = match values.get("WhiteBalance") {
        None | Some(&"As Shot") => None,
        Some(_) => value("Temperature").map(|kelvin| (kelvin, value("Tint").unwrap_or(0.0))),
    };
    let set = |key: &str| value(key).is_some_and(|value| value != 0.0);
    let missing = [
        ("masks", nested.contains("MaskGroupBasedCorrections")),
        (
            "healing",
            nested.contains("RetouchAreas") || nested.contains("RetouchInfo"),
        ),
        ("crop", values.get("HasCrop") == Some(&"True")),
        ("grain", set("GrainAmount")),
        ("vignette", set("PostCropVignetteAmount")),
        ("luminance noise reduction", set("LuminanceSmoothing")),
        (
            "black and white",
            packet.contains(r#"ConvertToGrayscale="True""#),
        ),
    ];
    Some(LightroomSettings {
        tone: tone(&value),
        look: look(&value, &mut curves),
        white_balance,
        not_supported: missing
            .into_iter()
            .filter_map(|(name, found)| found.then_some(name))
            .collect(),
    })
}

/// Python's reader takes "+0.50" too, and so does this.
fn number(text: &str) -> Option<f64> {
    text.trim()
        .parse()
        .ok()
        .filter(|value: &f64| value.is_finite())
}

fn tone(value: &impl Fn(&str) -> Option<f64>) -> ToneSettings {
    let mut tone = ToneSettings::default();
    for (field, key) in [
        (&mut tone.exposure, "Exposure2012"),
        (&mut tone.contrast, "Contrast2012"),
        (&mut tone.highlights, "Highlights2012"),
        (&mut tone.shadows, "Shadows2012"),
        (&mut tone.whites, "Whites2012"),
        (&mut tone.blacks, "Blacks2012"),
        (&mut tone.clarity, "Clarity2012"),
        (&mut tone.texture, "Texture"),
        (&mut tone.dehaze, "Dehaze"),
        (&mut tone.vibrance, "Vibrance"),
        (&mut tone.saturation, "Saturation"),
    ] {
        *field = value(key).unwrap_or(*field);
    }
    tone
}

fn look(value: &impl Fn(&str) -> Option<f64>, curves: &mut HashMap<&str, Curve>) -> LookSettings {
    let bands = |prefix: &str| -> Bands {
        HSL_BANDS.map(|band| {
            let (first, rest) = band.split_at(1);
            let key = format!("{prefix}Adjustment{}{rest}", first.to_uppercase());
            value(&key).unwrap_or(0.0)
        })
    };
    let mut curve = |key: &str| curves.remove(key).unwrap_or_default();
    let mut look = LookSettings {
        hue: bands("Hue"),
        saturation: bands("Saturation"),
        luminance: bands("Luminance"),
        curve_master: curve("ToneCurvePV2012"),
        curve_red: curve("ToneCurvePV2012Red"),
        curve_green: curve("ToneCurvePV2012Green"),
        curve_blue: curve("ToneCurvePV2012Blue"),
        ..Default::default()
    };
    for (field, key) in [
        (&mut look.curve_shadows, "ParametricShadows"),
        (&mut look.curve_darks, "ParametricDarks"),
        (&mut look.curve_lights, "ParametricLights"),
        (&mut look.curve_highlights, "ParametricHighlights"),
        (&mut look.shadow_hue, "SplitToningShadowHue"),
        (&mut look.shadow_sat, "SplitToningShadowSaturation"),
        (&mut look.shadow_lum, "ColorGradeShadowLum"),
        (&mut look.midtone_hue, "ColorGradeMidtoneHue"),
        (&mut look.midtone_sat, "ColorGradeMidtoneSat"),
        (&mut look.midtone_lum, "ColorGradeMidtoneLum"),
        (&mut look.highlight_hue, "SplitToningHighlightHue"),
        (&mut look.highlight_sat, "SplitToningHighlightSaturation"),
        (&mut look.highlight_lum, "ColorGradeHighlightLum"),
        (&mut look.global_hue, "ColorGradeGlobalHue"),
        (&mut look.global_sat, "ColorGradeGlobalSat"),
        (&mut look.global_lum, "ColorGradeGlobalLum"),
        (&mut look.grade_blending, "ColorGradeBlending"),
        (&mut look.grade_balance, "SplitToningBalance"),
        (&mut look.shadow_tint, "ShadowTint"),
        (&mut look.red_hue, "RedHue"),
        (&mut look.red_sat, "RedSaturation"),
        (&mut look.green_hue, "GreenHue"),
        (&mut look.green_sat, "GreenSaturation"),
        (&mut look.blue_hue, "BlueHue"),
        (&mut look.blue_sat, "BlueSaturation"),
        (&mut look.sharpen_amount, "Sharpness"),
        (&mut look.sharpen_radius, "SharpenRadius"),
        (&mut look.sharpen_detail, "SharpenDetail"),
        (&mut look.sharpen_masking, "SharpenEdgeMasking"),
        (&mut look.color_noise, "ColorNoiseReduction"),
    ] {
        *field = value(key).unwrap_or(*field);
    }
    look
}

impl LightroomSettings {
    /// As edits for one photo, whose camera chose these gains for red, green and blue.
    pub fn edits_for(&self, camera_gains: [f64; 3]) -> EditState {
        let mut tone = self.tone.clone();
        if let Some((kelvin, tint)) = self.white_balance {
            let (as_shot, as_shot_tint) = as_shot_white_balance(camera_gains);
            tone.temperature = relative_temperature(kelvin, as_shot);
            tone.tint = (tint - as_shot_tint).clamp(-MAX_TINT, MAX_TINT);
        }
        EditState {
            tone,
            look: self.look.clone(),
            ..Default::default()
        }
    }
}

/// An absolute Lightroom temperature as a position on the Temp slider here, which counts from
/// the camera's own white balance. Equal steps in 1/T look equal.
fn relative_temperature(wanted: f64, as_shot: f64) -> f64 {
    let shifted = 1.0 / (1.0 / NEUTRAL_TEMPERATURE + 1.0 / wanted - 1.0 / as_shot);
    if shifted > 0.0 {
        shifted.clamp(MIN_TEMPERATURE, MAX_TEMPERATURE)
    } else {
        MAX_TEMPERATURE
    }
}

/// The Kelvin and tint Lightroom shows for a camera's own gains. Fitted to 233 photos from a
/// Canon EOS R8: typically within 40 K and 1 tint.
fn as_shot_white_balance(gains: [f64; 3]) -> (f64, f64) {
    let [red, green, blue] = gains.map(|gain| gain.max(1e-6));
    let (red, blue) = ((red / green).ln(), (blue / green).ln());
    let mired: f64 = 288.53 - 216.03 * red + 117.94 * blue;
    let tint = -166.76 + 166.48 * red + 161.32 * blue;
    (1e6 / mired.max(20.0), tint)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PACKET: &str = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:ProcessVersion="15.4"
 crs:RawFileName="IMG_1.CR3" crs:WhiteBalance="As Shot" crs:Temperature="4400" crs:Exposure2012="+0.50"
 crs:Highlights2012="-23" crs:Texture="+23" crs:SaturationAdjustmentGreen="-81" crs:SplitToningShadowHue="39"
 crs:Sharpness="40" crs:HasCrop="True">
<crs:ToneCurvePV2012><rdf:Seq><rdf:li>11, 13</rdf:li><rdf:li>128, 137</rdf:li><rdf:li>255, 255</rdf:li></rdf:Seq></crs:ToneCurvePV2012>
<crs:MaskGroupBasedCorrections><rdf:Seq><rdf:li>x</rdf:li></rdf:Seq></crs:MaskGroupBasedCorrections>
<crs:Look><rdf:Description crs:Name="Adobe Color" crs:Exposure2012="+4"><crs:Parameters><rdf:Description>
<crs:ToneCurvePV2012Red><rdf:Seq><rdf:li>0, 9</rdf:li><rdf:li>255, 9</rdf:li></rdf:Seq></crs:ToneCurvePV2012Red>
</rdf:Description></crs:Parameters></rdf:Description></crs:Look>
</rdf:Description></rdf:RDF></x:xmpmeta>"#;

    #[test]
    fn sliders_and_curves_are_read() {
        let found = parse(PACKET).unwrap();
        let tone = &found.tone;
        assert_eq!(
            (tone.exposure, tone.highlights, tone.texture),
            (0.5, -23.0, 23.0)
        );
        assert_eq!(
            found.look.saturation,
            [0.0, 0.0, 0.0, -81.0, 0.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(found.look.shadow_hue, 39.0);
        let points = [(11.0, 13.0), (128.0, 137.0), (255.0, 255.0)];
        assert_eq!(found.look.curve_master.points(), points);
        assert_eq!(found.look.grade_blending, 50.0); // not in the file
    }

    #[test]
    fn the_camera_profiles_own_settings_are_not_mistaken_for_the_users() {
        assert!(parse(PACKET).unwrap().look.curve_red.is_linear());
    }

    #[test]
    fn what_cannot_be_carried_over_is_named() {
        assert_eq!(parse(PACKET).unwrap().not_supported, ["masks", "crop"]);
    }

    #[test]
    fn as_shot_leaves_white_balance_alone_and_a_chosen_one_is_carried_over() {
        let gains = [2.0, 1.0, 1.408]; // Lightroom: 5600, +3
        let found = parse(PACKET).unwrap();
        assert_eq!(found.white_balance, None);
        assert_eq!(found.edits_for(gains).tone.temperature, NEUTRAL_TEMPERATURE);
        let custom = parse(&PACKET.replace("As Shot", "Custom")).unwrap();
        assert_eq!(custom.white_balance, Some((4400.0, 0.0)));
        let tone = custom.edits_for(gains).tone;
        assert!(tone.temperature < NEUTRAL_TEMPERATURE && (tone.tint + 3.0).abs() < 2.0);
    }

    #[test]
    fn as_shot_estimate_matches_lightroom() {
        let (kelvin, tint) = as_shot_white_balance([2.0, 1.0, 1.408]);
        assert!((kelvin - 5600.0).abs() < 100.0 && (tint - 3.0).abs() < 2.0);
    }

    #[test]
    fn temperature_is_relative_to_as_shot() {
        assert!((relative_temperature(4400.0, 4400.0) - NEUTRAL_TEMPERATURE).abs() < 1e-6);
        assert!(relative_temperature(6000.0, 4400.0) > NEUTRAL_TEMPERATURE);
        assert!(relative_temperature(3500.0, 4400.0) < NEUTRAL_TEMPERATURE);
        assert_eq!(relative_temperature(50000.0, 2000.0), MAX_TEMPERATURE);
    }

    #[test]
    fn files_without_settings_give_none() {
        let folder = tempfile::tempdir().unwrap();
        let file = folder.path().join("a.jpg");
        for content in [
            &b"\xff\xd8 nothing here"[..],
            b"",
            b"<x:xmpmeta",
            b"</x:xmpmeta><x:xmpmeta>",
        ] {
            std::fs::write(&file, content).unwrap();
            assert_eq!(read(&file).unwrap(), None);
        }
        let jpeg = [&b"\xff\xd8\xff"[..], PACKET.as_bytes(), b"\xff\xd9"].concat();
        std::fs::write(&file, jpeg).unwrap();
        assert_eq!(read(&file).unwrap(), parse(PACKET));
        assert_eq!(parse("<x:xmpmeta"), None);
    }
}
