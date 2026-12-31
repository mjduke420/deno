"""Read the develop settings Lightroom leaves in its files.

Lightroom writes every slider into the metadata of the JPEGs it exports, and into .xmp
sidecars when asked to. Both use the same Camera Raw fields, so either can hand its look
to a photo here.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from pathlib import Path
from xml.etree import ElementTree

import rawpy

from core.edit_state import EditState
from core.look_settings import HSL_BANDS, LookSettings, clean_curve
from core.formats import RAW_SUFFIXES
from core.tone_pipeline import MAX_TEMPERATURE, MIN_TEMPERATURE, NEUTRAL_TEMPERATURE, ToneSettings

_CRS = "{http://ns.adobe.com/camera-raw-settings/1.0/}"
_RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
_PACKET = re.compile(rb"<x:xmpmeta.*?</x:xmpmeta>", re.S)

_TONE_FIELDS = {
    "exposure": "Exposure2012",
    "contrast": "Contrast2012",
    "highlights": "Highlights2012",
    "shadows": "Shadows2012",
    "whites": "Whites2012",
    "blacks": "Blacks2012",
    "clarity": "Clarity2012",
    "texture": "Texture",
    "dehaze": "Dehaze",
    "vibrance": "Vibrance",
    "saturation": "Saturation",
}
_LOOK_FIELDS = {
    "curve_shadows": "ParametricShadows",
    "curve_darks": "ParametricDarks",
    "curve_lights": "ParametricLights",
    "curve_highlights": "ParametricHighlights",
    "shadow_hue": "SplitToningShadowHue",
    "shadow_sat": "SplitToningShadowSaturation",
    "shadow_lum": "ColorGradeShadowLum",
    "midtone_hue": "ColorGradeMidtoneHue",
    "midtone_sat": "ColorGradeMidtoneSat",
    "midtone_lum": "ColorGradeMidtoneLum",
    "highlight_hue": "SplitToningHighlightHue",
    "highlight_sat": "SplitToningHighlightSaturation",
    "highlight_lum": "ColorGradeHighlightLum",
    "global_hue": "ColorGradeGlobalHue",
    "global_sat": "ColorGradeGlobalSat",
    "global_lum": "ColorGradeGlobalLum",
    "grade_blending": "ColorGradeBlending",
    "grade_balance": "SplitToningBalance",
    "shadow_tint": "ShadowTint",
    "red_hue": "RedHue",
    "red_sat": "RedSaturation",
    "green_hue": "GreenHue",
    "green_sat": "GreenSaturation",
    "blue_hue": "BlueHue",
    "blue_sat": "BlueSaturation",
    "sharpen_amount": "Sharpness",
    "sharpen_radius": "SharpenRadius",
    "sharpen_detail": "SharpenDetail",
    "sharpen_masking": "SharpenEdgeMasking",
    "color_noise": "ColorNoiseReduction",
}
_CURVE_FIELDS = {
    "curve_master": "ToneCurvePV2012",
    "curve_red": "ToneCurvePV2012Red",
    "curve_green": "ToneCurvePV2012Green",
    "curve_blue": "ToneCurvePV2012Blue",
}


@dataclass(frozen=True)
class LightroomSettings:
    tone: ToneSettings
    look: LookSettings
    temperature: float | None  # absolute Kelvin, None when the photo used As Shot
    tint: float | None
    raw_file_name: str | None
    not_supported: tuple[str, ...]  # things in the file that have no equivalent here


def read_lightroom_settings(path: str | Path) -> LightroomSettings | None:
    """The settings in an exported JPEG or an .xmp sidecar, or None if it has none."""
    match = _PACKET.search(Path(path).read_bytes())
    return parse_lightroom_xmp(match[0]) if match else None


def parse_lightroom_xmp(packet: bytes) -> LightroomSettings | None:
    try:
        root = ElementTree.fromstring(packet)
    except ElementTree.ParseError:
        return None

    # The top-level description only: a nested one belongs to the camera profile (its
    # own curve and so on), which is not something the user set.
    values: dict[str, str] = {}
    curves: dict[str, list] = {}
    nested: set[str] = set()
    for description in root.findall(f"{_RDF}RDF/{_RDF}Description"):
        for key, value in description.attrib.items():
            if key.startswith(_CRS):
                values[key[len(_CRS) :]] = value
        for child in description:
            if not child.tag.startswith(_CRS):
                continue
            name = child.tag[len(_CRS) :]
            points = [item.text or "" for item in child.iter(f"{_RDF}li")]
            if name.startswith("ToneCurvePV2012"):
                curves[name] = [point.split(",") for point in points]
            elif len(child) == 0 and child.text:
                values[name] = child.text
            else:
                nested.add(name)
    if "ProcessVersion" not in values:
        return None

    look = {field: _number(values.get(key)) for field, key in _LOOK_FIELDS.items()}
    for field, prefix in (("hue", "Hue"), ("saturation", "Saturation"), ("luminance", "Luminance")):
        look[field] = tuple(_number(values.get(f"{prefix}Adjustment{band.capitalize()}")) or 0.0 for band in HSL_BANDS)
    for field, key in _CURVE_FIELDS.items():
        look[field] = clean_curve(curves.get(key, ()))
    tone = {field: _number(values.get(key)) for field, key in _TONE_FIELDS.items()}

    as_shot = values.get("WhiteBalance", "As Shot") == "As Shot"
    return LightroomSettings(
        tone=ToneSettings(**_present(tone)),
        look=LookSettings(**_present(look)),
        temperature=None if as_shot else _number(values.get("Temperature")),
        tint=None if as_shot else _number(values.get("Tint")),
        raw_file_name=values.get("RawFileName"),
        not_supported=_not_supported(values, nested, b'ConvertToGrayscale="True"' in packet),
    )


def relative_temperature(wanted: float, as_shot: float) -> float:
    """An absolute Lightroom temperature as a position on the Temp slider here, which
    counts from the camera's own white balance. Equal steps in 1/T look equal."""
    shifted = 1.0 / (1.0 / NEUTRAL_TEMPERATURE + 1.0 / wanted - 1.0 / as_shot)
    return min(MAX_TEMPERATURE, max(MIN_TEMPERATURE, shifted)) if shifted > 0 else MAX_TEMPERATURE


def as_shot_white_balance(multipliers) -> tuple[float, float]:
    """The Kelvin and tint Lightroom shows for a camera's own red, green and blue gains.
    Fitted to 233 Canon EOS R8 photos: typically within 40 K and 1 tint."""
    red, green, blue = (max(float(value), 1e-6) for value in list(multipliers)[:3])
    log_red, log_blue = math.log(red / green), math.log(blue / green)
    mired = 288.53 - 216.03 * log_red + 117.94 * log_blue
    tint = -166.76 + 166.48 * log_red + 161.32 * log_blue
    return 1e6 / max(mired, 20.0), tint


def edits_for(settings: LightroomSettings, photo_path: str | Path) -> EditState:
    """Lightroom's settings as edits for one photo."""
    tone = settings.tone
    if settings.temperature is not None and Path(photo_path).suffix.lower() in RAW_SUFFIXES:
        with rawpy.imread(str(photo_path)) as raw:
            as_shot, as_shot_tint = as_shot_white_balance(raw.camera_whitebalance)
        tint = min(150.0, max(-150.0, (settings.tint or 0.0) - as_shot_tint))
        tone = replace(tone, temperature=relative_temperature(settings.temperature, as_shot), tint=tint)
    return EditState(tone=tone, look=settings.look)


def _not_supported(values: dict[str, str], nested: set[str], monochrome: bool) -> tuple[str, ...]:
    found = []
    if "MaskGroupBasedCorrections" in nested:
        found.append("masks")
    if "RetouchAreas" in nested or "RetouchInfo" in nested:
        found.append("healing")
    if values.get("HasCrop") == "True":
        found.append("crop")
    if _number(values.get("GrainAmount")):
        found.append("grain")
    if _number(values.get("PostCropVignetteAmount")):
        found.append("vignette")
    if _number(values.get("LuminanceSmoothing")):
        found.append("luminance noise reduction")
    if monochrome:
        found.append("black and white")
    return tuple(found)


def _number(text: str | None) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _present(values: dict) -> dict:
    return {key: value for key, value in values.items() if value is not None}
