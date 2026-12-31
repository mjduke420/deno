"""Everything Develop can adjust beyond the Basic panel: curves, colour, detail.

Named and scaled like Lightroom's own controls, so settings read from a Lightroom file
(`core.lightroom_xmp`) mean the same thing here. Rendered by `core.develop_engine`; the
older tone engines ignore all of it.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

HSL_BANDS = ("red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta")
CURVE_CHANNELS = ("master", "red", "green", "blue")
LINEAR_CURVE = ((0.0, 0.0), (255.0, 255.0))
_NO_BANDS = (0.0,) * len(HSL_BANDS)

Curve = tuple[tuple[float, float], ...]  # (input, output) points, 0..255, inputs ascending


@dataclass(frozen=True)
class LookSettings:
    # Tone curve: the parametric regions, then the point curves.
    curve_shadows: float = 0.0  # -100..100
    curve_darks: float = 0.0
    curve_lights: float = 0.0
    curve_highlights: float = 0.0
    curve_master: Curve = LINEAR_CURVE
    curve_red: Curve = LINEAR_CURVE
    curve_green: Curve = LINEAR_CURVE
    curve_blue: Curve = LINEAR_CURVE

    # Colour mixer, one value per HSL_BANDS entry, -100..100.
    hue: tuple[float, ...] = _NO_BANDS
    saturation: tuple[float, ...] = _NO_BANDS
    luminance: tuple[float, ...] = _NO_BANDS

    # Colour grading. Hues are degrees, saturations 0..100, luminances -100..100.
    shadow_hue: float = 0.0
    shadow_sat: float = 0.0
    shadow_lum: float = 0.0
    midtone_hue: float = 0.0
    midtone_sat: float = 0.0
    midtone_lum: float = 0.0
    highlight_hue: float = 0.0
    highlight_sat: float = 0.0
    highlight_lum: float = 0.0
    global_hue: float = 0.0
    global_sat: float = 0.0
    global_lum: float = 0.0
    grade_blending: float = 50.0  # 0..100
    grade_balance: float = 0.0  # -100..100

    # Calibration, -100..100.
    shadow_tint: float = 0.0
    red_hue: float = 0.0
    red_sat: float = 0.0
    green_hue: float = 0.0
    green_sat: float = 0.0
    blue_hue: float = 0.0
    blue_sat: float = 0.0

    # Detail. These defaults are Lightroom's for a RAW file.
    sharpen_amount: float = 40.0  # 0..150
    sharpen_radius: float = 1.0  # 0.5..3 pixels
    sharpen_detail: float = 25.0  # 0..100
    sharpen_masking: float = 0.0  # 0..100
    color_noise: float = 25.0  # 0..100

    def has_curves(self) -> bool:
        return any(getattr(self, f"curve_{name}") != LINEAR_CURVE for name in CURVE_CHANNELS)

    def has_mixer(self) -> bool:
        return any(any(bands) for bands in (self.hue, self.saturation, self.luminance))

    def to_dict(self) -> dict:
        return {field.name: getattr(self, field.name) for field in fields(self)}

    @classmethod
    def from_dict(cls, data) -> "LookSettings":
        """Tolerant of missing, unknown and malformed entries, like the rest of EditState."""
        if not isinstance(data, dict):
            return cls()
        defaults = cls()
        usable = {}
        for field in fields(cls):
            if field.name not in data:
                continue
            default = getattr(defaults, field.name)
            value = data[field.name]
            if isinstance(default, float):
                if _is_number(value):
                    usable[field.name] = float(value)
            elif field.name.startswith("curve_"):
                curve = clean_curve(value)
                if curve is not None:
                    usable[field.name] = curve
            elif isinstance(value, (list, tuple)) and len(value) == len(default) and all(map(_is_number, value)):
                usable[field.name] = tuple(float(item) for item in value)
        return cls(**usable)


def clean_curve(points) -> Curve | None:
    """A usable curve (two or more points, inputs strictly ascending), or None."""
    try:
        pairs = sorted((min(255.0, max(0.0, float(x))), min(255.0, max(0.0, float(y)))) for x, y in points)
    except (TypeError, ValueError):
        return None
    curve = [pair for index, pair in enumerate(pairs) if index == 0 or pair[0] > pairs[index - 1][0]]
    return tuple(curve) if len(curve) >= 2 else None


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == value
