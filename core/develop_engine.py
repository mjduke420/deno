"""The current render engine: a Lightroom-like develop chain for RAW and plain images.

Written once, in torch, and used by the preview and the export alike, so the two cannot
drift apart. Works in linear ProPhoto RGB, which is wide enough that a red rose is not
clipped before its first adjustment; sRGB only happens at the very end.

The numbers behind it (base curve, colour profile, how strongly each slider acts) are not
hand-picked. They are fitted by `tools/fit_profile.py` to pairs of a RAW and Lightroom's
export of it, with the slider values read from the export, and live in `profile.npz`.

Tone sliders act on the *slope* of one curve: each adds to its logarithm, and the curve is
the running sum. A slope made that way is always positive, so no combination of sliders
can reverse tones.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from core.look_settings import CURVE_CHANNELS, LINEAR_CURVE, LookSettings
from core.tone_pipeline import ToneSettings, white_balance_gains

PROFILE_PATH = Path(__file__).parent / "profile.npz"

TONE_KNOTS = 24  # control points of each slider's slope response
_TONE_STEPS = 512  # samples in the finished curve
_TONE_TOP = 1.5  # encoded input the curve reaches; exposure can push tones past white
CURVE_SLIDERS = (
    "contrast", "whites", "blacks", "dehaze",
    "curve_shadows", "curve_darks", "curve_lights", "curve_highlights",
)  # fmt: skip
REGION_SLIDERS = ("highlights", "shadows")
CALIBRATION_SLIDERS = ("red_hue", "red_sat", "green_hue", "green_sat", "blue_hue", "blue_sat")
LUT_SIZE = 13

_ANALYSIS_SIZE = 768  # long edge of the reduction that neighbourhood operations use
_REGION_RADIUS = 0.025
_REGION_EPSILON = 0.01
_CLARITY_RADIUS = 0.02
_TEXTURE_RADIUS = 0.0012  # fraction of the long edge: about 7 pixels at 24MP

_PROPHOTO_TO_SRGB = (
    (2.0343673, -0.7275763, -0.3067910),
    (-0.2288105, 1.2317439, -0.0029334),
    (-0.0085650, -0.1532687, 1.1618337),
)
_LUMA = (0.2880402, 0.7118741, 0.0000857)  # ProPhoto luminance
_SRGB_TO_LMS = (
    (0.4122214708, 0.5363325363, 0.0514459929),
    (0.2119034982, 0.6806995451, 0.1073969566),
    (0.0883024619, 0.2817188376, 0.6299787005),
)
_LMS_TO_OKLAB = (
    (0.2104542553, 0.7936177850, -0.0040720468),
    (1.9779984951, -2.4285922050, 0.4505937099),
    (0.0259040371, 0.7827717662, -0.8086757660),
)


def default_params() -> dict[str, np.ndarray]:
    """A plain, neutral starting point; `profile.npz` holds the fitted values."""
    knots = np.linspace(0.0, _TONE_TOP, TONE_KNOTS, dtype=np.float32)
    zero = lambda *shape: np.zeros(shape, dtype=np.float32)  # noqa: E731
    contrast = 0.6 * np.cos((np.clip(knots, 0, 1) - 0.5) * 2 * np.pi)
    slopes = {
        "contrast": contrast,
        "whites": 0.5 * np.clip(knots, 0, 1) ** 2,
        "blacks": -0.5 * (1 - np.clip(knots, 0, 1)) ** 3,
        "dehaze": 0.4 * contrast,
    }
    return {
        "base_exposure": zero(1),
        "base_slope": contrast * 0.6,
        "base_mid": zero(1),
        # First axis: moving the slider up, moving it down. Lightroom's are not mirror images.
        "curve_slope": np.stack([[slopes.get(name, zero(TONE_KNOTS)) for name in CURVE_SLIDERS]] * 2).astype(np.float32),
        "curve_mid": zero(2, len(CURVE_SLIDERS)),
        "region_slope": zero(2, len(REGION_SLIDERS), TONE_KNOTS),
        "region_mid": zero(2, len(REGION_SLIDERS)),
        "lut": zero(3, LUT_SIZE, LUT_SIZE, LUT_SIZE),
        "calibration": _default_calibration(),
        "shadow_tint": zero(1),
        "clarity": np.full(1, 0.6, np.float32),
        "dehaze_chroma": np.full(1, 0.2, np.float32),
        "vibrance": np.array([0.8, 0.12], np.float32),
        "saturation_up": np.full(1, 0.8, np.float32),
        # OKLab hue angles, in turns, of the eight mixer colours.
        "band_centres": np.array([0.07, 0.17, 0.30, 0.397, 0.541, 0.74, 0.83, 0.92], np.float32),
        "band_hue": np.full(8, 0.07, np.float32),
        "band_sat_up": np.full(8, 0.8, np.float32),
        "band_sat_down": np.full(8, 1.0, np.float32),
        "band_lum": np.full(8, 0.4, np.float32),
        "grade": np.full(4, 0.12, np.float32),  # shadows, midtones, highlights, global
        "grade_lum": np.full(1, 0.25, np.float32),
    }


def _default_calibration() -> np.ndarray:
    """Each slider's change to the red and green columns of the colour matrix (blue's
    follows, to keep greys grey). Saturation takes the other channels out of a primary;
    hue trades one of them for the other: red to orange, green to aqua, blue to purple."""
    strength = 0.15
    full = np.zeros((len(CALIBRATION_SLIDERS), 3, 3), dtype=np.float32)
    for primary in range(3):
        after, before = (primary + 1) % 3, (primary + 2) % 3
        for slider, up, down in ((2 * primary, strength, -strength), (2 * primary + 1, -strength, -strength)):
            for row, amount in ((after, up), (before, down)):
                full[slider, row, primary] += amount
                full[slider, row, row] -= amount
    return full[:, :, :2]


@lru_cache(maxsize=4)
def load_params(device: str = "cpu") -> dict[str, torch.Tensor]:
    params = default_params()
    if PROFILE_PATH.exists():
        with np.load(PROFILE_PATH) as stored:
            params.update({name: stored[name] for name in stored.files if name in params})
    return {name: torch.from_numpy(value).to(device) for name, value in params.items()}


@torch.inference_mode()
def develop(image: torch.Tensor, tone: ToneSettings, look: LookSettings, is_raw: bool, pixel_scale: float = 1.0):
    """Linear ProPhoto (H, W, 3) in, gamma-encoded sRGB in [0, 1] out.

    `is_raw` is False for images that were already rendered (JPEG and so on), which must
    not get the camera profile and base curve a second time. `pixel_scale` is the size of
    `image` relative to the photo, for the adjustments measured in pixels.
    """
    from core.detail import reduce_color_noise, sharpen

    params = load_params(str(image.device))
    if is_raw and look.color_noise:
        image = reduce_color_noise(image, look.color_noise, pixel_scale)
    encoded = render(image, tone, look, params, is_raw)
    if is_raw and look.sharpen_amount:
        encoded = sharpen(encoded, look, pixel_scale)
    return encoded.clamp(0.0, 1.0)


def render(image, tone: ToneSettings, look: LookSettings, params: dict, is_raw: bool = True):
    """Every adjustment except Detail. Differentiable in `params`, which is how they are fitted."""
    img = image
    gains = white_balance_gains(tone.temperature, tone.tint)
    if gains != (1.0, 1.0, 1.0):
        to_srgb = _matrix(_PROPHOTO_TO_SRGB, img)
        balance = torch.linalg.inv(to_srgb) @ torch.diag(_vector(gains, img)) @ to_srgb
        img = img @ balance.T
    img = _calibrate(img, look, params)
    exposure = tone.exposure + (params["base_exposure"][0] if is_raw else 0.0)
    img = encode((img * 2.0**exposure).clamp(min=0.0))
    if look.shadow_tint:
        weight = (1.0 - img.amax(-1)).clamp(min=0.0) ** 4
        green = 1.0 - look.shadow_tint / 100.0 * params["shadow_tint"][0] * weight
        img = torch.stack((img[..., 0], img[..., 1] * green, img[..., 2]), dim=-1)
    if is_raw:
        img = _apply_profile(img, params["lut"])

    # Regions first, while tones pushed past white still hold their detail.
    if tone.highlights or tone.shadows:
        region = _smooth_regions(img @ _vector(_LUMA, img)).clamp(min=1e-4)
        amounts = _vector([getattr(tone, name) / 100.0 for name in REGION_SLIDERS], img)
        curve = _slope_curve(*_respond(amounts, params["region_slope"], params["region_mid"]))
        img = img * (_lookup(curve, region).clamp(min=0.0) / region)[..., None]
    if tone.clarity:
        img = _local_contrast(img, tone.clarity / 100.0 * params["clarity"][0], _CLARITY_RADIUS)
    if tone.texture:
        img = _local_contrast(img, tone.texture / 100.0 * 0.7, _TEXTURE_RADIUS)

    amounts = _vector([_slider(tone, look, name) / 100.0 for name in CURVE_SLIDERS], img)
    slope, middle = _respond(amounts, params["curve_slope"], params["curve_mid"])
    if is_raw:
        slope, middle = slope + params["base_slope"], middle + params["base_mid"][0]
    if is_raw or bool(amounts.any()):
        img = _tone_all(img, _slope_curve(slope, middle))
    img = img.clamp(0.0, 1.0)

    if look.curve_master != LINEAR_CURVE:
        img = _tone_all(img, _point_curve(look.curve_master, img))
    if look.has_curves():
        channels = []
        for index, name in enumerate(CURVE_CHANNELS[1:]):
            points = getattr(look, f"curve_{name}")
            plane = img[..., index]
            channels.append(plane if points == LINEAR_CURVE else _lookup(_point_curve(points, img), plane, 1.0))
        img = torch.stack(channels, dim=-1)

    linear = decode(img) @ _matrix(_PROPHOTO_TO_SRGB, img).T
    if _needs_colour(tone, look):
        linear = _adjust_colour(linear, tone, look, params)
    return encode(linear.clamp(0.0, 1.0))


# ---------- tone ----------


def _respond(amounts, slopes, middles):
    """What a set of sliders (-1..1) does to the tone curve, all together."""
    up, down = amounts.clamp(min=0.0), amounts.clamp(max=0.0)
    return up @ slopes[0] + down @ slopes[1], up @ middles[0] + down @ middles[1]


def _slope_curve(log_slope, middle):
    """The curve whose slope is exp(log_slope), passing through 0.5 + middle at 0.5."""
    fine = F.interpolate(log_slope[None, None], size=_TONE_STEPS, mode="linear", align_corners=True)[0, 0]
    steps = torch.exp(fine.clamp(-4.0, 4.0)) * (_TONE_TOP / (_TONE_STEPS - 1))
    curve = torch.cumsum(steps, dim=0) - steps[0]
    return curve - curve[round(0.5 / _TONE_TOP * (_TONE_STEPS - 1))] + 0.5 + middle


def _lookup(curve, values, top: float = _TONE_TOP):
    position = (values / top).clamp(0.0, 1.0) * (len(curve) - 1)
    below = position.detach().floor().clamp(max=len(curve) - 2).long()
    low = curve[below]
    return low + (curve[below + 1] - low) * (position - below)


def _tone_all(img, curve):
    """Run a curve over all three channels without turning hues: the largest and smallest
    go through it and the middle one keeps its place between them."""
    top = _TONE_TOP if len(curve) == _TONE_STEPS else 1.0
    high, low = img.amax(-1, keepdim=True), img.amin(-1, keepdim=True)
    new_high, new_low = _lookup(curve, high, top), _lookup(curve, low, top)
    place = (img - low) / (high - low).clamp(min=1e-5)
    return new_low + place * (new_high - new_low)


def _point_curve(points, like):
    return _vector(curve_samples(points), like)


@lru_cache(maxsize=64)
def curve_samples(points, count: int = 1024) -> tuple[float, ...]:
    """A smooth curve through `points` (0..255), as 0..1 values, flat beyond the ends.

    Natural cubic spline, as Lightroom draws it, held to the range between them.
    """
    xs, ys = (np.array(axis, dtype=np.float64) / 255.0 for axis in zip(*points))
    n = len(xs)
    gaps = np.diff(xs)
    system, rhs = np.eye(n), np.zeros(n)
    for i in range(1, n - 1):
        system[i, i - 1 : i + 2] = gaps[i - 1], 2 * (gaps[i - 1] + gaps[i]), gaps[i]
        rhs[i] = 6 * ((ys[i + 1] - ys[i]) / gaps[i] - (ys[i] - ys[i - 1]) / gaps[i - 1])
    bend = np.linalg.solve(system, rhs)
    at = np.clip(np.linspace(0.0, 1.0, count), xs[0], xs[-1])
    i = np.clip(np.searchsorted(xs, at, side="right") - 1, 0, n - 2)
    a, b = (xs[i + 1] - at) / gaps[i], (at - xs[i]) / gaps[i]
    values = a * ys[i] + b * ys[i + 1] + ((a**3 - a) * bend[i] + (b**3 - b) * bend[i + 1]) * gaps[i] ** 2 / 6
    return tuple(np.clip(values, 0.0, 1.0).tolist())


def _slider(tone: ToneSettings, look: LookSettings, name: str) -> float:
    return getattr(look, name) if name.startswith("curve_") else getattr(tone, name)


# ---------- colour ----------


def _apply_profile(img, lut):
    """The camera profile: a gain per channel that depends on the colour."""
    grid = (img.clamp(0.0, 1.0) * 2.0 - 1.0)[None, None]  # x, y, z index the last, middle, first axis
    gain = F.grid_sample(lut[None], grid, mode="bilinear", align_corners=True)[0, :, 0]
    return img * torch.exp(gain.permute(1, 2, 0))


def _calibrate(img, look: LookSettings, params: dict):
    amounts = [getattr(look, name) / 100.0 for name in CALIBRATION_SLIDERS]
    if not any(amounts):
        return img
    free = torch.einsum("s,sij->ij", _vector(amounts, img), params["calibration"])
    # Rows that add up to nothing leave greys grey.
    change = torch.cat((free, -free.sum(1, keepdim=True)), dim=1)
    return img @ (torch.eye(3, device=img.device, dtype=img.dtype) + change).T


def _needs_colour(tone: ToneSettings, look: LookSettings) -> bool:
    grades = (look.shadow_sat, look.midtone_sat, look.highlight_sat, look.global_sat)
    lums = (look.shadow_lum, look.midtone_lum, look.highlight_lum, look.global_lum)
    return bool(tone.vibrance or tone.saturation or tone.dehaze or look.has_mixer() or any(grades) or any(lums))


def _adjust_colour(linear, tone: ToneSettings, look: LookSettings, params: dict):
    """Mixer, vibrance, saturation and grading, in OKLab so that changing a colour's hue
    or strength leaves its brightness alone."""
    lab = _to_oklab(linear)
    light, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    chroma = torch.sqrt(a * a + b * b + 1e-10)

    if look.has_mixer():
        hue, saturation, luminance = _mix_bands(torch.atan2(b, a), look, params)
        # Greys have no hue to speak of, only noise, so ease in with colourfulness.
        coloured = (chroma / 0.04).clamp(max=1.0)
        light = light * torch.exp2(luminance * coloured)
        turn = hue * 2.0 * math.pi
        cos, sin = torch.cos(turn), torch.sin(turn)
        a, b = (a * cos - b * sin) * saturation, (a * sin + b * cos) * saturation
        chroma = chroma * saturation

    scale = 1.0
    if tone.vibrance:
        strength, reach = params["vibrance"]
        scale = scale * (1.0 + tone.vibrance / 100.0 * strength * torch.exp(-chroma / reach.clamp(min=0.02)))
    if tone.saturation:
        amount = tone.saturation / 100.0
        scale = scale * (1.0 + (amount * params["saturation_up"][0] if amount > 0 else amount))
    if tone.dehaze:
        scale = scale * (1.0 + tone.dehaze / 100.0 * params["dehaze_chroma"][0])
    if not isinstance(scale, float):
        scale = scale.clamp(min=0.0)
    a, b = a * scale, b * scale

    light, a, b = _grade(light, a, b, look, params)
    return _from_oklab(torch.stack((light, a, b), dim=-1))


def _mix_bands(angle, look: LookSettings, params: dict):
    """Each pixel's hue turn, saturation factor and brightness stops, blended between the
    two mixer colours its hue falls between."""
    centres = params["band_centres"]
    turns = torch.remainder(angle / (2.0 * math.pi) - centres[0], 1.0)
    offsets = torch.cat((centres - centres[0], torch.ones_like(centres[:1])))
    above = torch.searchsorted(offsets.detach().contiguous(), turns.detach().contiguous(), right=True).clamp(1, 8)
    low, high = offsets[above - 1], offsets[above]
    mix = ((turns - low) / (high - low)).clamp(0.0, 1.0)
    mix = mix * mix * (3.0 - 2.0 * mix)

    def blend(per_band):
        return per_band[above - 1] * (1.0 - mix) + per_band[above % 8] * mix

    hue = _vector(look.hue, angle) / 100.0
    saturation = _vector(look.saturation, angle) / 100.0
    luminance = _vector(look.luminance, angle) / 100.0
    strength = torch.where(saturation > 0, params["band_sat_up"], params["band_sat_down"])
    return (
        blend(hue * params["band_hue"]),
        blend(1.0 + saturation * strength).clamp(min=0.0),
        blend(luminance * params["band_lum"]),
    )


def _grade(light, a, b, look: LookSettings, params: dict):
    zones = (
        (look.shadow_hue, look.shadow_sat, look.shadow_lum),
        (look.midtone_hue, look.midtone_sat, look.midtone_lum),
        (look.highlight_hue, look.highlight_sat, look.highlight_lum),
        (look.global_hue, look.global_sat, look.global_lum),
    )
    if not any(sat or lum for _, sat, lum in zones):
        return light, a, b
    middle = 0.5 - look.grade_balance / 100.0 * 0.25
    sharpness = 14.0 - look.grade_blending / 100.0 * 10.0
    bright = torch.sigmoid((light - middle - 0.12) * sharpness)
    dark = torch.sigmoid((middle - 0.12 - light) * sharpness)
    weights = (dark, (1.0 - dark - bright).clamp(min=0.0), bright, torch.ones_like(light))
    base = light.clamp(0.0, 1.0)
    room = torch.sqrt((base * (1.0 - base)).clamp(min=0.0) + 1e-8) * 2.0  # none at black or white
    for index, ((hue, sat, lum), weight) in enumerate(zip(zones, weights)):
        if sat:
            tint_a, tint_b = _hue_direction(hue)
            push = sat / 100.0 * params["grade"][index] * weight * room
            a, b = a + push * tint_a, b + push * tint_b
        if lum:
            light = light * torch.exp2(lum / 100.0 * params["grade_lum"][0] * weight)
    return light, a, b


@lru_cache(maxsize=64)
def _hue_direction(degrees: float) -> tuple[float, float]:
    """Which way in OKLab an on-screen hue lies."""
    import colorsys

    rgb = torch.tensor(colorsys.hsv_to_rgb((degrees % 360.0) / 360.0, 1.0, 1.0), dtype=torch.float32)
    _, a, b = _to_oklab(decode(rgb)[None])[0].tolist()
    size = math.hypot(a, b)
    return a / size, b / size


def _to_oklab(linear):
    lms = linear @ _matrix(_SRGB_TO_LMS, linear).T
    # Wide-gamut colours can go slightly negative here; the offset keeps gradients finite.
    root = torch.sign(lms) * (lms.abs() + 1e-9) ** (1.0 / 3.0)
    return root @ _matrix(_LMS_TO_OKLAB, linear).T


def _from_oklab(lab):
    lms = lab @ torch.linalg.inv(_matrix(_LMS_TO_OKLAB, lab)).T
    return (lms * lms * lms) @ torch.linalg.inv(_matrix(_SRGB_TO_LMS, lab)).T


# ---------- neighbourhoods ----------


def _smooth_regions(luma):
    """Brightness of the region each pixel is in, with edges kept (a guided filter solved
    on a fixed-size reduction, so preview and export agree)."""
    full = luma[None, None]
    small = _reduce(full)
    radius = max(1, round(max(small.shape[-2:]) * _REGION_RADIUS))
    mean = _box_blur(small, radius)
    variance = (_box_blur(small * small, radius) - mean * mean).clamp(min=0.0)
    slope = variance / (variance + _REGION_EPSILON)
    offset = mean * (1.0 - slope)
    slope = _enlarge(_box_blur(slope, radius), full.shape[-2:])
    offset = _enlarge(_box_blur(offset, radius), full.shape[-2:])
    return (slope * full + offset)[0, 0]


def _local_contrast(img, amount, radius_fraction: float):
    """Push brightness away from its surroundings, most in the midtones. One gain for all
    three channels, so colours hold."""
    luma = (img @ _vector(_LUMA, img))[None, None]
    small = _reduce(luma) if radius_fraction * _ANALYSIS_SIZE >= 3.0 else luma
    radius = max(1, round(max(small.shape[-2:]) * radius_fraction / 3.0))
    blurred = small
    for _ in range(3):  # three box blurs are a close stand-in for a Gaussian
        blurred = _box_blur(blurred, radius)
    blurred = _enlarge(blurred, luma.shape[-2:])[0, 0]
    luma = luma[0, 0]
    midtones = 1.0 - (2.0 * luma.clamp(0.0, 1.0) - 1.0).square()
    change = amount * midtones * (luma - blurred)
    return img * ((luma + change).clamp(min=0.0) / luma.clamp(min=1e-4))[..., None]


def _reduce(planes):
    height, width = planes.shape[-2:]
    scale = _ANALYSIS_SIZE / max(height, width)
    if scale >= 1.0:
        return planes
    return F.interpolate(planes, size=(max(1, round(height * scale)), max(1, round(width * scale))), mode="area")


def _enlarge(planes, size):
    if tuple(planes.shape[-2:]) == tuple(size):
        return planes
    return F.interpolate(planes, size=tuple(size), mode="bilinear", align_corners=False)


def _box_blur(planes, radius: int):
    padded = F.pad(planes, (radius,) * 4, mode="replicate")
    return F.avg_pool2d(padded, kernel_size=2 * radius + 1, stride=1)


# ---------- helpers ----------


def encode(linear):
    """The sRGB transfer curve (also how tones are spaced for every slider here)."""
    return torch.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear.clamp(min=0.0031308) ** (1 / 2.4) - 0.055)


def decode(encoded):
    return torch.where(encoded <= 0.04045, encoded / 12.92, ((encoded.clamp(min=0.04045) + 0.055) / 1.055) ** 2.4)


def _vector(values, like):
    return torch.tensor(values, device=like.device, dtype=like.dtype)


_matrix = _vector
