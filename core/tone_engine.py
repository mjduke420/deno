"""The second tone engine: local Highlights/Shadows and a camera-like base curve.

Written once, in torch, and used by both the interactive preview and the export (on
the GPU when there is one, on the CPU otherwise), so the two cannot drift apart.

Anything that looks at a neighbourhood works from a fixed-size reduction of the whole
photo rather than from its pixels, so a screen-sized proxy and the full-size export
come out the same. `core.tone_pipeline.apply_tone` is the entry point; photos edited
before this engine existed stay on the legacy one there. Newer photos use
`core.develop_engine`; this one is kept as it was for the photos edited with it.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from core.tone_pipeline import (
    _CLARITY_RADIUS,
    _DEHAZE_STRENGTH,
    _POINT_RANGE,
    _WORKING_GAMMA,
    ToneSettings,
    white_balance_gains,
)

_LUMA_WEIGHTS = (0.2126, 0.7152, 0.0722)
_ANALYSIS_SIZE = 768  # long edge of the reduction that neighbourhood operations use

# Edge-aware blur that splits brightness into regions (moved by the sliders) and the
# texture inside them (kept). Contrast well above the epsilon counts as an edge.
_REGION_RADIUS = 0.025  # fraction of the long edge
_REGION_EPSILON = 0.01

_SHADOW_STOPS = 2.0  # linear stops of lift in the deepest shadows at +100
_SHADOW_END = 0.8  # gamma-space tone above which Shadows does nothing
_HIGHLIGHT_START = 0.4  # gamma-space tone below which Highlights does nothing
_HIGHLIGHT_COMPRESSION = 1.3  # at -100, white lands at about 0.74
_HIGHLIGHT_BOOST = 0.15

# Base curve: a sigmoid in logit space, fitted to a Canon EOS R8's own JPEG rendering.
_CURVE_SLOPE = 1.8
_CURVE_TOE = 0.345


def apply_tone_current(rgb: np.ndarray, settings: ToneSettings, base_curve: bool) -> np.ndarray:
    """NumPy in, NumPy out; linear light both ways."""
    source = torch.from_numpy(np.ascontiguousarray(rgb, dtype=np.float32))
    if torch.cuda.is_available():
        try:
            return tone_tensor(source.to("cuda"), settings, base_curve).cpu().numpy()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()  # something else has the card; the CPU still works
    return tone_tensor(source, settings, base_curve).numpy()


@torch.inference_mode()
def tone_tensor(image: torch.Tensor, tone: ToneSettings, base_curve: bool) -> torch.Tensor:
    """Apply `tone` to an (H, W, 3) linear-light tensor, on whatever device holds it."""
    img = image
    gains = white_balance_gains(tone.temperature, tone.tint)
    if gains != (1.0, 1.0, 1.0):
        img = img * torch.tensor(gains, device=img.device, dtype=img.dtype)
    img = torch.clamp(img * (2.0**tone.exposure), min=0.0).pow(_WORKING_GAMMA)

    # Before the base curve, while tones pushed past white still hold their detail.
    if tone.shadows or tone.highlights:
        img = img * _region_gain(img, tone.shadows / 100.0, tone.highlights / 100.0)
    if base_curve:
        img = _apply_base_curve(img)

    if tone.dehaze:
        img = _apply_dehaze(img, tone.dehaze / 100.0)

    black_point = (tone.blacks / 100.0) * _POINT_RANGE
    white_point = 1.0 + (tone.whites / 100.0) * _POINT_RANGE
    img = (img - black_point) / max(white_point - black_point, 1e-6)
    img = 0.5 + (img - 0.5) * (1.0 + tone.contrast / 100.0)

    if tone.clarity:
        img = _apply_clarity(img, tone.clarity / 100.0)
    if tone.vibrance:
        img = _apply_vibrance(img, tone.vibrance / 100.0)
    if tone.saturation:
        grey = img.mean(dim=-1, keepdim=True)
        img = grey + (img - grey) * (1.0 + tone.saturation / 100.0)

    return torch.clamp(img, 0.0, 1.0).pow(1.0 / _WORKING_GAMMA)


# ---------- highlights / shadows ----------


def _region_gain(img, shadows: float, highlights: float):
    """Per-pixel gain that moves whole regions and leaves the texture in them alone.

    One gain for all three channels, so hue is unchanged, and multiplying rather than
    adding means black stays black.
    """
    luma = img @ torch.tensor(_LUMA_WEIGHTS, device=img.device, dtype=img.dtype)
    region = _smooth_regions(luma).clamp(min=1e-4)

    target = region
    if shadows:
        weight = (1.0 - region / _SHADOW_END).clamp(min=0.0).square()
        target = target * torch.exp2(shadows * _SHADOW_STOPS * _WORKING_GAMMA * weight)
    if highlights:
        above = (region - _HIGHLIGHT_START).clamp(min=0.0)
        if highlights < 0:
            moved = above / (1.0 - highlights * _HIGHLIGHT_COMPRESSION * above) - above
        else:
            moved = highlights * _HIGHLIGHT_BOOST * (above / (1.0 - _HIGHLIGHT_START)).square()
        target = target + moved
    return (target / region).unsqueeze(-1)


def _smooth_regions(luma):
    """Guided filter of `luma` by itself, solved on the reduction and applied at full
    size, so region boundaries stay sharp and there are no halos."""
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


# ---------- base curve ----------


def _apply_base_curve(img):
    """The contrast a camera or RAW converter adds before you touch a slider.

    Per channel, which also gives colour the lift that film-like curves do. The slope
    reaches zero at white, so highlights roll off instead of clipping abruptly.
    """
    x = img.clamp(0.0, 1.0)
    rising = x.pow(_CURVE_SLOPE)
    return rising / (rising + _CURVE_TOE * (1.0 - x).pow(_CURVE_SLOPE))


# ---------- presence ----------


def _apply_dehaze(img, amount: float):
    """Take the image off (or put it on) the floor that haze lays under a scene."""
    darkest = _reduce(img.amin(dim=-1)[None, None])
    veil = torch.quantile(darkest.flatten(), 0.90).item()
    if veil <= 1e-6:
        return img
    strength = amount * _DEHAZE_STRENGTH * veil
    return (img - strength) / max(1.0 - strength, 1e-6)


def _apply_clarity(img, amount: float):
    """Large-radius unsharp mask, weighted toward the midtones."""
    small = _reduce(img.permute(2, 0, 1)[None])
    radius = max(1, round(max(small.shape[-2:]) * _CLARITY_RADIUS))
    # Three box blurs are a close stand-in for the Gaussian, at any radius.
    blurred = small
    for _ in range(3):
        blurred = _box_blur(blurred, max(1, radius // 3))
    blurred = _enlarge(blurred, img.shape[:2])[0].permute(1, 2, 0)

    luminance = img.mean(dim=-1, keepdim=True).clamp(0.0, 1.0)
    midtone_weight = 1.0 - (2.0 * luminance - 1.0).square()
    return img + amount * midtone_weight * (img - blurred)


def _apply_vibrance(img, amount: float):
    """Saturation that moves muted colours most."""
    grey = img.mean(dim=-1, keepdim=True)
    deviation = img - grey
    saturation = deviation.abs().amax(dim=-1, keepdim=True)
    weight = 1.0 - (saturation * 2.0).clamp(0.0, 1.0)
    return grey + deviation * (1.0 + amount * weight)


# ---------- helpers (N x C x H x W) ----------


def _reduce(planes):
    height, width = planes.shape[-2:]
    scale = _ANALYSIS_SIZE / max(height, width)
    if scale >= 1.0:
        return planes
    size = (max(1, round(height * scale)), max(1, round(width * scale)))
    return F.interpolate(planes, size=size, mode="area")


def _enlarge(planes, size):
    if tuple(planes.shape[-2:]) == tuple(size):
        return planes
    return F.interpolate(planes, size=tuple(size), mode="bilinear", align_corners=False)


def _box_blur(planes, radius: int):
    padded = F.pad(planes, (radius, radius, radius, radius), mode="replicate")
    return F.avg_pool2d(padded, kernel_size=2 * radius + 1, stride=1)
