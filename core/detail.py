"""The Detail panel: capture sharpening and colour noise reduction.

Both work in photo pixels, so on a reduced preview they shrink with it, and fade out once
the detail they act on is finer than the preview can hold.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from core.look_settings import LookSettings

_LUMA = (0.2126, 0.7152, 0.0722)
_WIDE_LUMA = (0.2880402, 0.7118741, 0.0000857)
_STRENGTH = 2.6  # at 100, fitted by eye and by edge contrast against Lightroom exports
_HALO_LIMIT = 0.06  # furthest an edge may overshoot at Detail 0
_MASK_CONTRAST = 0.10  # edge contrast that Masking 100 still sharpens fully
_NOISE_RADIUS = 5.0  # pixels
_NOISE_EDGE = 0.06
_NOISE_VARIANCE = 0.002  # colour variation below this is taken for noise, at amount 25


def sharpen(encoded: torch.Tensor, look: LookSettings, pixel_scale: float) -> torch.Tensor:
    """Sharpen brightness only: sharpening colour as well would sharpen its noise."""
    sigma = look.sharpen_radius * 0.7 * pixel_scale
    if sigma < 0.2:
        return encoded  # finer than a pixel of this preview
    luma = (encoded @ encoded.new_tensor(_LUMA))[None, None]
    edges = luma - _gaussian(luma, sigma)

    # Detail decides whether fine texture gets as much as edges do; low values hold back
    # the overshoot that shows up as halos.
    detail = look.sharpen_detail / 100.0
    limit = _HALO_LIMIT * (0.5 + 2.0 * detail)
    change = edges * (look.sharpen_amount / 100.0) * _STRENGTH
    change = limit * torch.tanh(change / limit)

    if look.sharpen_masking:
        wide = _gaussian(luma, max(0.6, 1.5 * pixel_scale))
        across = F.pad(wide, (1, 1, 0, 0), mode="replicate")
        down = F.pad(wide, (0, 0, 1, 1), mode="replicate")
        slope = torch.hypot(across[..., 2:] - across[..., :-2], down[..., 2:, :] - down[..., :-2, :])
        needed = look.sharpen_masking / 100.0 * _MASK_CONTRAST
        change = change * ((slope / needed - 0.25) / 0.75).clamp(0.0, 1.0)
    return encoded + change[0, 0, ..., None]


def reduce_color_noise(linear: torch.Tensor, amount: float, pixel_scale: float) -> torch.Tensor:
    """Smooth the colour of a linear ProPhoto image and leave its brightness alone.

    Colour is averaged over neighbours of similar brightness and colour, so an edge
    between two colours stays put.
    """
    radius = round(_NOISE_RADIUS * pixel_scale * min(1.0, amount / 25.0) ** 0.5)
    if radius < 1:
        return linear
    root = linear.clamp(min=0.0).sqrt()  # about even noise from shadows to highlights
    luma = root @ root.new_tensor(_WIDE_LUMA)
    chroma = torch.stack((root[..., 0] - luma, root[..., 2] - luma))[:, None]
    guide = luma[None, None]

    def mean(planes):
        padded = F.pad(planes, (radius,) * 4, mode="replicate")
        return F.avg_pool2d(padded, 2 * radius + 1, stride=1)

    epsilon = (_NOISE_EDGE * min(1.0, amount / 100.0 + 0.25)) ** 2 * 0.25
    own_mean = mean(chroma)
    own_variance = (mean(chroma * chroma) - own_mean * own_mean).clamp(min=0.0)
    guide_mean = mean(guide)
    guide_variance = (mean(guide * guide) - guide_mean * guide_mean).clamp(min=0.0)
    shared = mean(guide * chroma) - guide_mean * own_mean
    slope = shared / (guide_variance + epsilon)
    follows_luma = mean(slope) * guide + mean(own_mean - slope * guide_mean)
    # Where colour really changes, not just brightness, keep the original.
    noise = _NOISE_VARIANCE * amount / 25.0
    keep = own_variance.square() / (own_variance.square() + noise * noise)
    chroma = follows_luma + keep * (chroma - follows_luma)

    red, blue = chroma[0, 0] + luma, chroma[1, 0] + luma
    weights = _WIDE_LUMA
    green = (luma - weights[0] * red - weights[2] * blue) / weights[1]
    return torch.stack((red, green, blue), dim=-1).clamp(min=0.0).square()


def _gaussian(planes: torch.Tensor, sigma: float) -> torch.Tensor:
    reach = max(1, round(sigma * 3))
    offsets = torch.arange(-reach, reach + 1, device=planes.device, dtype=planes.dtype)
    kernel = torch.exp(-offsets.square() / (2 * sigma * sigma))
    kernel = kernel / kernel.sum()
    planes = F.conv2d(F.pad(planes, (reach, reach, 0, 0), mode="replicate"), kernel[None, None, None, :])
    return F.conv2d(F.pad(planes, (0, 0, reach, reach), mode="replicate"), kernel[None, None, :, None])
