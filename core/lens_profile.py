"""Automatic lens corrections, for the lenses `profile.npz` knows.

A profile says how much a lens darkens toward the corners, how it bends straight lines, and
how far it spreads red and blue apart. All three were measured by `tools/fit_profile.py`
from RAWs and the versions of them Lightroom had corrected with its own lens profiles.

Positions are measured from the centre of the frame, with the corners at a radius of 1.
"""
from __future__ import annotations

import math
import re
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

FALLOFF_KNOTS = 4
_PRIME_APERTURES = (1.8, 2.8, 4.0, 8.0)  # where a fixed lens's falloff is recorded
_ZOOM_POSITIONS = (0.0, 1 / 3, 2 / 3, 1.0)  # through a zoom's range, in stops of focal length


def falloff_position(lens_model: str | None, focal_length: float | None, aperture: float | None) -> float:
    """Where between the recorded points (0 .. FALLOFF_KNOTS - 1) a photo sits. A prime's
    falloff changes mostly with aperture, a slow zoom's with focal length."""
    zoom = _zoom_range(lens_model or "")
    if zoom and focal_length:
        reach = math.log(max(focal_length, zoom[0]) / zoom[0]) / math.log(zoom[1] / zoom[0])
        return float(np.interp(reach, _ZOOM_POSITIONS, range(FALLOFF_KNOTS)))
    stops = [math.log2(value) for value in _PRIME_APERTURES]
    return float(np.interp(math.log2(aperture or 4.0), stops, range(FALLOFF_KNOTS)))


def falloff_gain(image, table, position: float):
    """Brightness gain per pixel for an (H, W, 3) image, 1.0 at the centre."""
    height, width = image.shape[:2]
    ys = (torch.arange(height, device=image.device, dtype=image.dtype) + 0.5) / height * 2 - 1
    xs = (torch.arange(width, device=image.device, dtype=image.dtype) + 0.5) / width * 2 - 1
    size = math.hypot(height, width)
    squared = (ys * height / size).square()[:, None] + (xs * width / size).square()[None, :]
    first, second = at(table, position)
    return 1.0 + squared * (first + second * squared)


def bend(image, distortion, fringe):
    """Straighten an (H, W, 3) image. `distortion` holds three radial coefficients, and
    `fringe` how much further out red and blue landed than green."""
    height, width = image.shape[:2]
    half = math.hypot(height, width) / 2
    ys = (torch.arange(height, device=image.device, dtype=torch.float32) - (height - 1) / 2) / half
    xs = (torch.arange(width, device=image.device, dtype=torch.float32) - (width - 1) / 2) / half
    squared = ys.square()[:, None] + xs.square()[None, :]
    k0, k1, k2 = distortion
    scale = 1.0 + k0 + squared * (k1 + k2 * squared)
    planes = image.permute(2, 0, 1)
    result = []
    for plane, spread in zip(planes, (fringe[0], 0.0, fringe[1])):
        reach = scale * (1.0 + spread)
        grid = torch.stack(
            (xs[None, :] * reach * half / ((width - 1) / 2), ys[:, None] * reach * half / ((height - 1) / 2)), dim=-1
        )
        # Bicubic, because bilinear would visibly soften every photo.
        sampled = F.grid_sample(
            plane[None, None], grid[None], mode="bicubic", padding_mode="border", align_corners=True
        )
        result.append(sampled[0, 0])
    return torch.stack(result, dim=-1).clamp(min=0.0)


def correct_lens(image, lens_model: str | None, focal_length: float | None, aperture: float | None):
    """Apply everything known about the lens, or return the image as it is."""
    tables = _tables(str(image.device)).get(lens_model)
    if tables is None:
        return image
    position = falloff_position(lens_model, focal_length, aperture)
    if "falloff" in tables:
        image = image * falloff_gain(image, tables["falloff"], position)[..., None]
    if "distortion" in tables:
        image = bend(image, at(tables["distortion"], position), at(tables["fringe"], position))
    return image


def at(table, position: float):
    """A table's row at a position between its knots."""
    below = min(int(position), FALLOFF_KNOTS - 2)
    return torch.lerp(table[below], table[below + 1], position - below)


def has_profile(lens_model: str | None) -> bool:
    return lens_model in _tables("cpu")


@lru_cache(maxsize=4)
def _tables(device: str) -> dict[str, dict[str, torch.Tensor]]:
    """{lens: {"falloff" | "distortion" | "fringe": one row per knot}}"""
    from core.develop_engine import PROFILE_PATH

    found: dict[str, dict[str, torch.Tensor]] = {}
    if PROFILE_PATH.exists():
        with np.load(PROFILE_PATH) as stored:
            for name in stored.files:
                kind, _, lens = name.partition(":")
                if lens:
                    found.setdefault(lens, {})[kind] = torch.from_numpy(stored[name]).to(device)
    return found


def _zoom_range(lens_model: str) -> tuple[float, float] | None:
    found = re.search(r"(\d+)-(\d+)mm", lens_model)
    return (float(found[1]), float(found[2])) if found else None
