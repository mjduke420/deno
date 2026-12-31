"""Decode photos into linear RGB arrays plus shooting metadata.

RAW files (CR3/CR2/ORF/NEF/…) go through LibRaw; already-rendered images (JPEG/PNG/
TIFF) are linearised from sRGB so the rest of the pipeline can treat both the same.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import rawpy
from PIL import Image, ImageOps

from core.display import srgb8_to_linear

PLAIN_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

_SRGB_TO_PROPHOTO = np.linalg.inv(
    np.array(
        [
            [2.0343673, -0.7275763, -0.3067910],
            [-0.2288105, 1.2317439, -0.0029334],
            [-0.0085650, -0.1532687, 1.1618337],
        ],
        dtype=np.float32,
    )
)


@dataclass(frozen=True)
class RawImage:
    rgb: np.ndarray  # (H, W, 3) float32 in [0, 1], demosaiced + camera white balance applied, linear gamma
    iso: float | None
    lens_model: str | None
    focal_length_mm: float | None
    aperture: float | None
    shutter_speed: float | None
    scene_linear: bool = False  # straight off the sensor, so it still needs a base curve
    wide_gamut: bool = False  # ProPhoto primaries, for the current engine; otherwise sRGB


def load_raw(path: str | Path) -> RawImage:
    """Decode a photo to a linear RGB array and extract shooting metadata."""
    path = Path(path)
    if path.suffix.lower() in PLAIN_IMAGE_SUFFIXES:
        return _load_plain_image(path)
    return _load_raw_file(path)


def load_raw_wide(path: str | Path, half_size: bool = False) -> RawImage:
    """Decode for the current engine: linear ProPhoto RGB, so strong colours aren't clipped
    before they can be adjusted, and trimmed to the frame the camera reports."""
    path = Path(path)
    if path.suffix.lower() in PLAIN_IMAGE_SUFFIXES:
        plain = _load_plain_image(path)
        return replace(plain, rgb=widen(plain.rgb), wide_gamut=True)
    return _load_raw_file(path, wide=True, half_size=half_size)


def widen(rgb: np.ndarray) -> np.ndarray:
    """Linear sRGB as linear ProPhoto."""
    return np.ascontiguousarray(rgb @ _SRGB_TO_PROPHOTO.T, dtype=np.float32)


def _load_raw_file(path: Path, wide: bool = False, half_size: bool = False) -> RawImage:
    options = {"output_color": rawpy.ColorSpace.ProPhoto, "half_size": half_size} if wide else {}
    with rawpy.imread(str(path)) as raw:
        rgb16 = raw.postprocess(
            use_camera_wb=True,
            no_auto_bright=True,
            output_bps=16,
            gamma=(1, 1),
            **options,
        )
        if wide:
            rgb16 = _trim_to_frame(rgb16, raw.sizes, 2 if half_size else 1)
        other = raw.other
        lens = raw.lens

    return RawImage(
        rgb=rgb16.astype(np.float32) / 65535.0,
        iso=other.iso_speed if other else None,
        lens_model=lens.model if lens and lens.model else None,
        focal_length_mm=other.focal_length if other else None,
        aperture=other.aperture if other else None,
        shutter_speed=other.shutter_speed if other else None,
        scene_linear=True,
        wide_gamut=wide,
    )


def _trim_to_frame(rgb: np.ndarray, sizes, reduction: int) -> np.ndarray:
    """Cut the few extra rows and columns the sensor records around the actual photo."""
    if not sizes.crop_width or not sizes.crop_height:
        return rgb
    left = max(0, sizes.crop_left_margin - sizes.left_margin)
    top = max(0, sizes.crop_top_margin - sizes.top_margin)
    right = sizes.width - left - sizes.crop_width
    bottom = sizes.height - top - sizes.crop_height
    if right < 0 or bottom < 0:
        return rgb
    # Margins are given for the sensor's orientation; the decode is already turned upright.
    margins = {
        0: (left, top, right, bottom),
        3: (right, bottom, left, top),
        5: (top, right, bottom, left),
        6: (bottom, left, top, right),
    }.get(sizes.flip)
    if margins is None:
        return rgb
    left, top, right, bottom = (margin // reduction for margin in margins)
    height, width = rgb.shape[:2]
    return rgb[top : height - bottom, left : width - right]


def _load_plain_image(path: Path) -> RawImage:
    """Already-rendered images carry no RAW metadata, so only pixels are recovered."""
    with Image.open(path) as img:
        upright = ImageOps.exif_transpose(img.convert("RGB"))
        srgb8 = np.asarray(upright, dtype=np.uint8)

    return RawImage(
        rgb=srgb8_to_linear(srgb8),
        iso=None,
        lens_model=None,
        focal_length_mm=None,
        aperture=None,
        shutter_speed=None,
    )
