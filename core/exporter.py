"""Export rendered images to JPEG, singly or as a batch of portfolio picks."""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import rawpy
from PIL import ExifTags, Image, ImageCms

from core.denoise import apply_denoise_result, blend_denoised, encode_for_denoise
from core.denoise_cache import DenoiseCache
from core.display import linear_to_srgb8
from core.edit_state import EditState
from core.rendering import correct_for_lens, decode_for, render_finished
from core.formats import RAW_SUFFIXES

_SRGB_PROFILE = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()

ProgressCallback = Callable[[int, int], None]
CancelCheck = Callable[[], bool]
DenoiserFactory = Callable[[], object]  # deferred: loading the model is slow


@dataclass(frozen=True)
class BatchExportResult:
    exported: int
    failed: int
    cancelled: bool = False

    @property
    def total(self) -> int:
        return self.exported + self.failed


def export_jpeg(rgb: np.ndarray, path: str, quality: int, source: str | Path | None = None) -> None:
    """Save an RGB array (float32 linear in [0, 1], or already-uint8 sRGB) as a JPEG.

    `quality` is the standard JPEG 1-100 quality scale (Pillow's `quality` param).
    Shooting data is copied from `source`, the photo this was rendered from.
    """
    srgb8 = rgb if rgb.dtype == np.uint8 else linear_to_srgb8(rgb)
    Image.fromarray(srgb8).save(
        Path(path),
        format="JPEG",
        quality=quality,
        subsampling=0,  # colour at full resolution; halving it smears fine red detail
        icc_profile=_SRGB_PROFILE,
        exif=_shooting_data(source) if source is not None else b"",
    )


def _shooting_data(source: str | Path) -> bytes:
    """The camera, lens and exposure tags of a photo, or nothing if it has none."""
    try:
        path = Path(source)
        if path.suffix.lower() in RAW_SUFFIXES:
            with rawpy.imread(str(path)) as raw:
                embedded = raw.extract_thumb()
            if embedded.format != rawpy.ThumbFormat.JPEG:
                return b""
            opened = Image.open(io.BytesIO(embedded.data))
        else:
            opened = Image.open(path)
        with opened as image:
            exif = image.getexif()
            exif.get_ifd(ExifTags.IFD.Exif)  # Pillow only writes back the parts it has read
            exif[ExifTags.Base.Orientation] = 1  # the pixels are already upright
            return exif.tobytes()
    except Exception:
        return b""  # tags are a courtesy; the picture matters more


def render_with_edits(
    photo_path: str | Path,
    edits: EditState,
    denoise_cache: DenoiseCache | None = None,
    get_denoiser: DenoiserFactory | None = None,
) -> np.ndarray:
    """Decode a photo and apply its saved adjustments, denoise included. 8-bit sRGB out.

    The denoise result normally comes from the cache; the model only runs for a photo
    that has denoise on but no stored result.
    """
    raw_image = decode_for(photo_path, edits.tone.engine)
    base = raw_image.rgb
    if edits.denoise_enabled:
        denoised = _denoise(photo_path, base, denoise_cache, get_denoiser, raw_image.wide_gamut)
        base = blend_denoised(base, denoised, edits.denoise_amount)
    base = correct_for_lens(base, raw_image, edits.lens)
    return render_finished(base, raw_image, edits.lens, edits.tone, edits.look)


def _denoise(photo_path, rgb, denoise_cache, get_denoiser, wide: bool) -> np.ndarray:
    result = denoise_cache.get(photo_path, wide) if denoise_cache is not None else None
    if result is None or result.shape != rgb.shape:
        if get_denoiser is None:
            raise ValueError("photo needs AI denoise, but no denoiser is available")
        result = get_denoiser().denoise(encode_for_denoise(rgb))
        if denoise_cache is not None:
            denoise_cache.put(photo_path, result, wide)
    return apply_denoise_result(rgb, result)


def export_photos(
    photos: Iterable,
    output_dir: str | Path,
    quality: int,
    progress_cb: ProgressCallback | None = None,
    should_cancel: CancelCheck | None = None,
    denoise_cache: DenoiseCache | None = None,
    get_denoiser: DenoiserFactory | None = None,
) -> BatchExportResult:
    """Export each photo to `output_dir` as a JPEG, applying that photo's own edits.

    `photos` are `core.catalog.Photo` records. Output filenames follow the source
    stem, de-duplicated so two shoots sharing a filename can't overwrite each other.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    photos = list(photos)
    total = len(photos)
    exported = failed = 0

    for index, photo in enumerate(photos, start=1):
        if should_cancel is not None and should_cancel():
            return BatchExportResult(exported=exported, failed=failed, cancelled=True)
        try:
            rendered = render_with_edits(photo.path, photo.edits, denoise_cache, get_denoiser)
            export_jpeg(rendered, str(_unique_destination(output_dir, photo.filename)), quality, photo.path)
            exported += 1
        except Exception:
            failed += 1  # one bad file shouldn't abort a portfolio export
        if progress_cb is not None:
            progress_cb(index, total)

    return BatchExportResult(exported=exported, failed=failed)


def _unique_destination(output_dir: Path, filename: str) -> Path:
    stem = Path(filename).stem
    candidate = output_dir / f"{stem}.jpg"
    counter = 2
    while candidate.exists():
        candidate = output_dir / f"{stem}_{counter}.jpg"
        counter += 1
    return candidate
