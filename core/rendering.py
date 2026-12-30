"""The steps from a decoded photo to finished pixels, shared by Develop and batch export."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Callable

import numpy as np

from core.display import linear_to_srgb8
from core.lens_correction import LensSettings, apply_lens_correction
from core.look_settings import LookSettings
from core.raw_loader import RawImage, load_raw, load_raw_wide, widen
from core.tone_pipeline import ENGINE_CURRENT, ToneSettings, apply_tone


def decode_for(path: str | Path, engine: int) -> RawImage:
    """Decode a photo the way `engine` expects it."""
    return load_raw_wide(path) if engine == ENGINE_CURRENT else load_raw(path)


def redecode_for(raw: RawImage, path: str | Path | None, engine: int) -> RawImage:
    """`raw` if it already suits `engine`, otherwise a fresh decode that does."""
    if raw.wide_gamut == (engine == ENGINE_CURRENT):
        return raw
    if path is not None:
        return decode_for(path, engine)
    if engine == ENGINE_CURRENT:
        return replace(raw, rgb=widen(raw.rgb), wide_gamut=True)
    raise ValueError("a wide-gamut image without a file can't go back to an older engine")


def correct_for_lens(rgb: np.ndarray, raw: RawImage, lens: LensSettings) -> np.ndarray:
    """The automatic lens profile, when it is on, the lens is known, and the engine is
    the current one."""
    if not (raw.wide_gamut and raw.scene_linear and lens.use_profile):
        return rgb
    from core.lens_profile import correct_lens, has_profile

    if not has_profile(raw.lens_model):
        return rgb
    return _on_best_device(
        rgb, lambda image: correct_lens(image, raw.lens_model, raw.focal_length_mm, raw.aperture)
    )


def render_finished(
    rgb: np.ndarray, raw: RawImage, lens: LensSettings, tone: ToneSettings, look: LookSettings
) -> np.ndarray:
    """Full-size, 8-bit sRGB. `rgb` has already been through `correct_for_lens`."""
    image = apply_lens_correction(rgb, lens)
    if not raw.wide_gamut:
        return linear_to_srgb8(apply_tone(image, tone, raw.scene_linear))
    from core.develop_engine import develop

    return _on_best_device(image, lambda tensor: to_8bit(develop(tensor, tone, look, raw.scene_linear)))


def to_8bit(encoded):
    import torch

    return (encoded * 255.0 + 0.5).to(torch.uint8)


def _on_best_device(array: np.ndarray, work: Callable) -> np.ndarray:
    import torch

    source = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))
    with torch.inference_mode():
        if torch.cuda.is_available():
            try:
                return work(source.to("cuda")).cpu().numpy()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()  # something else has the card; the CPU still works
        return work(source).numpy()
