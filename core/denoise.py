"""AI denoise: tiled GPU inference using a real-sensor-noise-trained NAFNet (SIDD) model.

The model itself only knows how to denoise one manageable tile at a time (memory
bound), so `denoise_tiled` splits the image into overlapping tiles, runs a supplied
`tile_fn` on each, and blends the results back with a feathered mask so tile seams
don't show. `tile_fn` is a plain callable so the blending logic can be unit-tested
with a cheap mock instead of the real network.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Protocol

import cv2
import numpy as np

MODEL_DIR = Path(__file__).parent.parent / "models"
DEFAULT_TILE_SIZE = 512
DEFAULT_OVERLAP = 32
_ROWS_PER_JOB = 128

# Images go to the denoiser and come back as 12-bit gamma-encoded values in a uint16
# array. Eight bits is too few: a dark wall covers only half a dozen levels, and with the
# noise gone nothing hides the steps between them once shadows are lifted.
DENOISE_MAX = 4095
_GAMMA = 2.2

_COLOUR_MATCH_SIGMA = 48.0  # pixels; well above noise and texture, well below a tile
_COLOUR_MATCH_REDUCTION = 8
_COLOUR_MATCH_LIMIT = 0.1 * DENOISE_MAX  # a bigger change is an edge, not colour drift

TileFn = Callable[[np.ndarray], np.ndarray]  # HxWx3 tile in -> same shape and scale out, any dtype


class ProgressCallback(Protocol):
    def __call__(self, done: int, total: int) -> None: ...


def denoise_tiled(
    rgb: np.ndarray,
    tile_fn: TileFn,
    tile_size: int = DEFAULT_TILE_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    progress_cb: ProgressCallback | None = None,
) -> np.ndarray:
    """Run `tile_fn` over `rgb` (integer pixels) in overlapping tiles, blended with a feathered mask."""
    height, width = rgb.shape[:2]
    output = np.zeros((height, width, 3), dtype=np.float32)
    weight = np.zeros((height, width, 1), dtype=np.float32)

    stride = tile_size - overlap
    y_starts = _tile_starts(height, tile_size, stride)
    x_starts = _tile_starts(width, tile_size, stride)
    total = len(y_starts) * len(x_starts)
    done = 0

    for y0 in y_starts:
        y1 = min(y0 + tile_size, height)
        for x0 in x_starts:
            x1 = min(x0 + tile_size, width)
            tile = rgb[y0:y1, x0:x1]
            result_tile = tile_fn(tile).astype(np.float32)
            mask = _feather_mask(y0, y1, x0, x1, height, width, overlap)

            output[y0:y1, x0:x1] += result_tile * mask
            weight[y0:y1, x0:x1] += mask
            done += 1
            if progress_cb is not None:
                progress_cb(done, total)

    blended = output / np.clip(weight, 1e-6, None)
    return np.clip(np.rint(blended), 0, np.iinfo(rgb.dtype).max).astype(rgb.dtype)


def encode_for_denoise(linear: np.ndarray) -> np.ndarray:
    """Linear float RGB -> the 12-bit gamma-encoded form the denoiser works in."""
    encoded = np.empty(linear.shape, dtype=np.uint16)

    def fill(rows: slice) -> None:
        gamma = np.clip(linear[rows], 0.0, 1.0) ** (1.0 / _GAMMA)
        encoded[rows] = np.rint(gamma * DENOISE_MAX)

    _in_row_bands(fill, linear.shape[0])
    return encoded


def match_regional_colour(original: np.ndarray, denoised: np.ndarray) -> np.ndarray:
    """Give the denoised image the original's colour at large scale.

    The model judges each tile by its own average, so neighbouring tiles come back in
    slightly different tints: blocks on a plain wall. Noise averages out over a region,
    so the original already has the right regional colour, and any broad difference
    between the two is the model's drift.
    """
    height, width = original.shape[:2]
    change = denoised.astype(np.float32) - original.astype(np.float32)
    np.clip(change, -_COLOUR_MATCH_LIMIT, _COLOUR_MATCH_LIMIT, out=change)
    scale = _COLOUR_MATCH_REDUCTION
    small_size = (max(1, round(width / scale)), max(1, round(height / scale)))
    small = cv2.resize(change, small_size, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), _COLOUR_MATCH_SIGMA / scale)
    drift = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.clip(np.rint(denoised - drift), 0, DENOISE_MAX).astype(np.uint16)


def apply_denoise_result(original: np.ndarray, denoised: np.ndarray) -> np.ndarray:
    """Carry the denoiser's 12-bit result over to the full-precision linear original.

    Takes only what the model *changed*, so detail it left alone keeps the bit depth of
    the RAW decode.
    """
    to_linear = (np.arange(DENOISE_MAX + 1, dtype=np.float32) / DENOISE_MAX) ** _GAMMA
    result = np.empty_like(original, dtype=np.float32)

    encoded = encode_for_denoise(original)

    def fill(rows: slice) -> None:
        correction = to_linear[denoised[rows]] - to_linear[encoded[rows]]
        result[rows] = np.clip(original[rows] + correction, 0.0, 1.0)

    _in_row_bands(fill, original.shape[0])
    return result


def _in_row_bands(fill: Callable[[slice], None], height: int) -> None:
    """Run `fill` over bands of rows on several cores. NumPy releases the GIL, so this
    really is parallel. It matters because opening a photo waits for it."""
    bands = [slice(start, start + _ROWS_PER_JOB) for start in range(0, height, _ROWS_PER_JOB)]
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        list(pool.map(fill, bands))


def blend_denoised(original: np.ndarray, denoised: np.ndarray, amount: float) -> np.ndarray:
    """Blend toward the original so fine detail the model smoothed away comes back."""
    if amount >= 1.0:
        return denoised
    return (original + (denoised - original) * amount).astype(np.float32)


def _tile_starts(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size, stride))
    starts.append(length - tile_size)  # make sure the last tile reaches the far edge
    return sorted(set(starts))


def _feather_mask(y0: int, y1: int, x0: int, x1: int, height: int, width: int, overlap: int) -> np.ndarray:
    """Linear ramp on edges that border another tile; full weight on edges at the image border."""
    h, w = y1 - y0, x1 - x0
    ramp = max(1, min(overlap, h // 2, w // 2))
    fade_in = np.arange(1, ramp + 1, dtype=np.float32) / (ramp + 1)

    row = np.ones(h, dtype=np.float32)
    if y0 > 0:
        row[:ramp] = fade_in
    if y1 < height:
        row[-ramp:] = fade_in[::-1]

    col = np.ones(w, dtype=np.float32)
    if x0 > 0:
        col[:ramp] = fade_in
    if x1 < width:
        col[-ramp:] = fade_in[::-1]

    return (row[:, None] * col[None, :])[..., None]


class NafnetDenoiser:
    """Wraps nafnetlib's SIDD-trained NAFNet for use as a `denoise_tiled` tile_fn."""

    def __init__(self, model_id: str = "sidd_width64", device: str = "auto"):
        import torch
        from nafnetlib import DenoiseProcessor  # deferred: torch/model init is slow

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        MODEL_DIR.mkdir(exist_ok=True)
        processor = DenoiseProcessor(model_id=model_id, model_dir=str(MODEL_DIR), device=device)
        # The network itself, because the library's own `process` is 8-bit in and out.
        self._net = processor.net.net_g.eval()
        self._device = device

    def tile_fn(self, tile: np.ndarray) -> np.ndarray:
        import torch

        with torch.inference_mode():
            planes = torch.from_numpy(tile.astype(np.float32) / DENOISE_MAX).permute(2, 0, 1)
            result = self._net(planes[None].to(self._device))[0]
            return result.permute(1, 2, 0).cpu().numpy() * DENOISE_MAX

    def denoise(
        self,
        rgb: np.ndarray,
        tile_size: int = DEFAULT_TILE_SIZE,
        overlap: int = DEFAULT_OVERLAP,
        progress_cb: ProgressCallback | None = None,
    ) -> np.ndarray:
        """12-bit gamma-encoded RGB in (see `encode_for_denoise`), the same out."""
        denoised = denoise_tiled(rgb, self.tile_fn, tile_size, overlap, progress_cb)
        return match_regional_colour(rgb, denoised)
