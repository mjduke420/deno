"""Orchestrates the RAW-decode -> (denoise) -> lens-correction -> tone -> display pipeline.

Expensive stages (RAW decode, AI denoise) are cached separately from the cheap,
live-adjustable ones (lens correction, tone), so dragging a slider never re-triggers
GPU work — only loading a new file or (re-)running denoise does.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from core.denoise import apply_denoise_result, blend_denoised
from core.denoise_cache import DenoiseCache
from core.display import linear_to_srgb8
from core.edit_state import DEFAULT_DENOISE_AMOUNT, EditState
from core.lens_correction import LensSettings, apply_lens_correction
from core.preview_renderer import PreviewRenderer
from core.raw_loader import RawImage, load_raw
from core.tone_pipeline import ToneSettings, apply_tone


class Denoiser(Protocol):
    def denoise(self, rgb_uint8: np.ndarray, progress_cb: object = None) -> np.ndarray: ...


class Pipeline:
    def __init__(
        self, preview: PreviewRenderer | None = None, denoise_cache: DenoiseCache | None = None
    ) -> None:
        self._raw: RawImage | None = None
        self._path: str | None = None
        self._denoise_cache = denoise_cache
        self._denoised_base: np.ndarray | None = None  # linear RGB, cached until reload/re-denoise
        self.lens = LensSettings()
        self.tone = ToneSettings()
        self.denoise_enabled = False
        self._denoise_amount = DEFAULT_DENOISE_AMOUNT
        self._blended_base: np.ndarray | None = None  # denoised, blended at the current amount
        # Interactive preview runs from a GPU-resident proxy; `render()` remains the
        # full-resolution path used for export.
        self.preview = preview if preview is not None else PreviewRenderer()
        self._preview_source: np.ndarray | None = None

    @property
    def denoise_amount(self) -> float:
        """How much of the denoise result to apply, 0.0 to 1.0."""
        return self._denoise_amount

    @denoise_amount.setter
    def denoise_amount(self, amount: float) -> None:
        amount = min(1.0, max(0.0, float(amount)))
        if amount != self._denoise_amount:
            self._denoise_amount = amount
            self._blended_base = None  # recomputed on next render

    def load(self, path: str) -> RawImage:
        self._raw = load_raw(path)
        self._path = path
        self._denoised_base = None
        self._blended_base = None
        self.denoise_enabled = False
        self._refresh_preview_source()
        return self._raw

    @property
    def raw(self) -> RawImage | None:
        return self._raw

    @property
    def has_denoised_base(self) -> bool:
        return self._denoised_base is not None

    def edit_state(self) -> EditState:
        """The current adjustments, bundled for persistence in the catalog."""
        return EditState(
            tone=self.tone,
            lens=self.lens,
            denoise_enabled=self.denoise_enabled,
            denoise_amount=self._denoise_amount,
        )

    def apply_edit_state(self, state: EditState) -> None:
        """Restore a photo's saved adjustments.

        A photo saved with denoise on gets its result back from the cache. If that has
        been cleared, it shows un-denoised until the GPU pass is run for it again.
        """
        self.tone = state.tone
        self.lens = state.lens
        self.denoise_enabled = state.denoise_enabled
        self.denoise_amount = state.denoise_amount
        if self.denoise_enabled:
            self.restore_denoise()

    def restore_denoise(self) -> bool:
        """Make sure a denoised base is loaded, from the cache if need be. Returns
        False when there is none and the model has to be run."""
        if self.has_denoised_base:
            return True
        if self._raw is None or self._path is None or self._denoise_cache is None:
            return False
        stored = self._denoise_cache.get(self._path)
        if stored is None or stored.shape != self._raw.rgb.shape:
            return False
        self._denoised_base = apply_denoise_result(self._raw.rgb, stored)
        self._blended_base = None
        return True

    def run_denoise(self, denoiser: Denoiser, progress_cb=None) -> None:
        """Blocking (intended to run on a background thread). Denoises the neutral base
        rendering (no lens/tone applied) and caches the result as linear RGB.

        If a different file gets loaded while this is running (e.g. the worker thread
        is mid-run on a background QThread and the user opens a new RAW on the main
        thread), the stale result is discarded instead of being cached against the
        now-current file.
        """
        if self._raw is None:
            raise ValueError("No RAW file loaded")
        raw_at_start, path_at_start = self._raw, self._path
        original = raw_at_start.rgb
        denoised_srgb8 = denoiser.denoise(linear_to_srgb8(original), progress_cb=progress_cb)
        if self._denoise_cache is not None and path_at_start is not None:
            self._denoise_cache.put(path_at_start, denoised_srgb8)

        if self._raw is raw_at_start:
            self._denoised_base = apply_denoise_result(original, denoised_srgb8)
            self._blended_base = None
            self._invalidate_preview_source()

    def render(self) -> np.ndarray:
        """Full-resolution render, in linear RGB. Used for export."""
        if self._raw is None:
            raise ValueError("No RAW file loaded")
        img = apply_lens_correction(self._base_image(), self.lens)
        return apply_tone(img, self.tone, self._raw.scene_linear)

    def render_preview(self) -> np.ndarray:
        """Screen-resolution render as 8-bit sRGB, fast enough for live slider feedback."""
        self._sync_preview()
        return self.preview.render(self.lens, self.tone)

    def render_original(self) -> np.ndarray:
        """Preview of the photo with no adjustments: the "before" view."""
        self._sync_preview()
        return self.preview.render(LensSettings(), ToneSettings(engine=self.tone.engine))

    def render_detail(self, original: bool = False) -> np.ndarray | None:
        """Every pixel, as 8-bit sRGB, for judging focus and noise zoomed in. None
        without a GPU, where it would freeze the window for seconds."""
        self._sync_preview()
        if original:
            return self.preview.render_full(LensSettings(), ToneSettings(engine=self.tone.engine))
        return self.preview.render_full(self.lens, self.tone)

    def _sync_preview(self) -> None:
        if self._raw is None:
            raise ValueError("No RAW file loaded")
        base = self._base_image()
        # Compared by identity rather than a "was it denoised?" flag: the flag had to
        # be updated in lockstep from several places and silently went stale, leaving
        # the noisy proxy on the GPU after a denoise run finished.
        if not self.preview.has_image or self._preview_source is not base:
            self._preview_source = base
            self.preview.set_image(base, self._raw.scene_linear)

    def _base_image(self) -> np.ndarray:
        if not self._using_denoised_base():
            return self._raw.rgb
        if self._denoise_amount >= 1.0:
            return self._denoised_base
        if self._blended_base is None:
            # Cached, so the identity-based preview check stays stable and this
            # full-resolution op doesn't run per frame.
            self._blended_base = blend_denoised(self._raw.rgb, self._denoised_base, self._denoise_amount)
        return self._blended_base

    def _using_denoised_base(self) -> bool:
        return self.denoise_enabled and self._denoised_base is not None

    def _invalidate_preview_source(self) -> None:
        self._preview_source = None

    def _refresh_preview_source(self) -> None:
        """Re-seed the preview proxy — after a load, or when denoise is toggled."""
        if self._raw is None:
            self.preview.clear()
            self._preview_source = None
            return
        self._preview_source = self._base_image()
        self.preview.set_image(self._preview_source, self._raw.scene_linear)
