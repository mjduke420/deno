"""Orchestrates the RAW-decode -> (denoise) -> lens-correction -> tone -> display pipeline.

Expensive stages (RAW decode, AI denoise) are cached separately from the cheap,
live-adjustable ones (lens correction, tone), so dragging a slider never re-triggers
GPU work — only loading a new file or (re-)running denoise does.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from core.denoise import apply_denoise_result, blend_denoised, encode_for_denoise
from core.denoise_cache import DenoiseCache
from core.edit_state import DEFAULT_DENOISE_AMOUNT, EditState
from core.lens_correction import LensSettings
from core.look_settings import LookSettings
from core.preview_renderer import PreviewRenderer
from core.raw_loader import RawImage
from core.rendering import correct_for_lens, decode_for, redecode_for, render_finished
from core.tone_pipeline import ENGINE_CURRENT, ToneSettings


class Denoiser(Protocol):
    def denoise(self, rgb: np.ndarray, progress_cb: object = None) -> np.ndarray: ...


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
        self.look = LookSettings()
        self.denoise_enabled = False
        self._denoise_amount = DEFAULT_DENOISE_AMOUNT
        self._blended_base: np.ndarray | None = None  # denoised, blended at the current amount
        # Lens-corrected copies of the bases above: {which: (source, corrected)}
        self._straightened: dict[str, tuple[np.ndarray, np.ndarray]] = {}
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

    def load(self, path: str, engine: int = ENGINE_CURRENT) -> RawImage:
        """Decode a photo. `engine` is the one its edits use, which saves decoding twice."""
        self._raw = decode_for(path, engine)
        self.tone = ToneSettings(engine=engine)
        self.look = LookSettings()
        self.lens = LensSettings()
        self._straightened.clear()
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
            look=self.look,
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
        self.look = state.look
        self.denoise_enabled = state.denoise_enabled
        self.denoise_amount = state.denoise_amount
        if self.denoise_enabled:
            self.restore_denoise()

    def restore_denoise(self) -> bool:
        """Make sure a denoised base is loaded, from the cache if need be. Returns
        False when there is none and the model has to be run."""
        self._match_engine()
        if self.has_denoised_base:
            return True
        if self._raw is None or self._path is None or self._denoise_cache is None:
            return False
        stored = self._denoise_cache.get(self._path, self._raw.wide_gamut)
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
        self._match_engine()
        raw_at_start, path_at_start = self._raw, self._path
        original = raw_at_start.rgb
        denoised = denoiser.denoise(encode_for_denoise(original), progress_cb=progress_cb)
        if self._denoise_cache is not None and path_at_start is not None:
            self._denoise_cache.put(path_at_start, denoised, raw_at_start.wide_gamut)

        if self._raw is raw_at_start:
            self._denoised_base = apply_denoise_result(original, denoised)
            self._blended_base = None
            self._invalidate_preview_source()

    def render(self) -> np.ndarray:
        """Full-resolution render, in 8-bit sRGB. Used for export."""
        if self._raw is None:
            raise ValueError("No RAW file loaded")
        self._match_engine()
        return render_finished(self._base_image(), self._raw, self.lens, self.tone, self.look)

    def set_preview_size(self, long_edge: int) -> bool:
        """Render previews with at least as many pixels as the screen will show. Returns
        True if that changed anything."""
        return self.preview.set_max_dimension(long_edge)

    def render_preview(self) -> np.ndarray:
        """Screen-resolution render as 8-bit sRGB, fast enough for live slider feedback."""
        self._sync_preview()
        return self.preview.render(self.lens, self.tone, self.look)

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
        return self.preview.render_full(self.lens, self.tone, self.look)

    def _sync_preview(self) -> None:
        if self._raw is None:
            raise ValueError("No RAW file loaded")
        self._match_engine()
        base = self._base_image()
        # Compared by identity rather than a "was it denoised?" flag: the flag had to
        # be updated in lockstep from several places and silently went stale, leaving
        # the noisy proxy on the GPU after a denoise run finished.
        if not self.preview.has_image or self._preview_source is not base:
            self._preview_source = base
            self.preview.set_image(base, self._raw.scene_linear, self._raw.wide_gamut)

    def _base_image(self) -> np.ndarray:
        original = self._straighten("original", self._raw.rgb)
        if not self._using_denoised_base():
            return original
        denoised = self._straighten("denoised", self._denoised_base)
        if self._denoise_amount >= 1.0:
            return denoised
        if self._blended_base is None:
            # Cached, so the identity-based preview check stays stable and this
            # full-resolution op doesn't run per frame.
            self._blended_base = blend_denoised(original, denoised, self._denoise_amount)
        return self._blended_base

    def _straighten(self, which: str, source: np.ndarray) -> np.ndarray:
        """Lens-correct a full-size base once, not on every slider move."""
        if not self.lens.use_profile:
            if self._straightened:
                self._straightened.clear()
                self._blended_base = None
            return source
        held = self._straightened.get(which)
        if held is None or held[0] is not source:
            held = (source, correct_for_lens(source, self._raw, self.lens))
            self._straightened[which] = held
            self._blended_base = None
        return held[1]

    def _match_engine(self) -> None:
        """Decode again if the photo was moved to an engine that needs other pixels."""
        if self._raw is None:
            return
        suited = redecode_for(self._raw, self._path, self.tone.engine)
        if suited is self._raw:
            return
        self._raw = suited
        self._denoised_base = self._blended_base = None
        self._straightened.clear()
        self._invalidate_preview_source()
        if self.denoise_enabled:
            self.restore_denoise()

    def _using_denoised_base(self) -> bool:
        return self.denoise_enabled and self._denoised_base is not None

    def _invalidate_preview_source(self) -> None:
        self._preview_source = None

    def _refresh_preview_source(self) -> None:
        """Forget the previous photo's preview after a load."""
        # The next render uploads it, once it is known whether the photo needs denoise too.
        self.preview.clear()
        self._preview_source = None
