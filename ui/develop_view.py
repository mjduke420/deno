"""Develop module: the single-photo editor (denoise, exposure, lens, export).

Owns its own `Pipeline` and adjustment panels so the Library module doesn't have to
know anything about rendering.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import (
    QFileDialog,
    QMessageBox,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from core.denoise import NafnetDenoiser
from core.denoise_cache import DenoiseCache
from core.display import to_qimage
from core.edit_state import EditState
from core.exporter import export_jpeg
from core.lens_correction import LensSettings
from core.lens_profile import has_profile
from core.pipeline import Pipeline
from core.raw_loader import RawImage
from core.tone_pipeline import ENGINE_CURRENT, ToneSettings
from ui.histogram import HistogramWidget
from ui.image_view import ImageView
from ui.panels.color_panels import CalibrationPanel, DetailPanel, GradingPanel, MixerPanel
from ui.panels.curve_panel import CurvePanel
from ui.panels.denoise_panel import DenoisePanel
from ui.panels.export_panel import ExportPanel
from ui.panels.exposure_panel import ExposurePanel
from ui.panels.lens_panel import LensPanel
from ui.panels.preset_panel import PresetPanel
from ui.workers import DenoiseWorker

JPEG_FILE_FILTER = "JPEG (*.jpg *.jpeg)"
_PANEL_WIDTH = 300
_HISTORY_DELAY_MS = 400  # one drag of a slider is one step to undo
_HISTORY_LIMIT = 200
_HISTOGRAM_LONG_EDGE = 1600
_DETAIL_DELAY_MS = 150  # let a slider or zoom settle before rendering every pixel


def format_shooting_info(path: str, raw_image: RawImage) -> str:
    # Any of these EXIF fields can be missing (manual/adapted lenses, bodies that
    # don't report a field), so each is formatted defensively.
    iso = f"ISO {raw_image.iso:.0f}" if raw_image.iso is not None else "ISO —"
    focal = f"{raw_image.focal_length_mm:.0f}mm" if raw_image.focal_length_mm is not None else "—mm"
    aperture = f"f/{raw_image.aperture:.1f}" if raw_image.aperture is not None else "f/—"
    lens = raw_image.lens_model or "Unknown lens"
    return f"{Path(path).name} — {iso}, {lens}, {focal}, {aperture}"


class DevelopView(QWidget):
    edits_changed = Signal()  # any adjustment changed; the window persists them
    status_message = Signal(str)

    def __init__(self, parent: QWidget | None = None, denoise_cache: DenoiseCache | None = None):
        super().__init__(parent)

        self.pipeline = Pipeline(denoise_cache=denoise_cache)
        self._denoiser: NafnetDenoiser | None = None
        self._denoise_worker: DenoiseWorker | None = None
        self._denoising_path: str | None = None
        self._original_qimage: QImage | None = None
        self._current_qimage: QImage | None = None
        self._current_path: str | None = None
        self.showing_before = False
        self._history: list[EditState] = []
        self._history_position = -1

        self.image_view = ImageView(self)
        self._detail_timer = QTimer(self)
        self._detail_timer.setSingleShot(True)
        self._detail_timer.setInterval(_DETAIL_DELAY_MS)
        self._detail_timer.timeout.connect(self._render_detail)
        self.image_view.zoom_changed.connect(self._request_detail)
        # Fires once the waiting input has been handled, so moves that arrive faster than
        # frames are merged into one render instead of trailing behind the mouse.
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self._refresh_view)
        self.image_view.resized.connect(self._on_view_resized)
        self._history_timer = QTimer(self)
        self._history_timer.setSingleShot(True)
        self._history_timer.setInterval(_HISTORY_DELAY_MS)
        self._history_timer.timeout.connect(self._record_history)
        self.edits_changed.connect(self._history_timer.start)
        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(_DETAIL_DELAY_MS)
        self._resize_timer.timeout.connect(self._rerender_at_new_size)
        self.histogram = HistogramWidget(self)
        self.exposure_panel = ExposurePanel(self)
        self.curve_panel = CurvePanel(self)
        self.mixer_panel = MixerPanel(self)
        self.grading_panel = GradingPanel(self)
        self.detail_panel = DetailPanel(self)
        self.calibration_panel = CalibrationPanel(self)
        self.look_panels = (
            self.curve_panel, self.mixer_panel, self.grading_panel, self.detail_panel, self.calibration_panel,
        )  # fmt: skip
        self.lens_panel = LensPanel(self)
        self.denoise_panel = DenoisePanel(self)
        self.export_panel = ExportPanel(self)
        self.preset_panel = PresetPanel(self)

        self.exposure_panel.settings_changed.connect(self._on_tone_settings_changed)
        for panel in self.look_panels:
            panel.changed.connect(self._on_look_changed)
        self.lens_panel.settings_changed.connect(self._on_lens_settings_changed)
        self.denoise_panel.enabled_toggled.connect(self._on_denoise_toggled)
        self.denoise_panel.amount_changed.connect(self._on_denoise_amount_changed)
        self.export_panel.export_requested.connect(self._on_export_requested)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.addWidget(self.image_view)
        splitter.addWidget(self._build_panel_column())
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)

    def _build_panel_column(self) -> QScrollArea:
        column = QWidget()
        column_layout = QVBoxLayout(column)
        # Histogram sits at the top of the column, above the tone controls it describes.
        column_layout.addWidget(self.histogram)
        column_layout.addWidget(self.preset_panel)
        column_layout.addWidget(self.exposure_panel)
        column_layout.addWidget(self.curve_panel)
        column_layout.addWidget(self.mixer_panel)
        column_layout.addWidget(self.grading_panel)
        column_layout.addWidget(self.detail_panel)
        column_layout.addWidget(self.denoise_panel)
        column_layout.addWidget(self.lens_panel)
        column_layout.addWidget(self.calibration_panel)
        column_layout.addWidget(self.export_panel)
        column_layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidget(column)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(_PANEL_WIDTH)
        scroll.setMaximumWidth(_PANEL_WIDTH + 80)
        return scroll

    # ---------- loading ----------

    @property
    def current_path(self) -> str | None:
        return self._current_path

    def has_photo(self) -> bool:
        return self.pipeline.raw is not None

    def load_photo(self, path: str, edits: EditState | None = None) -> bool:
        """Decode a photo and restore its saved adjustments. Returns False on failure."""
        edits = edits or EditState()
        self._history_timer.stop()
        try:
            raw_image = self.pipeline.load(path, edits.tone.engine)
        except Exception as exc:  # rawpy raises various LibRaw-specific errors
            QMessageBox.critical(self, "Failed to open photo", f"{Path(path).name}\n\n{exc}")
            return False

        self._current_path = path
        self.pipeline.apply_edit_state(edits)
        self.lens_panel.show_lens(raw_image.lens_model, has_profile(raw_image.lens_model))
        self._history, self._history_position = [self.pipeline.edit_state()], 0
        self._push_edits_into_panels(self.pipeline.edit_state())

        self.showing_before = False
        self._refresh_original()
        self._refresh_view()
        self.status_message.emit(format_shooting_info(path, raw_image))
        return True

    def edit_state(self) -> EditState:
        return self.pipeline.edit_state()

    def apply_edit_state(self, state: EditState) -> None:
        """Apply a preset to the photo currently open."""
        if self.pipeline.raw is None:
            return
        self.pipeline.apply_edit_state(state)
        self._push_edits_into_panels(state)
        self._refresh_original()
        self._refresh_view()
        self.edits_changed.emit()

    def _push_edits_into_panels(self, state: EditState) -> None:
        self.exposure_panel.set_settings(state.tone)
        for panel in self.look_panels:
            panel.set_look(state.look)
        self._enable_look_panels()
        self.lens_panel.set_settings(state.lens)
        denoised = self.pipeline.denoise_enabled and self.pipeline.has_denoised_base
        self.denoise_panel.set_checkbox_checked_silently(denoised)
        self.denoise_panel.set_amount_silently(state.denoise_amount)
        if not self.is_denoising():
            needs_rerun = state.denoise_enabled and not denoised
            self.denoise_panel.show_idle("Tick to run denoise again for this photo." if needs_rerun else "")

    # ---------- adjustments ----------

    def _on_tone_settings_changed(self, settings: ToneSettings) -> None:
        engine_changed = settings.engine != self.pipeline.tone.engine
        self.pipeline.tone = settings
        if engine_changed:
            self._enable_look_panels()
            self._refresh_original()
        self._refresh_timer.start()
        self.edits_changed.emit()

    def _on_look_changed(self, fields: dict) -> None:
        self.pipeline.look = replace(self.pipeline.look, **fields)
        for panel in self.look_panels:
            panel.set_look(self.pipeline.look)
        self._refresh_timer.start()
        self.edits_changed.emit()

    def _enable_look_panels(self) -> None:
        """Photos on an older engine can't use these until they are updated."""
        for panel in self.look_panels:
            panel.setEnabled(self.pipeline.tone.engine == ENGINE_CURRENT)

    def _on_lens_settings_changed(self, settings: LensSettings) -> None:
        profile_changed = settings.use_profile != self.pipeline.lens.use_profile
        self.pipeline.lens = settings
        if profile_changed:
            self._refresh_original()
        self._refresh_timer.start()
        self.edits_changed.emit()

    def _on_denoise_amount_changed(self, amount: float) -> None:
        self.pipeline.denoise_amount = amount
        if self.pipeline.has_denoised_base and self.pipeline.denoise_enabled:
            self._refresh_timer.start()
        self.edits_changed.emit()

    def set_showing_before(self, showing_before: bool) -> None:
        self.showing_before = showing_before
        self._apply_view_mode()

    # ---------- undo ----------

    def _record_history(self) -> None:
        self._history_timer.stop()
        state = self.edit_state()
        if not self._history or state == self._history[self._history_position]:
            return
        self._history = [*self._history[: self._history_position + 1], state][-_HISTORY_LIMIT:]
        self._history_position = len(self._history) - 1

    def undo(self) -> None:
        self._record_history()  # a change still being timed is the one to take back
        self._step_history(-1)

    def redo(self) -> None:
        self._step_history(1)

    def reset_edits(self) -> None:
        """Back to how the photo opened the first time. Undo brings the edits back."""
        if self.has_photo():
            self._record_history()
            self.apply_edit_state(EditState())

    def _step_history(self, step: int) -> None:
        position = self._history_position + step
        if not 0 <= position < len(self._history):
            return
        self._history_position = position
        self.apply_edit_state(self._history[position])

    # ---------- denoise ----------

    def is_denoising(self) -> bool:
        return self._denoise_worker is not None and self._denoise_worker.isRunning()

    def _on_denoise_toggled(self, checked: bool) -> None:
        if not checked:
            self.pipeline.denoise_enabled = False
            self._refresh_view()
            self.edits_changed.emit()
            return

        if self.pipeline.restore_denoise():
            self.pipeline.denoise_enabled = True
            self._refresh_view()
            self.edits_changed.emit()
            return

        self._start_denoise_worker()

    def _start_denoise_worker(self) -> None:
        self.denoise_panel.set_checkbox_enabled(False)
        self.denoise_panel.show_progress(0, 1)
        self._denoising_path = self._current_path

        self._denoise_worker = DenoiseWorker(self.pipeline, self._get_or_create_denoiser, self)
        self._denoise_worker.progress.connect(self.denoise_panel.show_progress)
        self._denoise_worker.finished_ok.connect(self._on_denoise_finished)
        self._denoise_worker.failed.connect(self._on_denoise_failed)
        self._denoise_worker.start()

    def _get_or_create_denoiser(self) -> NafnetDenoiser:
        if self._denoiser is None:
            self._denoiser = NafnetDenoiser()
        return self._denoiser

    def _on_denoise_finished(self) -> None:
        self.denoise_panel.set_checkbox_enabled(True)
        self.denoise_panel.show_idle("Denoise complete.")
        if self._denoising_path not in (None, self._current_path):
            return  # finished for a photo that is no longer open; its result is cached
        self.pipeline.denoise_enabled = self.pipeline.has_denoised_base
        self.denoise_panel.set_checkbox_checked_silently(self.pipeline.denoise_enabled)
        self._refresh_view()
        self.edits_changed.emit()

    def _on_denoise_failed(self, message: str) -> None:
        self.denoise_panel.set_checkbox_enabled(True)
        self.denoise_panel.set_checkbox_checked_silently(False)
        self.denoise_panel.show_idle("")
        # Drop the cached model so a retry starts from a clean CUDA context.
        self._denoiser = None
        QMessageBox.critical(self, "AI Denoise failed", message)

    # ---------- export ----------

    def _on_export_requested(self, quality: int) -> None:
        if self.pipeline.raw is None:
            QMessageBox.warning(self, "Nothing to export", "Open a photo first.")
            return

        suggested = str(Path(self._current_path).with_suffix(".jpg")) if self._current_path else ""
        path, _ = QFileDialog.getSaveFileName(self, "Export JPEG", suggested, JPEG_FILE_FILTER)
        if not path:
            return
        if not path.lower().endswith((".jpg", ".jpeg")):
            path += ".jpg"

        try:
            export_jpeg(self.pipeline.render(), path, quality, self._current_path)
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
            return

        self.status_message.emit(f"Exported to {path} (quality {quality})")

    # ---------- rendering ----------

    def _refresh_view(self) -> None:
        self._refresh_timer.stop()
        if self.pipeline.raw is None:
            return
        # As many pixels as the window shows, and no more. Export renders every pixel.
        self.pipeline.set_preview_size(self.image_view.fitted_long_edge(self._full_size()))
        preview = self.pipeline.render_preview()
        self._current_qimage = to_qimage(preview)
        # Histogram reflects the current render, so clipping warnings track the edits.
        # A sample of pixels gives the same picture as all of them, much sooner.
        step = max(1, max(preview.shape[:2]) // _HISTOGRAM_LONG_EDGE)
        self.histogram.set_image(preview[::step, ::step])
        self._apply_view_mode()

    def _refresh_original(self) -> None:
        # Preview resolution, so opening a photo doesn't pay for a full-resolution
        # pass just to have a "before" to toggle to.
        self.pipeline.set_preview_size(self.image_view.fitted_long_edge(self._full_size()))
        self._original_qimage = to_qimage(self.pipeline.render_original())

    def _on_view_resized(self) -> None:
        """Keep one rendered pixel per screen pixel when the window grows."""
        if self.pipeline.raw is not None:
            self._resize_timer.start()

    def _rerender_at_new_size(self) -> None:
        if self.pipeline.raw is None:
            return
        if self.pipeline.set_preview_size(self.image_view.fitted_long_edge(self._full_size())):
            self._refresh_original()
            self._refresh_view()

    def _apply_view_mode(self) -> None:
        qimage = self._original_qimage if self.showing_before else self._current_qimage
        if qimage is not None:
            self.image_view.set_image(qimage, self._full_size())
            self._request_detail()

    def _full_size(self) -> QSize:
        height, width = self.pipeline.raw.rgb.shape[:2]
        return QSize(width, height)

    def _request_detail(self) -> None:
        """Replace the proxy with real pixels once things settle, if zoomed in."""
        if self.pipeline.raw is not None and self.image_view.needs_detail():
            self._detail_timer.start()
        else:
            self._detail_timer.stop()

    def _render_detail(self) -> None:
        if self.pipeline.raw is None or not self.image_view.needs_detail():
            return
        detail = self.pipeline.render_detail(original=self.showing_before)
        if detail is not None:
            self.image_view.set_image(to_qimage(detail), self._full_size())
