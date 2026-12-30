"""Rows of labelled sliders bound to `LookSettings` fields, shared by the Develop panels."""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFormLayout, QHBoxLayout, QLabel, QWidget

from core.look_settings import LookSettings
from ui.panels.exposure_panel import ResettableSlider


@dataclass(frozen=True)
class SliderSpec:
    field: str
    label: str
    low: int = -100
    high: int = 100
    divisor: float = 1.0  # slider position / divisor = setting
    band: int | None = None  # which entry, for the fields that hold one value per colour


class LookSliders(QWidget):
    changed = Signal(dict)  # {LookSettings field: new value}

    def __init__(self, specs: list[SliderSpec], parent: QWidget | None = None):
        super().__init__(parent)
        self._look = LookSettings()
        self._rows: list[tuple[SliderSpec, ResettableSlider, QLabel]] = []
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(4)
        for spec in specs:
            slider = ResettableSlider(default_value=round(_value(self._look, spec) * spec.divisor))
            slider.setRange(spec.low, spec.high)
            number = QLabel()
            number.setFixedWidth(36)
            number.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.addWidget(slider)
            row_layout.addWidget(number)
            form.addRow(spec.label, row)
            self._rows.append((spec, slider, number))
            slider.valueChanged.connect(lambda position, row=(spec, number): self._on_moved(*row, position))
        self.set_look(self._look)

    def slider(self, field: str, band: int | None = None) -> ResettableSlider:
        return next(slider for spec, slider, _ in self._rows if (spec.field, spec.band) == (field, band))

    def set_look(self, look: LookSettings) -> None:
        """Show a photo's settings without reporting them back as an edit."""
        self._look = look
        for spec, slider, number in self._rows:
            value = _value(look, spec)
            slider.blockSignals(True)
            slider.setValue(round(value * spec.divisor))
            slider.blockSignals(False)
            number.setText(_text(spec, value))

    def _on_moved(self, spec: SliderSpec, number: QLabel, position: int) -> None:
        value = position / spec.divisor
        number.setText(_text(spec, value))
        if spec.band is None:
            self.changed.emit({spec.field: value})
            return
        bands = list(getattr(self._look, spec.field))
        bands[spec.band] = value
        self.changed.emit({spec.field: tuple(bands)})


def _value(look: LookSettings, spec: SliderSpec) -> float:
    value = getattr(look, spec.field)
    return value if spec.band is None else value[spec.band]


def _text(spec: SliderSpec, value: float) -> str:
    if spec.divisor != 1.0:
        return f"{value:.1f}"
    return f"{value:+.0f}" if spec.low < 0 else f"{value:.0f}"
