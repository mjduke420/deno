"""Develop's colour and detail panels: Color Mixer, Color Grading, Detail, Calibration."""
from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QConicalGradient, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import QButtonGroup, QHBoxLayout, QLabel, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from core.look_settings import HSL_BANDS, LookSettings
from ui.collapsible_panel import CollapsiblePanel
from ui.panels.look_sliders import LookSliders, SliderSpec


class LookPanel(QWidget):
    """A titled panel made of sliders, plus whatever a subclass adds."""

    changed = Signal(dict)

    def __init__(self, title: str, expanded: bool = True, parent: QWidget | None = None):
        super().__init__(parent)
        self._parts: list = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.panel = CollapsiblePanel(title, self, expanded=expanded)
        self.body = self.panel.content_layout()
        layout.addWidget(self.panel)

    def add_sliders(self, specs: list[SliderSpec], heading: str | None = None) -> LookSliders:
        if heading:
            label = QLabel(heading)
            label.setObjectName("sectionHeading")
            self.body.addWidget(label)
        sliders = self.register(LookSliders(specs))
        self.body.addWidget(sliders)
        return sliders

    def register(self, part):
        part.changed.connect(self.changed)
        self._parts.append(part)
        return part

    def set_look(self, look: LookSettings) -> None:
        for part in self._parts:
            part.set_look(look)


class _Pages(QWidget):
    """A row of small tabs over a stack of widgets."""

    def __init__(self, pages: list[tuple[str, QWidget]], parent: QWidget | None = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.setSpacing(0)
        layout.addLayout(row)
        self.stack = QStackedWidget()
        layout.addWidget(self.stack)
        self.buttons = QButtonGroup(self)
        for index, (name, page) in enumerate(pages):
            button = QPushButton(name)
            button.setObjectName("panelTab")
            button.setCheckable(True)
            self.buttons.addButton(button, index)
            row.addWidget(button)
            self.stack.addWidget(page)
        self.buttons.idClicked.connect(self.stack.setCurrentIndex)
        self.buttons.button(0).setChecked(True)


class MixerPanel(LookPanel):
    def __init__(self, parent: QWidget | None = None):
        super().__init__("Color Mixer", parent=parent)
        self.sliders: dict[str, LookSliders] = {}
        pages = []
        for field in ("hue", "saturation", "luminance"):
            specs = [SliderSpec(field, name.capitalize(), band=band) for band, name in enumerate(HSL_BANDS)]
            self.sliders[field] = self.register(LookSliders(specs))
            pages.append((field.capitalize(), self.sliders[field]))
        self.body.addWidget(_Pages(pages))


class ColourWheel(QWidget):
    """Pick a hue (direction) and a saturation (distance). Double-click to clear."""

    changed = Signal(dict)

    def __init__(self, zone: str, parent: QWidget | None = None):
        super().__init__(parent)
        self._zone, self._hue, self._sat = zone, 0.0, 0.0
        self.setFixedHeight(150)
        self.setToolTip("Drag from the centre: direction is the hue, distance the strength.\nDouble-click to clear.")

    def set_look(self, look: LookSettings) -> None:
        self._hue = getattr(look, f"{self._zone}_hue")
        self._sat = getattr(look, f"{self._zone}_sat")
        self.update()

    def _circle(self) -> tuple[QPointF, float]:
        area = QRectF(self.rect())
        return area.center(), min(area.width(), area.height()) / 2 - 6

    def mousePressEvent(self, event) -> None:
        self._pick(event.position())

    def mouseMoveEvent(self, event) -> None:
        self._pick(event.position())

    def mouseDoubleClickEvent(self, event) -> None:
        self._report(self._hue, 0.0)

    def _pick(self, position: QPointF) -> None:
        centre, radius = self._circle()
        x, y = position.x() - centre.x(), centre.y() - position.y()
        # Squared, so the gentle tints people actually use get most of the wheel.
        self._report(
            round(math.degrees(math.atan2(y, x)) % 360), round(100 * min(1.0, math.hypot(x, y) / radius) ** 2)
        )

    def _report(self, hue: float, sat: float) -> None:
        self._hue, self._sat = float(hue), float(sat)
        self.update()
        self.changed.emit({f"{self._zone}_hue": self._hue, f"{self._zone}_sat": self._sat})

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        centre, radius = self._circle()
        colours = QConicalGradient(centre, 0)
        for step in range(13):
            colours.setColorAt(step / 12, QColor.fromHsvF((step / 12) % 1.0, 0.75, 0.8))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(colours)
        painter.drawEllipse(centre, radius, radius)
        fade = QRadialGradient(centre, radius)
        fade.setColorAt(0.0, QColor(110, 110, 110, 255))
        fade.setColorAt(1.0, QColor(110, 110, 110, 0))
        painter.setBrush(fade)
        painter.drawEllipse(centre, radius, radius)
        reach, angle = radius * math.sqrt(self._sat / 100), math.radians(self._hue)
        spot = centre + QPointF(math.cos(angle) * reach, -math.sin(angle) * reach)
        painter.setPen(QPen(QColor(255, 255, 255), 2))
        painter.setBrush(QColor.fromHsvF((self._hue % 360) / 360, min(1.0, self._sat / 60), 0.85))
        painter.drawEllipse(spot, 5, 5)
        painter.setPen(QColor(200, 200, 200))
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom,
                         f"H {self._hue:.0f}\nS {self._sat:.0f}")  # fmt: skip


class GradingPanel(LookPanel):
    def __init__(self, parent: QWidget | None = None):
        super().__init__("Color Grading", expanded=False, parent=parent)
        self.wheels: dict[str, ColourWheel] = {}
        pages = []
        names = {"shadow": "Shadows", "midtone": "Mids", "highlight": "Highs", "global": "Global"}
        for zone, name in names.items():
            page = QWidget()
            page_layout = QVBoxLayout(page)
            page_layout.setContentsMargins(0, 4, 0, 0)
            self.wheels[zone] = self.register(ColourWheel(zone))
            page_layout.addWidget(self.wheels[zone])
            page_layout.addWidget(self.register(LookSliders([SliderSpec(f"{zone}_lum", "Luminance")])))
            pages.append((name, page))
        self.body.addWidget(_Pages(pages))
        self.add_sliders([SliderSpec("grade_blending", "Blending", 0, 100), SliderSpec("grade_balance", "Balance")])


class DetailPanel(LookPanel):
    def __init__(self, parent: QWidget | None = None):
        super().__init__("Detail", expanded=False, parent=parent)
        self.sharpening = self.add_sliders(
            [
                SliderSpec("sharpen_amount", "Amount", 0, 150),
                SliderSpec("sharpen_radius", "Radius", 5, 30, divisor=10.0),
                SliderSpec("sharpen_detail", "Detail", 0, 100),
                SliderSpec("sharpen_masking", "Masking", 0, 100),
            ],
            "Sharpening",
        )
        self.noise = self.add_sliders([SliderSpec("color_noise", "Color", 0, 100)], "Noise Reduction")


class CalibrationPanel(LookPanel):
    def __init__(self, parent: QWidget | None = None):
        super().__init__("Calibration", expanded=False, parent=parent)
        self.add_sliders([SliderSpec("shadow_tint", "Shadow Tint")])
        for name in ("red", "green", "blue"):
            self.add_sliders(
                [SliderSpec(f"{name}_hue", "Hue"), SliderSpec(f"{name}_sat", "Saturation")], f"{name.capitalize()} Primary"
            )
