"""Tone Curve panel: a curve to drag, per channel, and Lightroom's four region sliders."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from core.develop_engine import curve_samples
from core.look_settings import CURVE_CHANNELS, LINEAR_CURVE, Curve, LookSettings
from ui.collapsible_panel import CollapsiblePanel
from ui.panels.look_sliders import LookSliders, SliderSpec

_COLOURS = {
    "master": QColor(225, 225, 225),
    "red": QColor(235, 90, 90),
    "green": QColor(100, 210, 120),
    "blue": QColor(100, 155, 245),
}
_GRAB_DISTANCE = 12.0
_CLOSEST_POINTS = 4.0  # 0..255 units between neighbouring points


class CurveEditor(QWidget):
    """Click the curve to add a point, drag to move it, double-click it to remove it."""

    curve_changed = Signal(object)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._points = list(LINEAR_CURVE)
        self._colour = _COLOURS["master"]
        self._held: int | None = None
        self.setFixedHeight(200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setToolTip("Click to add a point, drag to move it, double-click a point to remove it.")

    def set_curve(self, points: Curve, channel: str) -> None:
        self._points, self._colour, self._held = list(points), _COLOURS[channel], None
        self.update()

    def curve(self) -> Curve:
        return tuple(self._points)

    def _area(self) -> QRectF:
        return QRectF(self.rect()).adjusted(5, 5, -5, -5)

    def to_widget(self, point: tuple[float, float]) -> QPointF:
        area = self._area()
        return QPointF(area.left() + point[0] / 255 * area.width(), area.bottom() - point[1] / 255 * area.height())

    def _to_curve(self, position: QPointF) -> tuple[float, float]:
        area = self._area()
        x = (position.x() - area.left()) / area.width() * 255
        y = (area.bottom() - position.y()) / area.height() * 255
        return min(255.0, max(0.0, x)), min(255.0, max(0.0, y))

    def _point_at(self, position: QPointF) -> int | None:
        gaps = [(self.to_widget(point) - position).manhattanLength() for point in self._points]
        nearest = min(range(len(gaps)), key=gaps.__getitem__)
        return nearest if gaps[nearest] <= _GRAB_DISTANCE else None

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self._held = self._point_at(event.position())
        if self._held is None:
            x, y = self._to_curve(event.position())
            if any(abs(x - other) < _CLOSEST_POINTS for other, _ in self._points):
                return
            self._points = sorted([*self._points, (x, y)])
            self._held = self._points.index((x, y))
            self._report()

    def mouseMoveEvent(self, event) -> None:
        if self._held is None:
            return
        x, y = self._to_curve(event.position())
        if self._held > 0:
            x = max(x, self._points[self._held - 1][0] + _CLOSEST_POINTS)
        if self._held < len(self._points) - 1:
            x = min(x, self._points[self._held + 1][0] - _CLOSEST_POINTS)
        self._points[self._held] = (min(255.0, max(0.0, x)), y)
        self._report()

    def mouseReleaseEvent(self, event) -> None:
        self._held = None

    def mouseDoubleClickEvent(self, event) -> None:
        index = self._point_at(event.position())
        if index is not None and 0 < index < len(self._points) - 1:
            del self._points[index]
            self._report()
        self._held = None

    def _report(self) -> None:
        self.update()
        self.curve_changed.emit(self.curve())

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(24, 24, 24))
        area = self._area()
        painter.setPen(QPen(QColor(52, 52, 52), 1))
        for step in range(5):
            x, y = area.left() + area.width() * step / 4, area.top() + area.height() * step / 4
            painter.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()))
            painter.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
        painter.drawLine(area.bottomLeft(), area.topRight())

        values = curve_samples(tuple(self._points), 128)
        path = QPainterPath(self.to_widget((0.0, values[0] * 255)))
        for index, value in enumerate(values):
            path.lineTo(self.to_widget((index / 127 * 255, value * 255)))
        painter.setPen(QPen(self._colour, 1.6))
        painter.drawPath(path)
        painter.setBrush(self._colour)
        for point in self._points:
            painter.drawEllipse(self.to_widget(point), 3.5, 3.5)


class CurvePanel(QWidget):
    changed = Signal(dict)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._look = LookSettings()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.panel = CollapsiblePanel("Tone Curve", self)
        body = self.panel.content_layout()

        top = QWidget()
        top_layout = QHBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        self.channel_combo = QComboBox()
        for name in CURVE_CHANNELS:
            self.channel_combo.addItem("RGB" if name == "master" else name.capitalize(), name)
        self.channel_combo.currentIndexChanged.connect(lambda *_: self._show_channel())
        reset = QPushButton("Reset")
        reset.clicked.connect(self._reset_channel)
        top_layout.addWidget(self.channel_combo, 1)
        top_layout.addWidget(reset)
        body.addWidget(top)

        self.editor = CurveEditor()
        self.editor.curve_changed.connect(lambda curve: self.changed.emit({self._field(): curve}))
        body.addWidget(self.editor)
        self.regions = LookSliders(
            [
                SliderSpec("curve_highlights", "Highlights"),
                SliderSpec("curve_lights", "Lights"),
                SliderSpec("curve_darks", "Darks"),
                SliderSpec("curve_shadows", "Shadows"),
            ]
        )
        self.regions.changed.connect(self.changed)
        body.addWidget(self.regions)
        layout.addWidget(self.panel)

    def set_look(self, look: LookSettings) -> None:
        self._look = look
        self.regions.set_look(look)
        if self.editor.curve() != getattr(look, self._field()):
            self._show_channel()

    def _field(self) -> str:
        return f"curve_{self.channel_combo.currentData()}"

    def _show_channel(self) -> None:
        self.editor.set_curve(getattr(self._look, self._field()), self.channel_combo.currentData())

    def _reset_channel(self) -> None:
        self.editor.set_curve(LINEAR_CURVE, self.channel_combo.currentData())
        self.changed.emit({self._field(): LINEAR_CURVE})
