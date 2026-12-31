"""Pannable, zoomable canvas for displaying a decoded image."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QImage, QPixmap, QTransform
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView


class ImageView(QGraphicsView):
    zoom_changed = Signal()
    resized = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item = QGraphicsPixmapItem()
        self._scene.addItem(self._pixmap_item)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self._pixmap_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._has_image = False
        # While the photo is simply "fitted" it should keep filling the window as the
        # window changes size. Once the user zooms, their zoom is theirs to keep.
        self._user_zoomed = False

    def set_image(self, qimage: QImage, full_size: QSize | None = None) -> None:
        """Show an image. `full_size` is the size of the photo it stands in for, so a
        proxy and the real pixels can be swapped without the view moving."""
        pixmap = QPixmap.fromImage(qimage)
        first_image = not self._has_image
        full_size = full_size or qimage.size()
        self._pixmap_item.setPixmap(pixmap)
        self._pixmap_item.setTransform(
            QTransform.fromScale(full_size.width() / pixmap.width(), full_size.height() / pixmap.height())
        )
        self._scene.setSceneRect(0, 0, full_size.width(), full_size.height())
        if first_image or not self._user_zoomed:
            self.fit_to_window()
            self._has_image = True

    def fit_to_window(self) -> None:
        if not self._pixmap_item.pixmap().isNull():
            self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)
            self._user_zoomed = False

    def zoom_to_actual_size(self) -> None:
        """One photo pixel per screen pixel, keeping the point under the cursor."""
        target = 1.0 / self.devicePixelRatioF()
        factor = target / self.transform().m11()
        self.scale(factor, factor)
        self._user_zoomed = True
        self.zoom_changed.emit()

    def fitted_long_edge(self, photo: QSize) -> int:
        """How many screen pixels the photo's long edge covers when fitted to the window."""
        if photo.isEmpty():
            return 0
        view = self.viewport().size()
        scale = min(view.width() / photo.width(), view.height() / photo.height())
        return round(max(photo.width(), photo.height()) * scale * self.devicePixelRatioF())

    def pixmap_size(self) -> QSize:
        return self._pixmap_item.pixmap().size()

    def needs_detail(self) -> bool:
        """Whether the image on show is being enlarged while the photo has more pixels."""
        enlargement = self._pixmap_item.transform().m11()
        on_screen = enlargement * self.transform().m11() * self.devicePixelRatioF()
        return enlargement > 1.0 and on_screen > 1.01

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._has_image and not self._user_zoomed:
            self.fit_to_window()
        self.resized.emit()

    def wheelEvent(self, event) -> None:
        zoom_factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(zoom_factor, zoom_factor)
        self._user_zoomed = True
        self.zoom_changed.emit()

    def mouseDoubleClickEvent(self, event) -> None:
        """Double-click switches between fitting the window and 100%."""
        if self._user_zoomed:
            self.fit_to_window()
        elif self._has_image:
            self.zoom_to_actual_size()
        event.accept()
