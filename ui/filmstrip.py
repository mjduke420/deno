"""The strip of thumbnails under the photo in Develop."""
from __future__ import annotations

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtWidgets import QListView

from ui.library_view import LibraryView, PhotoGridModel

_THUMB_SIZE = 120
_OPEN_DELAY_MS = 180  # holding an arrow key should not decode every photo it passes


class Filmstrip(LibraryView):
    """The library grid as one row. Shares its model, so it shows the same photos with the
    same ratings, and the same culling keys work."""

    open_requested = Signal(object)  # Photo

    def __init__(self, model: PhotoGridModel, parent=None):
        super().__init__(model, thumb_size=_THUMB_SIZE, parent=parent)
        self.setFlow(QListView.Flow.LeftToRight)
        self.setWrapping(False)
        self.setSelectionMode(QListView.SelectionMode.SingleSelection)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setFixedHeight(self.gridSize().height() + 24)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(_OPEN_DELAY_MS)
        self._timer.timeout.connect(self._open_current)
        self._shown_id: int | None = None
        self.photo_selected.connect(lambda *_: self._timer.start())

    def show_photo(self, photo_id: int) -> None:
        """Mark the photo that is open, without asking for it to be opened again."""
        self._shown_id = photo_id
        row = self._model.row_for_photo_id(photo_id)
        if row is not None:
            index = self._model.index(row, 0)
            self.setCurrentIndex(index)
            self.scrollTo(index, QListView.ScrollHint.PositionAtCenter)
        self._timer.stop()

    def step(self, offset: int) -> None:
        photo = self._model.photo_at(self.currentIndex().row() + offset) if self.currentIndex().isValid() else None
        if photo is not None:
            self.setCurrentIndex(self._model.index(self.currentIndex().row() + offset, 0))

    def _open_current(self) -> None:
        photo = self.current_photo()
        if photo is not None and photo.id != self._shown_id:
            self.open_requested.emit(photo)

    def wheelEvent(self, event) -> None:
        bar = self.horizontalScrollBar()
        bar.setValue(bar.value() - (event.angleDelta().y() or event.angleDelta().x()))
        event.accept()
