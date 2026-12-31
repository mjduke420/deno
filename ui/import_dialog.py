"""The panel that opens when a camera or memory card is connected."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.camera_import import CameraListing, CameraPhoto, CameraSource, ImportResult, ImportSettings, day_folder
from core.catalog import Catalog
from ui.camera_workers import CameraListWorker, ImportWorker
from ui.import_settings_dialog import ImportSettingsDialog, default_destination

_PHOTO_ROLE = Qt.ItemDataRole.UserRole
_CHECKED, _UNCHECKED = Qt.CheckState.Checked, Qt.CheckState.Unchecked


class ImportDialog(QDialog):
    imported = Signal(object, object)  # ImportResult, destination Path

    def __init__(self, catalog: Catalog, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Import from Camera")
        self.resize(620, 560)
        self._catalog = catalog
        self._source: CameraSource | None = None
        self._listing = CameraListing()
        self._known: set = set()
        self._list_worker: CameraListWorker | None = None
        self._import_worker: ImportWorker | None = None
        self._retired: list[CameraListWorker] = []
        self._settings = ImportSettings.load(catalog, default_destination())

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
        self.title_label = QLabel()
        self.title_label.setObjectName("dialogTitle")
        self.summary_label = QLabel()
        self.summary_label.setObjectName("dimmed")
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.title_label)
        layout.addWidget(self.summary_label)

        self.new_only = QCheckBox("Hide photos already on this computer")
        self.new_only.setChecked(True)
        self.new_only.toggled.connect(lambda *_: self._fill_tree())
        layout.addWidget(self.new_only)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(3)
        self.tree.setHeaderLabels(["Day", "Photos", "Size"])
        self.tree.setColumnWidth(0, 330)
        self.tree.itemChanged.connect(lambda *_: self._update_button())
        layout.addWidget(self.tree, 1)

        destination_row = QHBoxLayout()
        self.destination_label = QLabel()
        self.destination_label.setWordWrap(True)
        self.change_button = QPushButton("Import Settings…")
        self.change_button.clicked.connect(lambda *_: self.edit_settings())
        destination_row.addWidget(self.destination_label, 1)
        destination_row.addWidget(self.change_button)
        layout.addLayout(destination_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        buttons = QHBoxLayout()
        buttons.addStretch()
        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self._on_close_clicked)
        self.import_button = QPushButton("Import")
        self.import_button.setObjectName("primary")
        self.import_button.setDefault(True)
        self.import_button.clicked.connect(self.start_import)
        buttons.addWidget(self.close_button)
        buttons.addWidget(self.import_button)
        layout.addLayout(buttons)
        self._show_destination()
        self._update_button()

    # ---------- the camera ----------

    @property
    def source(self) -> CameraSource | None:
        return self._source

    def is_importing(self) -> bool:
        return self._import_worker is not None and self._import_worker.isRunning()

    def open_camera(self, source: CameraSource) -> None:
        """Show a camera and start reading what is on it."""
        self._source = source
        self.title_label.setText(source.name)
        self.status_label.setText("")
        self._read_camera()

    def camera_removed(self) -> None:
        self._stop_listing()
        self._source = None
        if self.is_importing():
            return  # the copy reports for itself what it could not read
        self._listing = CameraListing()
        self._fill_tree()
        self.summary_label.setText("Disconnected.")

    def _read_camera(self) -> None:
        self._stop_listing()
        self._listing = CameraListing()
        self._fill_tree()
        self.summary_label.setText("Reading the camera…")
        folders = list(dict.fromkeys([self._settings.destination, Path.home() / "RAW"]))
        worker = CameraListWorker(self._source, folders, self._catalog, self)
        worker.listed.connect(lambda listing, known, w=worker: self._on_listed(w, listing, known))
        worker.failed.connect(lambda message, w=worker: self._on_list_failed(w, message))
        self._list_worker = worker
        worker.start()

    def _stop_listing(self) -> None:
        self._retired = [worker for worker in self._retired if worker.isRunning()]
        if self._list_worker is not None:
            self._list_worker.cancel()
            if self._list_worker.isRunning():
                self._retired.append(self._list_worker)  # keep it alive until it notices
            self._list_worker = None

    def _on_listed(self, worker: CameraListWorker, listing: CameraListing, known: set) -> None:
        if worker is not self._list_worker:
            return  # for a camera or destination that is no longer on show
        self._listing, self._known = listing, known
        fresh = sum(photo.key not in known for photo in listing.photos)
        summary = f"{len(listing.photos)} RAW photos, {fresh} new."
        if listing.other_files:
            summary += f" {listing.other_files} JPEGs, videos and other files stay on the camera."
        self.summary_label.setText(summary)
        self._fill_tree()

    def _on_list_failed(self, worker: CameraListWorker, message: str) -> None:
        if worker is self._list_worker:
            self.summary_label.setText(f"Could not read the camera: {message}")

    # ---------- choosing ----------

    def _fill_tree(self) -> None:
        days = defaultdict(list)
        for photo in self._listing.photos:
            if photo.key not in self._known or not self.new_only.isChecked():
                days[photo.day].append(photo)
        self.tree.blockSignals(True)
        self.tree.clear()
        for day in sorted(days, reverse=True):
            photos = days[day]
            size = sum(photo.size for photo in photos)
            row = QTreeWidgetItem([str(day_folder(day, self._settings.layout)), str(len(photos)), _size(size)])
            row.setFlags(row.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsAutoTristate)
            self.tree.addTopLevelItem(row)
            for photo in photos:
                known = photo.key in self._known
                child = QTreeWidgetItem([photo.path.name, "already here" if known else "", _size(photo.size)])
                child.setFlags(child.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                child.setCheckState(0, _UNCHECKED if known else _CHECKED)
                child.setData(0, _PHOTO_ROLE, photo)
                row.addChild(child)
        self.tree.blockSignals(False)
        self._update_button()

    def chosen_photos(self) -> list[CameraPhoto]:
        rows = (self.tree.topLevelItem(index) for index in range(self.tree.topLevelItemCount()))
        children = (row.child(index) for row in rows for index in range(row.childCount()))
        chosen = [child.data(0, _PHOTO_ROLE) for child in children if child.checkState(0) == _CHECKED]
        return sorted(chosen, key=lambda photo: photo.modified)

    def _update_button(self) -> None:
        count = len(self.chosen_photos())
        self.import_button.setText(f"Import {count} photo{'' if count == 1 else 's'}" if count else "Import")
        self.import_button.setEnabled(count > 0 and not self.is_importing())

    def _show_destination(self) -> None:
        self.destination_label.setText(f"Copy to {self._settings.destination}, in dated folders")

    def edit_settings(self, parent: QWidget | None = None) -> None:
        if self.is_importing():
            return
        dialog = ImportSettingsDialog(self._settings, parent or self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.set_settings(dialog.settings())

    def import_settings(self) -> ImportSettings:
        return self._settings

    def set_settings(self, settings: ImportSettings) -> None:
        self._settings = settings
        settings.save(self._catalog)
        self._show_destination()
        if self._source is not None:
            self._read_camera()  # what counts as "already here" may differ

    # ---------- copying ----------

    def start_import(self) -> None:
        photos = self.chosen_photos()
        if not photos or self.is_importing():
            return
        worker = ImportWorker(photos, self._settings, self._catalog, self)
        worker.progress.connect(self._on_progress)
        worker.finished_ok.connect(self._on_finished)
        worker.failed.connect(self._on_failed)
        self._import_worker = worker
        self._set_busy(True)
        worker.start()

    def cancel_import(self) -> bool:
        """Stop copying. False if the camera is not letting go yet."""
        if self._import_worker is not None:
            self._import_worker.cancel()
            return self._import_worker.wait(15000)
        return True

    def _set_busy(self, busy: bool) -> None:
        for widget in (self.tree, self.change_button, self.new_only):
            widget.setEnabled(not busy)
        self.progress_bar.setVisible(busy)
        self.close_button.setText("Cancel" if busy else "Close")
        self.close_button.setEnabled(True)
        if busy:
            self.import_button.setEnabled(False)

    def _on_progress(self, fraction: float, name: str) -> None:
        self.progress_bar.setValue(round(fraction * 1000))
        self.status_label.setText(f"Copying {name}")

    def _on_finished(self, result: ImportResult) -> None:
        self._import_worker.wait()
        self._set_busy(False)
        self.status_label.setText(describe(result))
        self.imported.emit(result, self._settings.destination)
        if self._source is not None:
            self._read_camera()

    def _on_failed(self, message: str) -> None:
        self._import_worker.wait()
        self._set_busy(False)
        self._update_button()
        self.status_label.setText(f"Import failed: {message}")

    def _on_close_clicked(self) -> None:
        if self.is_importing():
            self._import_worker.cancel()
            self.close_button.setEnabled(False)
            self.status_label.setText("Stopping…")
        else:
            self.close()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.is_importing():
            self._on_close_clicked()
            event.ignore()
            return
        event.accept()

    def reject(self) -> None:  # the Escape key
        self._on_close_clicked()

    def shut_down(self) -> bool:
        """Stop every thread before the window goes away. False if one is still busy."""
        self._stop_listing()
        return self.cancel_import() and all(worker.wait(10000) for worker in self._retired)


def describe(result: ImportResult) -> str:
    count = len(result.imported)
    text = f"{'Stopped after' if result.cancelled else 'Copied and checked'} {count} photo{'' if count == 1 else 's'}."
    if result.already_there:
        text += f" {result.already_there} were already there."
    if result.failed:
        shown = "\n".join(result.failed[:5])
        more = f"\nand {len(result.failed) - 5} more" if len(result.failed) > 5 else ""
        text += f"\n{len(result.failed)} could not be copied and are still on the camera:\n{shown}{more}"
    return text


def _size(size: int) -> str:
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{size / 1e6:.0f} MB"
