"""Background threads for the camera: noticing it, listing it, copying from it.

A camera over USB answers slowly, and stops answering at all when its cable is pulled, so
nothing here may run on the UI thread.
"""
from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from core.camera_import import (
    CameraPhoto,
    CameraSource,
    ImportCancelled,
    ImportResult,
    ImportSettings,
    catalog_imported,
    files_already_in,
    files_in_catalog,
    find_cameras,
    import_photos,
    list_camera,
    mount_waiting_cameras,
)
from core.catalog import Catalog

_POLL_SECONDS = 2.0
_POLLS_PER_MOUNT_CHECK = 4  # asking the desktop costs more than looking at a folder


class CameraWatcher(QThread):
    """Reports whenever the set of connected cameras and cards changes."""

    cameras_changed = Signal(list)  # list[CameraSource]

    def __init__(self, parent=None):
        super().__init__(parent)
        self._stopping = threading.Event()

    def stop(self) -> None:
        self._stopping.set()

    def run(self) -> None:
        known: list[CameraSource] = []
        polls = 0
        while not self._stopping.is_set():
            if polls % _POLLS_PER_MOUNT_CHECK == 0:
                mount_waiting_cameras()
            polls += 1
            cameras = find_cameras()
            if cameras != known:
                known = cameras
                self.cameras_changed.emit(cameras)
            self._stopping.wait(_POLL_SECONDS)


class CameraListWorker(QThread):
    """Lists a camera's RAW files and works out which are already in the library."""

    listed = Signal(object, object)  # CameraListing, set[FileKey] already on this computer
    failed = Signal(str)

    def __init__(self, source: CameraSource, folders: list[Path], catalog: Catalog, parent=None):
        super().__init__(parent)
        self._source, self._folders, self._catalog = source, folders, catalog
        self._cancelled = threading.Event()

    def cancel(self) -> None:
        self._cancelled.set()

    def run(self) -> None:
        try:
            listing = list_camera(self._source, self._cancelled.is_set)
            known = files_in_catalog(self._catalog)
            for folder in self._folders:
                known |= files_already_in(folder)
        except ImportCancelled:
            return
        except Exception as exc:
            self.failed.emit(str(exc))
            return
        self.listed.emit(listing, known)


class ImportWorker(QThread):
    progress = Signal(float, str)  # 0..1, current file
    finished_ok = Signal(object)  # ImportResult
    failed = Signal(str)

    def __init__(self, photos: list[CameraPhoto], settings: ImportSettings, catalog: Catalog, parent=None):
        super().__init__(parent)
        self._photos, self._settings, self._catalog = photos, settings, catalog
        self._cancelled = threading.Event()

    def cancel(self) -> None:
        self._cancelled.set()

    def run(self) -> None:
        try:
            result: ImportResult = import_photos(
                self._photos,
                self._settings.destination,
                progress_cb=lambda done, total, name: self.progress.emit(done / max(total, 1), name),
                should_cancel=self._cancelled.is_set,
                layout=self._settings.layout,
            )
            if result.imported:
                catalog_imported(self._catalog, result.imported, self._settings.destination)
        except Exception as exc:
            self.failed.emit(str(exc))
            return
        self.finished_ok.emit(result)
