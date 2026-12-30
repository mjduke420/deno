"""The import panel and its settings, with a folder standing in for the camera."""
from pathlib import Path

import pytest
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication, QDialogButtonBox

from core import camera_import
from core.camera_import import LAYOUT_DAY, LAYOUT_MONTH_DAY, CameraSource, ImportSettings
from core.catalog import Catalog
from core.scanner import PhotoMetadata
from ui.import_settings_dialog import ImportSettingsDialog
from ui.main_window import MainWindow


@pytest.fixture(scope="session")
def qt_app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def camera(tmp_path):
    folder = tmp_path / "card" / "DCIM" / "100CANON"
    folder.mkdir(parents=True)
    for number in range(3):
        (folder / f"IMG_{number}.CR3").write_bytes(b"photo %d" % number)
    return CameraSource("EOS_DIGITAL", tmp_path / "card")


@pytest.fixture
def window(qt_app, tmp_path, monkeypatch):
    monkeypatch.setattr(camera_import, "read_metadata", lambda path: PhotoMetadata(path.name, file_size=path.stat().st_size))
    win = MainWindow(catalog_dir=tmp_path / "catalog")
    ImportSettings(tmp_path / "out").save(win.catalog)
    yield win
    win.close()


def _wait(signal):
    loop = QEventLoop()
    signal.connect(lambda *_: loop.quit())
    QTimer.singleShot(5000, loop.quit)
    loop.exec()


def test_settings_are_remembered(tmp_path):
    with Catalog() as catalog:
        assert ImportSettings.load(catalog, Path("/d")) == ImportSettings(Path("/d"), LAYOUT_MONTH_DAY, True)
        chosen = ImportSettings(tmp_path / "Photos", LAYOUT_DAY, False)
        chosen.save(catalog)
        assert ImportSettings.load(catalog, Path("/d")) == chosen


def test_settings_dialog_refuses_a_folder_it_cannot_use(qt_app, tmp_path):
    dialog = ImportSettingsDialog(ImportSettings(tmp_path))
    save = dialog.buttons.button(QDialogButtonBox.StandardButton.Save)
    assert save.isEnabled()
    for unusable in ("", "relative/folder"):
        dialog.destination_edit.setText(unusable)
        assert not save.isEnabled()
    dialog.destination_edit.setText("~/Photos")
    assert dialog.settings().destination == Path.home() / "Photos"


def test_connecting_a_camera_opens_the_panel_and_imports_to_the_chosen_place(window, camera, tmp_path):
    window._on_cameras_changed([camera])
    dialog = window.import_dialog
    assert dialog.isVisible()
    _wait(dialog._list_worker.listed)
    dialog.set_settings(ImportSettings(tmp_path / "elsewhere", LAYOUT_DAY))
    _wait(dialog._list_worker.listed)
    assert len(dialog.chosen_photos()) == 3

    dialog.start_import()
    _wait(dialog.imported)

    copied = sorted((tmp_path / "elsewhere").rglob("*.CR3"))
    assert len(copied) == 3
    assert {path.parent.parent for path in copied} == {tmp_path / "elsewhere"}
    assert window.grid_model.rowCount() == 3
    _wait(dialog._list_worker.listed)
    assert dialog.chosen_photos() == []  # all here now


def test_the_panel_stays_closed_when_told_to(window, camera, tmp_path):
    ImportSettings(tmp_path / "out", open_automatically=False).save(window.catalog)
    window._on_cameras_changed([camera])
    assert not window.import_dialog.isVisible()
    window.show_import()
    assert window.import_dialog.isVisible()


def test_unplugging_clears_the_panel(window, camera):
    window._on_cameras_changed([camera])
    window._on_cameras_changed([])
    assert window.import_dialog.source is None
    assert window.import_dialog.chosen_photos() == []
