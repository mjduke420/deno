"""Where imported photos go, and how they are filed."""
from __future__ import annotations

from datetime import date
from pathlib import Path

from PySide6.QtCore import QStandardPaths
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QWidget,
)

from core.camera_import import LAYOUT_DAY, LAYOUT_MONTH_DAY, LAYOUT_YEAR_DAY, ImportSettings, day_folder

_LAYOUT_NAMES = (
    (LAYOUT_MONTH_DAY, "Month, then day"),
    (LAYOUT_YEAR_DAY, "Year, then day"),
    (LAYOUT_DAY, "Day only"),
)


def default_destination() -> Path:
    desktop = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DesktopLocation)
    return Path(desktop or Path.home()) / "RAW"


class ImportSettingsDialog(QDialog):
    def __init__(self, settings: ImportSettings, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Import Settings")
        self.setMinimumWidth(560)
        form = QFormLayout(self)
        form.setContentsMargins(16, 16, 16, 16)
        form.setSpacing(10)

        self.destination_edit = QLineEdit(str(settings.destination))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.destination_edit, 1)
        row.addWidget(browse)
        form.addRow("Import to", row)

        self.layout_combo = QComboBox()
        for layout, name in _LAYOUT_NAMES:
            self.layout_combo.addItem(name, layout)
        self.layout_combo.setCurrentIndex(self.layout_combo.findData(settings.layout))
        form.addRow("Folders", self.layout_combo)
        self.example_label = QLabel()
        self.example_label.setObjectName("dimmed")
        self.example_label.setWordWrap(True)
        form.addRow("", self.example_label)

        self.open_checkbox = QCheckBox("Open the import panel when a camera is connected")
        self.open_checkbox.setChecked(settings.open_automatically)
        form.addRow(self.open_checkbox)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        form.addRow(self.buttons)

        self.destination_edit.textChanged.connect(lambda *_: self._update())
        self.layout_combo.currentIndexChanged.connect(lambda *_: self._update())
        self._update()

    def settings(self) -> ImportSettings:
        return ImportSettings(
            destination=Path(self.destination_edit.text().strip()).expanduser(),
            layout=self.layout_combo.currentData(),
            open_automatically=self.open_checkbox.isChecked(),
        )

    def _update(self) -> None:
        chosen = self.settings()
        usable = chosen.destination.is_absolute() and not chosen.destination.is_file()
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(usable)
        if usable:
            folder = chosen.destination / day_folder(date.today(), chosen.layout)
            self.example_label.setText(f"Photos taken today go in {folder}")
        else:
            self.example_label.setText("Choose a folder, starting with / or ~")

    def _browse(self) -> None:
        current = self.settings().destination
        start = current if current.is_dir() else Path.home()
        chosen = QFileDialog.getExistingDirectory(self, "Import photos to", str(start))
        if chosen:
            self.destination_edit.setText(chosen)
