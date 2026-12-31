"""Copying off a camera. The promise under test: nothing on the camera changes, nothing here
is overwritten, and a file in a dated folder is a complete, checked copy."""
import os
from datetime import date, datetime
from pathlib import Path

import pytest

from core import camera_import
from core.camera_import import (
    CameraSource,
    catalog_imported,
    day_folder,
    files_already_in,
    find_cameras,
    import_photos,
    list_camera,
    waiting_camera_uris,
)
from core.catalog import Catalog
from core.scanner import PhotoMetadata


def _shot(folder: Path, name: str, taken: datetime, content: bytes = b"raw data") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(content)
    os.utime(path, (taken.timestamp(), taken.timestamp()))
    return path


@pytest.fixture
def camera(tmp_path):
    root = tmp_path / "gvfs" / "gphoto2:host=Canon_Inc._Canon_Digital_Camera_232022002948"
    folder = root / "store_00010001" / "DCIM" / "100CANON"
    _shot(folder, "IMG_0001.CR3", datetime(2026, 7, 20, 23, 59), b"one")
    _shot(folder, "IMG_0002.CR3", datetime(2026, 7, 21, 0, 1), b"two")
    _shot(folder, "IMG_0003.CR3", datetime(2026, 12, 2, 12, 0), b"three")
    _shot(folder, "IMG_0001.JPG", datetime(2026, 7, 20, 23, 59))
    _shot(folder, "MVI_0004.MP4", datetime(2026, 7, 21, 9, 0))
    return find_cameras([tmp_path / "gvfs"])[0]


def test_folders_match_the_existing_library():
    assert day_folder(date(2026, 7, 5)) == Path("2026 July/2026_07_05")


def test_a_usb_camera_is_found_by_its_mount(camera):
    assert camera.name == "Canon Digital Camera"


def test_a_card_is_found_by_its_dcim_folder_and_other_disks_are_not(tmp_path):
    (tmp_path / "EOS_DIGITAL" / "DCIM").mkdir(parents=True)
    (tmp_path / "FLKEY").mkdir()
    assert [source.name for source in find_cameras([tmp_path, tmp_path / "missing"])] == ["EOS_DIGITAL"]


def test_only_cameras_that_are_not_mounted_yet_are_waiting():
    listing = (
        "Volume(0): Canon\n  activation_root=gphoto2://Canon_A/\n"
        "Volume(1): Canon\n  activation_root=gphoto2://Canon_B/\n"
        "  Mount(0): Canon -> gphoto2://Canon_B/\n"
        "Volume(2): Phone\n  activation_root=mtp://Phone/\n"
    )
    assert waiting_camera_uris(listing) == ["gphoto2://Canon_A/"]


def test_listing_keeps_raw_files_and_counts_the_rest(camera):
    listing = list_camera(camera)
    assert [photo.path.name for photo in listing.photos] == ["IMG_0001.CR3", "IMG_0002.CR3", "IMG_0003.CR3"]
    assert listing.other_files == 2


def test_each_day_gets_its_own_folder(camera, tmp_path):
    destination = tmp_path / "Desktop" / "RAW"
    result = import_photos(list_camera(camera).photos, destination)

    assert sorted(str(path.relative_to(destination)) for path in destination.rglob("*.CR3")) == [
        "2026 December/2026_12_02/IMG_0003.CR3",
        "2026 July/2026_07_20/IMG_0001.CR3",
        "2026 July/2026_07_21/IMG_0002.CR3",
    ]
    assert len(result.imported) == 3 and not result.failed
    assert [entry.name for entry in destination.iterdir() if entry.name.startswith(".")] == []
    assert len(list_camera(camera).photos) == 3  # still on the camera


def test_the_photos_own_date_wins_over_the_file_date(camera, tmp_path, monkeypatch):
    monkeypatch.setattr(
        camera_import, "read_metadata", lambda path: PhotoMetadata(path.name, captured_at="2025-01-31 22:00:00")
    )
    result = import_photos(list_camera(camera).photos[:1], tmp_path / "out")
    assert result.imported == [tmp_path / "out" / "2025 January" / "2025_01_31" / "IMG_0001.CR3"]


def test_importing_twice_copies_nothing_the_second_time(camera, tmp_path):
    photos = list_camera(camera).photos
    import_photos(photos, tmp_path / "out")
    again = import_photos(photos, tmp_path / "out")
    assert (len(again.imported), again.already_there) == (0, 3)
    assert {photo.key for photo in photos} == files_already_in(tmp_path / "out")


def test_a_different_photo_with_the_same_name_is_kept_beside_it(camera, tmp_path):
    existing = _shot(tmp_path / "out/2026 July/2026_07_20", "IMG_0001.CR3", datetime(2026, 7, 20), b"another")
    result = import_photos(list_camera(camera).photos[:1], tmp_path / "out")
    assert result.imported[0].name == "IMG_0001_2.CR3"
    assert existing.read_bytes() == b"another"


def test_a_file_that_cannot_be_read_is_reported_and_the_rest_still_copied(camera, tmp_path):
    photos = list_camera(camera).photos
    photos[1].path.unlink()
    result = import_photos(photos, tmp_path / "out")
    assert len(result.imported) == 2
    assert result.failed[0].startswith("IMG_0002.CR3")


def test_a_short_read_never_reaches_a_dated_folder(camera, tmp_path):
    photos = list_camera(camera).photos[:1]
    photos[0].path.write_bytes(b"o")  # the camera sends less than it announced
    result = import_photos(photos, tmp_path / "out")
    assert len(result.failed) == 1
    assert list((tmp_path / "out").rglob("*.CR3")) == []


def test_cancelling_leaves_only_complete_files(camera, tmp_path):
    seen = []

    def cancel():
        seen.append(1)
        return len(seen) > 3

    result = import_photos(list_camera(camera).photos, tmp_path / "out", should_cancel=cancel)
    assert result.cancelled
    assert sorted(path.name for path in (tmp_path / "out").rglob("*.CR3")) == [p.name for p in result.imported]


def test_a_full_disk_is_noticed_before_copying(camera, tmp_path, monkeypatch):
    usage = type("usage", (), {"free": 100})()
    monkeypatch.setattr(camera_import.shutil, "disk_usage", lambda path: usage)
    with pytest.raises(OSError, match="Not enough space"):
        import_photos(list_camera(camera).photos, tmp_path / "out")


def test_imports_join_the_folder_that_is_already_catalogued(tmp_path, monkeypatch):
    monkeypatch.setattr(camera_import, "read_metadata", lambda path: PhotoMetadata(path.name))
    library = tmp_path / "RAW"
    photo = _shot(library / "2026 July/2026_07_20", "IMG_0001.CR3", datetime(2026, 7, 20))
    with Catalog() as catalog:
        folder_id = catalog.add_folder(library)
        catalog_imported(catalog, [photo], library)
        assert [folder.id for folder in catalog.list_folders()] == [folder_id]
        assert catalog.query_photos()[0].folder_id == folder_id


def test_one_unreadable_photo_does_not_keep_the_others_out_of_the_library(tmp_path, monkeypatch):
    def read(path):
        if path.name == "IMG_0001.CR3":
            raise OSError("unreadable")
        return PhotoMetadata(path.name)

    monkeypatch.setattr(camera_import, "read_metadata", read)
    photos = [_shot(tmp_path, f"IMG_000{number}.CR3", datetime(2026, 7, 20)) for number in (1, 2)]
    with Catalog() as catalog:
        catalog_imported(catalog, photos, tmp_path)
        assert [photo.filename for photo in catalog.query_photos()] == ["IMG_0002.CR3"]
