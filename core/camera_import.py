"""Copy RAW files off a camera or memory card into dated folders.

    <destination>/2026 July/2026_07_20/IMG_6870.CR3

which is how Lightroom laid out the existing library. The camera is only ever read:
nothing on it is changed or deleted. A file gets its final name only after the copy has
been read back and compared, so whatever sits in a dated folder is complete.

On Linux a camera on a USB cable is not a disk. GNOME mounts it over PTP and shows it as a
folder under `/run/user/<id>/gvfs`, so a camera and a card reader can both be read as files.
"""
from __future__ import annotations

import getpass
import hashlib
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Iterable
from urllib.parse import unquote

from core.catalog import Catalog
from core.formats import RAW_SUFFIXES
from core.scanner import read_metadata

# Spelled out because strftime would use the system language.
_MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)  # fmt: skip
_CHUNK = 4 * 1024 * 1024
_STAGING_NAME = ".deno-incoming"
_SPARE_BYTES = 500 * 1024 * 1024  # don't fill the disk to the last byte
_GIO_TIMEOUT_S = 20

ProgressCallback = Callable[[int, int, str], None]  # bytes done, bytes in total, file name
CancelCheck = Callable[[], bool]
FileKey = tuple[str, int]  # lower-case name, size: enough to recognise a photo again


class ImportCancelled(Exception):
    pass


@dataclass(frozen=True)
class CameraSource:
    name: str
    root: Path


@dataclass(frozen=True)
class CameraPhoto:
    path: Path
    size: int
    modified: float

    @property
    def key(self) -> FileKey:
        return (self.path.name.lower(), self.size)

    @property
    def day(self) -> date:
        """Good enough to group by before copying; the folder uses the photo's own date."""
        return date.fromtimestamp(self.modified)


@dataclass(frozen=True)
class CameraListing:
    photos: tuple[CameraPhoto, ...] = ()
    other_files: int = 0  # JPEGs, videos: seen but not RAW


@dataclass
class ImportResult:
    imported: list[Path] = field(default_factory=list)
    already_there: int = 0
    failed: list[str] = field(default_factory=list)  # "IMG_1.CR3: reason"
    cancelled: bool = False


LAYOUT_MONTH_DAY = "month/day"
LAYOUT_YEAR_DAY = "year/day"
LAYOUT_DAY = "day"
LAYOUTS = (LAYOUT_MONTH_DAY, LAYOUT_YEAR_DAY, LAYOUT_DAY)


def day_folder(day: date, layout: str = LAYOUT_MONTH_DAY) -> Path:
    folder = f"{day:%Y_%m_%d}"
    if layout == LAYOUT_DAY:
        return Path(folder)
    if layout == LAYOUT_YEAR_DAY:
        return Path(str(day.year)) / folder
    return Path(f"{day.year} {_MONTHS[day.month - 1]}") / folder


@dataclass(frozen=True)
class ImportSettings:
    destination: Path
    layout: str = LAYOUT_MONTH_DAY
    open_automatically: bool = True  # show the panel when a camera is connected

    def save(self, catalog: Catalog) -> None:
        catalog.set_setting("import_destination", str(self.destination))
        catalog.set_setting("import_layout", self.layout)
        catalog.set_setting("import_open_automatically", "1" if self.open_automatically else "0")

    @classmethod
    def load(cls, catalog: Catalog, default_destination: Path) -> ImportSettings:
        layout = catalog.get_setting("import_layout")
        return cls(
            destination=Path(catalog.get_setting("import_destination") or default_destination),
            layout=layout if layout in LAYOUTS else LAYOUT_MONTH_DAY,
            open_automatically=catalog.get_setting("import_open_automatically") != "0",
        )


# ---------- finding cameras ----------


def find_cameras(roots: Iterable[Path] | None = None) -> list[CameraSource]:
    """Cameras and memory cards that can be read right now."""
    found = []
    for parent in _mount_parents() if roots is None else roots:
        try:
            mounts = sorted(parent.iterdir())
        except OSError:
            continue
        for mount in mounts:
            if mount.name.startswith("gphoto2:"):
                found.append(CameraSource(_camera_name(mount.name), mount))
            elif ":" not in mount.name and _has_dcim(mount):
                found.append(CameraSource(mount.name, mount))
    return found


def mount_waiting_cameras() -> None:
    """Mount any camera that is plugged in but that the desktop didn't mount by itself."""
    if shutil.which("gio") is None:
        return
    try:
        listing = _gio("mount", "-li").stdout
        for uri in waiting_camera_uris(listing):
            _gio("mount", uri)
    except (OSError, subprocess.TimeoutExpired):
        pass  # looked for again on the next poll


def waiting_camera_uris(listing: str) -> list[str]:
    """Camera addresses in `gio mount -li` output that have no mount yet."""
    offered = re.findall(r"activation_root=(gphoto2://\S+)", listing)
    mounted = set(re.findall(r"^\s*Mount\(\d+\): .* -> (gphoto2://\S+)", listing, re.M))
    return [uri for uri in dict.fromkeys(offered) if uri not in mounted]


def _gio(*arguments: str) -> subprocess.CompletedProcess:
    environment = {**os.environ, "LC_ALL": "C.UTF-8"}
    return subprocess.run(
        ["gio", *arguments], capture_output=True, text=True, timeout=_GIO_TIMEOUT_S, env=environment
    )


def _mount_parents() -> list[Path]:
    if not hasattr(os, "getuid"):
        return []
    user = getpass.getuser()
    return [Path(f"/run/user/{os.getuid()}/gvfs"), Path("/run/media") / user, Path("/media") / user]


def _has_dcim(mount: Path) -> bool:
    try:
        return (mount / "DCIM").is_dir()
    except OSError:
        return False


def _camera_name(mount_name: str) -> str:
    """'gphoto2:host=Canon_Inc._Canon_Digital_Camera_1234' -> 'Canon Digital Camera'"""
    host = unquote(mount_name.partition("host=")[2])
    words = [word for word in re.split(r"[_\s]+", host) if word]
    words = [word for word in words if not (len(word) >= 8 and any(map(str.isdigit, word)))]  # serial number
    if len(words) > 2 and words[1].rstrip(".").lower() in {"inc", "corp", "corporation", "ltd"}:
        words = words[2:]
    return " ".join(words) or "Camera"


# ---------- listing and copying ----------


def list_camera(source: CameraSource, should_cancel: CancelCheck | None = None) -> CameraListing:
    """Every RAW file on the camera, oldest first."""
    photos, others = [], 0
    for directory, subfolders, filenames in os.walk(source.root):
        if should_cancel is not None and should_cancel():
            raise ImportCancelled
        subfolders[:] = sorted(name for name in subfolders if not name.startswith("."))
        for name in filenames:
            if name.startswith("."):
                continue
            path = Path(directory, name)
            if path.suffix.lower() not in RAW_SUFFIXES:
                others += "DCIM" in path.parts
                continue
            stat = path.stat()
            photos.append(CameraPhoto(path, stat.st_size, stat.st_mtime))
    photos.sort(key=lambda photo: (photo.modified, photo.path.name))
    return CameraListing(tuple(photos), others)


def files_already_in(folder: Path) -> set[FileKey]:
    """The RAW files somewhere under `folder`."""
    found = set()
    for directory, subfolders, filenames in os.walk(folder):
        subfolders[:] = [name for name in subfolders if not name.startswith(".")]
        for name in filenames:
            if Path(name).suffix.lower() in RAW_SUFFIXES:
                try:
                    found.add((name.lower(), os.path.getsize(os.path.join(directory, name))))
                except OSError:
                    continue
    return found


def import_photos(
    photos: Iterable[CameraPhoto],
    destination: Path,
    progress_cb: ProgressCallback | None = None,
    should_cancel: CancelCheck | None = None,
    layout: str = LAYOUT_MONTH_DAY,
) -> ImportResult:
    """Copy `photos` into dated folders under `destination`."""
    photos = list(photos)
    total = sum(photo.size for photo in photos)
    destination.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(destination).free
    if total + _SPARE_BYTES > free:
        raise OSError(f"Not enough space: the photos need {total / 1e9:.1f} GB and {free / 1e9:.1f} GB is free.")

    result, done = ImportResult(), 0
    staging = destination / _STAGING_NAME
    staging.mkdir(exist_ok=True)
    try:
        for photo in photos:

            def report(copied: int, before: int = done, name: str = photo.path.name) -> None:
                if should_cancel is not None and should_cancel():
                    raise ImportCancelled
                if progress_cb is not None:
                    progress_cb(before + copied, total, name)

            try:
                report(0)
                saved = _import_one(photo, destination, staging, report, layout)
                if saved is None:
                    result.already_there += 1
                else:
                    result.imported.append(saved)
            except ImportCancelled:
                result.cancelled = True
                break
            except Exception as exc:  # one bad file, or a pulled cable, must not hide the rest
                result.failed.append(f"{photo.path.name}: {exc}")
            done += photo.size
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return result


def _import_one(
    photo: CameraPhoto, destination: Path, staging: Path, report: Callable[[int], None], layout: str
) -> Path | None:
    """Copy one file and return where it went, or None if it was there already."""
    # Keeps its real extension, because that is how the date reader knows what it is.
    partial = staging / photo.path.name
    try:
        digest = _copy_and_hash(photo.path, partial, report)
        if partial.stat().st_size != photo.size:
            raise OSError("the camera sent an incomplete file")
        if _hash(partial) != digest:
            raise OSError("the copy did not match the original")
        os.utime(partial, (photo.modified, photo.modified))

        folder = destination / day_folder(_capture_day(partial) or photo.day, layout)
        folder.mkdir(parents=True, exist_ok=True)
        target, number = folder / photo.path.name, 2
        while target.exists():
            if target.stat().st_size == photo.size and _hash(target) == digest:
                return None
            # The camera's counter wraps at 9999, so two photos can share a name.
            target = folder / f"{photo.path.stem}_{number}{photo.path.suffix}"
            number += 1
        partial.rename(target)
        return target
    finally:
        partial.unlink(missing_ok=True)


def _capture_day(path: Path) -> date | None:
    try:
        captured = read_metadata(path).captured_at
        return datetime.fromisoformat(captured).date() if captured else None
    except Exception:
        return None


def _copy_and_hash(source: Path, target: Path, report: Callable[[int], None]) -> str:
    digest, copied = hashlib.sha256(), 0
    with open(source, "rb") as reader, open(target, "wb") as writer:
        while chunk := reader.read(_CHUNK):
            digest.update(chunk)
            writer.write(chunk)
            copied += len(chunk)
            report(copied)
        writer.flush()
        os.fsync(writer.fileno())
    return digest.hexdigest()


def _hash(path: Path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def catalog_imported(catalog: Catalog, imported: Iterable[Path], destination: Path) -> None:
    """Add freshly copied photos to the library, under the folder that already covers
    them if there is one."""
    destination = destination.resolve()
    covering = [folder for folder in catalog.list_folders() if destination.is_relative_to(folder.path)]
    # The innermost one, so photos show up where a scan would have put them.
    folder_id = max(covering, key=lambda folder: len(folder.path)).id if covering else catalog.add_folder(destination)
    for path in imported:
        try:
            catalog.upsert_photo(folder_id, path, **asdict(read_metadata(path)))
        except Exception:
            continue  # safely copied, just not readable here; it must not hide the others


def files_in_catalog(catalog: Catalog) -> set[FileKey]:
    return {(photo.filename.lower(), photo.file_size) for photo in catalog.query_photos() if photo.file_size}
