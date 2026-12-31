"""Which files deno treats as photos: RAW files only.

JPEGs are what deno exports, so the ones lying next to the RAWs are ignored.
"""
from __future__ import annotations

from pathlib import Path

RAW_SUFFIXES = frozenset({".cr3", ".cr2", ".orf", ".arw", ".nef", ".dng", ".raf", ".rw2", ".pef", ".srw"})

# Separate from the above only so the tests can use small generated images as photos.
PHOTO_SUFFIXES = RAW_SUFFIXES


def is_photo(path: str | Path) -> bool:
    return Path(path).suffix.lower() in PHOTO_SUFFIXES
