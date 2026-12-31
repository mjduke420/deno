"""Disk cache of AI denoise results, so a photo only pays for its GPU pass once.

Stores the denoiser's own 12-bit output losslessly. The full-precision result is rebuilt
from that and the RAW, so nothing is lost by not storing it. Safe to delete: photos
that need a result again are simply denoised again.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core.thumbnails import cache_key

DEFAULT_MAX_BYTES = 20 * 1024**3  # about 400 24MP photos
_FAST_PNG = [cv2.IMWRITE_PNG_COMPRESSION, 1]


class DenoiseCache:
    def __init__(self, cache_dir: str | Path, max_bytes: int = DEFAULT_MAX_BYTES) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes

    def path_for(self, photo_path: str | Path, wide: bool = False) -> Path:
        """`wide` results belong to the current engine's decode, which has other colours."""
        return self.cache_dir / f"{cache_key(photo_path)}.{'wide.' if wide else ''}12bit.png"

    def _old_path_for(self, photo_path: str | Path) -> Path:
        """Where the first, 8-bit format lived. Those results are banded, so never read."""
        return self.cache_dir / f"{cache_key(photo_path)}.png"

    def get(self, photo_path: str | Path, wide: bool = False) -> np.ndarray | None:
        """The stored 12-bit RGB result, or None if there isn't a usable one."""
        try:
            entry = self.path_for(photo_path, wide)
            encoded = np.fromfile(entry, dtype=np.uint8)
            entry.touch()  # recently used, so pruned last
        except OSError:
            return None
        if encoded.size == 0:
            return None
        bgr = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
        if bgr is None or bgr.dtype != np.uint16 or bgr.ndim != 3:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def put(self, photo_path: str | Path, rgb: np.ndarray, wide: bool = False) -> None:
        """Store a result. Failing to (disk full, photo gone) only costs a re-run later."""
        try:
            entry = self.path_for(photo_path, wide)
            ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), _FAST_PNG)
            if not ok:
                return
            staging = entry.with_suffix(".partial")
            encoded.tofile(staging)
            staging.replace(entry)
            self._old_path_for(photo_path).unlink(missing_ok=True)
        except OSError:
            return
        self._prune(keep=entry)

    def discard(self, photo_path: str | Path) -> None:
        try:
            self.path_for(photo_path).unlink(missing_ok=True)
            self.path_for(photo_path, wide=True).unlink(missing_ok=True)
            self._old_path_for(photo_path).unlink(missing_ok=True)
        except OSError:
            pass  # source file already gone, so its key can't be computed

    def _prune(self, keep: Path) -> None:
        """Drop the least recently used results until the cache fits its limit."""
        try:
            entries = [(entry, entry.stat()) for entry in self.cache_dir.glob("*.png")]
            total = sum(stat.st_size for _, stat in entries)
            for entry, stat in sorted(entries, key=lambda item: item[1].st_mtime):
                if total <= self.max_bytes:
                    return
                if entry != keep:
                    entry.unlink(missing_ok=True)
                    total -= stat.st_size
        except OSError:
            pass  # another window is pruning too; the next put tries again
