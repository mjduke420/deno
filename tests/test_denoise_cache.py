import os

import numpy as np
import pytest

from core.denoise_cache import DenoiseCache


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "IMG.CR3"
    path.write_bytes(b"raw bytes")
    return path


def _result(seed=0, size=32):
    return np.random.default_rng(seed).integers(0, 4096, (size, size + 8, 3), dtype=np.uint16)


def test_result_survives_a_restart_exactly(tmp_path, photo):
    DenoiseCache(tmp_path / "c").put(photo, _result())
    np.testing.assert_array_equal(DenoiseCache(tmp_path / "c").get(photo), _result())


def test_missing_result_is_none(tmp_path, photo):
    assert DenoiseCache(tmp_path / "c").get(photo) is None
    assert DenoiseCache(tmp_path / "c").get(tmp_path / "gone.CR3") is None


def test_changed_photo_invalidates_the_result(tmp_path, photo):
    cache = DenoiseCache(tmp_path / "c")
    cache.put(photo, _result())
    photo.write_bytes(b"different raw bytes")
    assert cache.get(photo) is None


def test_corrupt_entry_is_ignored(tmp_path, photo):
    cache = DenoiseCache(tmp_path / "c")
    cache.put(photo, _result())
    next((tmp_path / "c").glob("*.png")).write_bytes(b"junk")
    assert cache.get(photo) is None


def test_discard_removes_the_result(tmp_path, photo):
    cache = DenoiseCache(tmp_path / "c")
    cache.put(photo, _result())
    cache.discard(photo)
    assert cache.get(photo) is None


def test_least_recently_used_results_are_dropped_over_the_limit(tmp_path):
    cache = DenoiseCache(tmp_path / "c", max_bytes=18_000)  # each entry is about 7 KB
    photos = []
    for index in range(3):
        path = tmp_path / f"{index}.CR3"
        path.write_bytes(bytes([index]))
        photos.append(path)
    for index in range(2):
        cache.put(photos[index], _result(index))
        os.utime(cache.path_for(photos[index]), (1000 + index, 1000 + index))
    cache.get(photos[0])  # now the most recently used

    cache.put(photos[2], _result(2))

    assert cache.get(photos[1]) is None
    assert cache.get(photos[0]) is not None
    assert cache.get(photos[2]) is not None


def test_results_from_the_banded_8_bit_format_are_not_reused(tmp_path, photo):
    import cv2

    from core.thumbnails import cache_key

    cache = DenoiseCache(tmp_path / "c")
    old = tmp_path / "c" / f"{cache_key(photo)}.png"
    cv2.imwrite(str(old), _result().astype(np.uint8))

    assert cache.get(photo) is None
    cache.put(photo, _result())
    assert not old.exists()
