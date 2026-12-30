import pytest

from core import formats


@pytest.fixture(autouse=True)
def generated_images_count_as_photos(request, monkeypatch):
    """Most tests use tiny generated JPEGs as photos, since nothing here can write a RAW.
    Tests of the RAW-only rule itself are marked `raw_only`."""
    if request.node.get_closest_marker("raw_only") is None:
        monkeypatch.setattr(formats, "PHOTO_SUFFIXES", formats.RAW_SUFFIXES | {".jpg", ".jpeg", ".png", ".tif", ".tiff"})


def pytest_configure(config):
    config.addinivalue_line("markers", "raw_only: run with the real rule for what counts as a photo")
