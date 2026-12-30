import numpy as np

import pytest

from core.denoise import (
    DENOISE_MAX,
    apply_denoise_result,
    denoise_tiled,
    encode_for_denoise,
    match_regional_colour,
)


def _gradient_image(height: int = 300, width: int = 400) -> np.ndarray:
    x = np.linspace(0, 255, width, dtype=np.float32)
    y = np.linspace(0, 255, height, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    channel = ((xx + yy) / 2).astype(np.uint8)
    return np.stack([channel, channel, channel], axis=-1)


def test_identity_tile_fn_reconstructs_original_image():
    img = _gradient_image()
    result = denoise_tiled(img, tile_fn=lambda tile: tile, tile_size=128, overlap=16)

    assert result.shape == img.shape
    assert result.dtype == np.uint8
    # Blending an identity function should reconstruct the original near-exactly
    # (small rounding error is expected from the float accumulate/divide).
    np.testing.assert_allclose(result.astype(np.int16), img.astype(np.int16), atol=1)


def test_constant_tile_fn_produces_constant_output():
    img = _gradient_image()
    result = denoise_tiled(img, tile_fn=lambda tile: np.full_like(tile, 100), tile_size=128, overlap=16)

    assert np.all(result == 100)


def test_image_smaller_than_tile_size_still_works():
    img = _gradient_image(height=50, width=60)
    result = denoise_tiled(img, tile_fn=lambda tile: tile, tile_size=128, overlap=16)
    np.testing.assert_allclose(result.astype(np.int16), img.astype(np.int16), atol=1)


def test_progress_callback_reports_all_tiles_done():
    img = _gradient_image()
    calls = []
    denoise_tiled(img, tile_fn=lambda tile: tile, tile_size=128, overlap=16, progress_cb=lambda done, total: calls.append((done, total)))

    assert calls[-1][0] == calls[-1][1]  # last call reports done == total
    assert calls[-1][0] == len(calls)  # done increments by 1 each call, in order


def test_tile_fn_receives_correctly_shaped_tiles():
    img = _gradient_image()
    seen_shapes = set()

    def recording_tile_fn(tile: np.ndarray) -> np.ndarray:
        seen_shapes.add(tile.shape)
        return tile

    denoise_tiled(img, tile_fn=recording_tile_fn, tile_size=128, overlap=16)
    for shape in seen_shapes:
        assert shape[2] == 3
        assert shape[0] <= 128 and shape[1] <= 128


# ---------- banding ----------


def test_tiles_that_disagree_fade_into_each_other():
    """The model shifts colour a little per tile, so any jump in the blend is a visible
    seam. The fade used to run backwards on the right and bottom edges."""
    img = np.full((300, 300, 3), 2000, dtype=np.uint16)
    calls = []

    def disagreeing_tile_fn(tile):
        calls.append(None)
        return tile.astype(np.float32) + (160 if len(calls) % 2 else -160)

    result = denoise_tiled(img, disagreeing_tile_fn, tile_size=128, overlap=32).astype(np.float32)

    fair_step = 320 / 32 * 1.5
    assert np.abs(np.diff(result, axis=0)).max() <= fair_step
    assert np.abs(np.diff(result, axis=1)).max() <= fair_step


def test_smooth_gradient_keeps_more_than_8_bit_steps():
    """A dark wall spans only a few 8-bit levels; lifting shadows turns them into bands."""
    noise = np.random.default_rng(0).normal(0, 0.0008, (256, 256, 3))
    clean = np.repeat(np.tile(np.linspace(0.010, 0.014, 256), (256, 1))[..., None], 3, axis=-1)
    original = (clean + noise).clip(0, 1).astype(np.float32)

    class Perfect:
        def denoise(self, rgb, progress_cb=None):
            return encode_for_denoise(clean.astype(np.float32))

    result = apply_denoise_result(original, Perfect().denoise(encode_for_denoise(original)))

    assert np.abs(result - clean).max() < 0.0001  # one 8-bit step here is about 0.0005


def test_regional_colour_follows_the_original():
    rng = np.random.default_rng(0)
    original = np.clip(1200 + rng.normal(0, 60, (600, 600, 3)), 0, DENOISE_MAX).astype(np.uint16)
    drifted = np.full((600, 600, 3), 1200, dtype=np.uint16)
    drifted[:, 300:] += 48  # one tile came back three 8-bit levels too bright

    result = match_regional_colour(original, drifted).astype(np.float32)

    left, right = result[:, 60:150].mean(), result[:, 450:540].mean()
    assert abs(left - right) < 5
    assert result[:, 60:150].std() < 8  # and it didn't bring the noise back


def test_matching_colour_leaves_detail_alone():
    image = np.full((400, 400, 3), 800, dtype=np.uint16)
    image[100:300, 100:300] = 3000
    np.testing.assert_allclose(
        match_regional_colour(image, image).astype(np.int32), image.astype(np.int32), atol=1
    )
