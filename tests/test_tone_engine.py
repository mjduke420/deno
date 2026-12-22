"""The current tone engine: local Highlights/Shadows, and the RAW base curve."""
import numpy as np
import pytest

from core.tone_pipeline import ENGINE_CURRENT, ENGINE_LEGACY, ToneSettings, apply_tone

_GAMMA = 2.2


def _encode(linear):
    return np.asarray(linear) ** (1 / _GAMMA)


def _grey(encoded):
    """A linear RGB image from a 2-D array of gamma-space values."""
    return np.repeat((np.asarray(encoded, dtype=np.float32) ** _GAMMA)[..., None], 3, axis=-1)


def _flat_response(settings, levels):
    """What each tone becomes when it fills the frame, in gamma space."""
    return np.array([_encode(apply_tone(_grey(np.full((8, 8), v)), settings))[4, 4, 0] for v in levels])


def _texture(level, size=256, amplitude=0.03):
    checker = (np.indices((size, size)) // 2).sum(axis=0) % 2
    return _grey(level + amplitude * (checker * 2.0 - 1.0))


def test_new_settings_use_the_current_engine():
    assert ToneSettings().engine == ENGINE_CURRENT


def test_full_shadows_keep_black_black():
    assert _flat_response(ToneSettings(shadows=100.0), [0.0])[0] < 0.01


@pytest.mark.parametrize("amount", [-100.0, 100.0])
@pytest.mark.parametrize("slider", ["shadows", "highlights"])
def test_tones_never_reverse_order(slider, amount):
    out = _flat_response(ToneSettings(**{slider: amount}), np.linspace(0.0, 1.0, 41))
    assert np.diff(out).min() >= -1e-4


def test_lifting_shadows_keeps_local_contrast():
    image = _texture(0.2)
    before = _encode(apply_tone(image, ToneSettings()))
    after = _encode(apply_tone(image, ToneSettings(shadows=100.0)))
    assert after.mean() > before.mean() * 1.2
    assert after.std() / after.mean() > 0.9 * before.std() / before.mean()


def test_recovering_highlights_keeps_local_contrast():
    image = _texture(0.9)
    before = _encode(apply_tone(image, ToneSettings()))
    after = _encode(apply_tone(image, ToneSettings(highlights=-100.0)))
    assert after.mean() < before.mean() * 0.85
    assert after.std() / after.mean() > 0.9 * before.std() / before.mean()


def test_highlights_recover_detail_pushed_past_white_by_exposure():
    image = _grey(np.tile(np.linspace(0.8, 0.95, 64), (64, 1)))
    blown = apply_tone(image, ToneSettings(exposure=1.0))
    recovered = apply_tone(image, ToneSettings(exposure=1.0, highlights=-100.0))
    assert np.ptp(blown) < 1e-4
    assert np.ptp(recovered) > 0.02


def test_shadows_preserve_hue():
    image = np.full((16, 16, 3), (0.04, 0.02, 0.01), dtype=np.float32)
    out = apply_tone(image, ToneSettings(shadows=100.0))[8, 8]
    np.testing.assert_allclose(out / out[1], [2.0, 1.0, 0.5], rtol=1e-3)


# ---------- base curve ----------


def test_base_curve_adds_contrast_and_keeps_the_end_points():
    levels = _grey(np.array([[0.0, 0.1, 0.45, 1.0]]))
    out = _encode(apply_tone(levels, ToneSettings(), base_curve=True))[0, :, 0]
    assert out[0] == pytest.approx(0.0, abs=1e-3)
    assert out[1] < 0.1
    assert out[2] > 0.55
    assert out[3] == pytest.approx(1.0, abs=1e-3)


def test_base_curve_is_monotonic():
    ramp = _grey(np.linspace(0.0, 1.0, 512)[None, :])
    assert np.diff(apply_tone(ramp, ToneSettings(), base_curve=True)[0, :, 0]).min() >= -1e-6


# ---------- legacy ----------


def test_legacy_engine_ignores_the_base_curve():
    image = _texture(0.3)
    legacy = ToneSettings(engine=ENGINE_LEGACY, shadows=40.0)
    np.testing.assert_array_equal(apply_tone(image, legacy, base_curve=True), apply_tone(image, legacy))


def test_legacy_engine_output_is_frozen():
    """Values recorded from the engine before it was superseded."""
    ramp = _grey(np.array([[0.0, 0.05, 0.5, 0.9, 0.95, 1.0]]))
    out = _encode(apply_tone(ramp, ToneSettings(engine=ENGINE_LEGACY, highlights=-100.0)))[0, :, 0]
    np.testing.assert_allclose(out, [0.0, 0.05, 0.5, 0.7208, 0.7232, 0.72], atol=1e-3)


# ---------- preview matches export ----------


def test_result_does_not_depend_on_resolution():
    """The preview is a downscaled proxy, so it must predict the full-size export."""
    import cv2

    y, x = np.mgrid[0:1200, 0:1800].astype(np.float32)
    scene = 0.35 + 0.3 * np.sin(x / 140) * np.cos(y / 110)
    full = _grey(scene)
    small = cv2.resize(full, (900, 600), interpolation=cv2.INTER_AREA)
    settings = ToneSettings(shadows=80.0, highlights=-80.0, clarity=30.0, dehaze=20.0)

    exported = cv2.resize(apply_tone(full, settings, base_curve=True), (900, 600), interpolation=cv2.INTER_AREA)
    preview = apply_tone(small, settings, base_curve=True)

    assert np.abs(_encode(exported) - _encode(preview)).max() < 0.02
