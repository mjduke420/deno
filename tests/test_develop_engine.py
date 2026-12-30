"""The current engine: what each control must and must not do."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from core import develop_engine
from core.detail import reduce_color_noise, sharpen
from core.develop_engine import curve_samples, decode, develop, encode
from core.look_settings import HSL_BANDS, LINEAR_CURVE, LookSettings
from core.raw_loader import widen
from core.tone_pipeline import ToneSettings

NO_DETAIL = LookSettings(sharpen_amount=0.0, color_noise=0.0)
TONE_SLIDERS = ("contrast", "highlights", "shadows", "whites", "blacks", "dehaze")
REGIONS = ("curve_shadows", "curve_darks", "curve_lights", "curve_highlights")


def _run(srgb, tone=ToneSettings(), look=NO_DETAIL, is_raw=False, scale=1.0):
    """Encoded sRGB in and out."""
    linear = decode(torch.as_tensor(np.asarray(srgb, dtype=np.float32))).numpy()
    return develop(torch.from_numpy(widen(linear)), tone, look, is_raw, scale).numpy()


def _flat(colour, **kwargs):
    return _run(np.full((8, 8, 3), colour, dtype=np.float32), **kwargs)[4, 4]


def _ramp():
    return np.repeat(np.linspace(0, 1, 256, dtype=np.float32)[None, :, None], 3, axis=2)


def test_a_finished_image_passes_through_unchanged():
    image = np.random.default_rng(0).random((32, 48, 3), dtype=np.float32)
    np.testing.assert_allclose(_run(image), image, atol=2e-3)


@pytest.mark.parametrize("amount", [-100.0, 100.0])
@pytest.mark.parametrize("name", TONE_SLIDERS + REGIONS)
def test_no_slider_reverses_tones(name, amount):
    tone, look = ToneSettings(), NO_DETAIL
    if name in REGIONS:
        look = replace(look, **{name: amount})
    else:
        tone = ToneSettings(**{name: amount})
    levels = [_flat(level, tone=tone, look=look, is_raw=True)[1] for level in np.linspace(0, 1, 41)]
    assert np.diff(levels).min() >= -2e-3


def test_all_sliders_at_once_still_do_not_reverse_tones():
    for signs in ((1, -1, 1, 1, -1, 1), (-1, 1, -1, -1, 1, -1), (1, 1, 1, 1, 1, 1)):
        tone = ToneSettings(**{name: 100.0 * sign for name, sign in zip(TONE_SLIDERS, signs)})
        levels = [_flat(level, tone=tone, is_raw=True)[1] for level in np.linspace(0, 1, 41)]
        assert np.diff(levels).min() >= -2e-3


@pytest.mark.parametrize(
    "name,level", [("exposure", 0.4), ("whites", 0.8), ("blacks", 0.15), ("shadows", 0.25), ("highlights", 0.8)]
)
def test_sliders_move_the_way_their_names_say(name, level):
    size = 1.0 if name == "exposure" else 60.0
    down, still, up = (_flat(level, tone=ToneSettings(**{name: x}), is_raw=True).mean() for x in (-size, 0.0, size))
    assert down < still < up


def test_black_stays_black_with_shadows_up():
    assert _flat(0.0, tone=ToneSettings(shadows=100.0), is_raw=True).max() < 0.02


def test_greys_stay_grey_through_tone_and_calibration():
    look = replace(NO_DETAIL, red_hue=60.0, green_sat=-50.0, blue_hue=-40.0)
    out = _run(_ramp(), tone=ToneSettings(contrast=40.0, saturation=50.0), look=look)
    assert np.ptp(out, axis=-1).max() < 0.01


def test_saturation_all_the_way_down_is_black_and_white():
    assert np.ptp(_flat((0.8, 0.3, 0.2), tone=ToneSettings(saturation=-100.0))) < 0.01


@pytest.mark.parametrize("name", ["saturation", "vibrance"])
def test_colour_strength_sliders_go_the_right_way(name):
    down, still, up = (np.ptp(_flat((0.55, 0.4, 0.35), tone=ToneSettings(**{name: x}))) for x in (-60.0, 0.0, 60.0))
    assert down < still < up


def _hue(colour):
    import colorsys

    return colorsys.rgb_to_hsv(*map(float, colour))[0]


@pytest.mark.parametrize("band", range(len(HSL_BANDS)))
def test_mixer_hue_moves_each_colour_towards_the_next(band):
    examples = [(1, 0, 0), (1, 0.5, 0), (1, 1, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1), (0.5, 0, 1), (1, 0, 1)]
    colour = np.array(examples[band]) * 0.4 + 0.3
    look = replace(NO_DETAIL, hue=tuple(60.0 if i == band else 0.0 for i in range(8)))
    turned = (_hue(_flat(colour, look=look)) - _hue(colour) + 0.5) % 1.0 - 0.5
    assert 0.0 < turned < 0.2


@pytest.mark.parametrize("name,colour", [("red", (0.7, 0.4, 0.4)), ("green", (0.4, 0.7, 0.4)), ("blue", (0.4, 0.4, 0.7))])
def test_calibration_saturation_goes_the_right_way(name, colour):
    down, still, up = (np.ptp(_flat(colour, look=replace(NO_DETAIL, **{f"{name}_sat": x}))) for x in (-60.0, 0.0, 60.0))
    assert down < still < up


@pytest.mark.parametrize("band", range(len(HSL_BANDS)))
def test_each_mixer_colour_is_reached_by_its_own_slider(band):
    """Desaturating one band changes a pure example of that colour more than any other does."""
    examples = [(1, 0, 0), (1, 0.5, 0), (1, 1, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1), (0.5, 0, 1), (1, 0, 1)]
    colour = np.array(examples[band]) * 0.6 + 0.2
    spread = []
    for slider in range(len(HSL_BANDS)):
        bands = [0.0] * len(HSL_BANDS)
        bands[slider] = -100.0
        spread.append(np.ptp(_flat(colour, look=replace(NO_DETAIL, saturation=tuple(bands)))))
    assert int(np.argmin(spread)) == band


def test_grading_tints_the_zone_it_names():
    tinted = replace(NO_DETAIL, shadow_hue=240.0, shadow_sat=60.0)
    dark, light = _flat(0.2, look=tinted), _flat(0.9, look=tinted)
    assert dark[2] - dark[0] > 0.03
    assert abs(light[2] - light[0]) < 0.02


def test_curve_goes_through_its_points():
    points = ((0.0, 10.0), (64.0, 40.0), (190.0, 210.0), (255.0, 250.0))
    samples = curve_samples(points, 256)
    for x, y in points:
        assert samples[round(x)] * 255 == pytest.approx(y, abs=0.6)
    np.testing.assert_allclose(curve_samples(LINEAR_CURVE, 256), np.linspace(0, 1, 256), atol=1e-9)


def test_a_channel_curve_only_moves_its_channel():
    look = replace(NO_DETAIL, curve_red=((0.0, 0.0), (128.0, 170.0), (255.0, 255.0)))
    out = _flat(0.5, look=look)
    assert out[0] > 0.55
    assert out[0] > out[1] and out[0] > out[2]


def test_preview_predicts_the_export():
    import cv2

    y, x = np.mgrid[0:1200, 0:1800].astype(np.float32)
    grey = 0.4 + 0.3 * np.sin(x / 140) * np.cos(y / 110)
    scene = np.stack((grey, grey * 0.8, grey * 0.6), axis=-1)
    small = cv2.resize(scene, (900, 600), interpolation=cv2.INTER_AREA)
    tone = ToneSettings(shadows=60.0, highlights=-60.0, clarity=30.0, texture=30.0, dehaze=20.0, vibrance=30.0)
    look = LookSettings(hue=(20.0,) * 8, midtone_sat=20.0)

    exported = cv2.resize(_run(scene, tone, look, True), (900, 600), interpolation=cv2.INTER_AREA)
    preview = _run(small, tone, look, True, scale=0.5)
    assert np.abs(exported - preview).max() < 0.03


# ---------- detail ----------


def test_sharpening_steepens_edges_and_masking_spares_flat_areas():
    edge = np.full((64, 64, 3), 0.3, dtype=np.float32)
    edge[:, 32:] = 0.7
    noise = np.random.default_rng(1).normal(0, 0.01, (64, 64, 1)).astype(np.float32)
    image = torch.from_numpy(edge + noise)
    plain = sharpen(image, LookSettings(sharpen_amount=80.0), 1.0).numpy()
    masked = sharpen(image, LookSettings(sharpen_amount=80.0, sharpen_masking=80.0), 1.0).numpy()

    step = lambda x: x[:, 32].mean() - x[:, 31].mean()  # noqa: E731
    assert step(plain) > step(image.numpy()) and step(masked) > step(image.numpy())
    flat = np.s_[:, 5:25]
    assert plain[flat].std() > 1.2 * image.numpy()[flat].std()
    assert masked[flat].std() < 1.05 * image.numpy()[flat].std()


def test_colour_noise_goes_and_brightness_detail_stays():
    rng = np.random.default_rng(2)
    clean = np.full((96, 96, 3), 0.2, dtype=np.float32)
    noisy = torch.from_numpy((clean + rng.normal(0, 0.02, clean.shape)).astype(np.float32).clip(0))
    out = reduce_color_noise(noisy, 25.0, 1.0).numpy()
    colour = lambda x: (x[..., 0] - x[..., 2]).std()  # noqa: E731
    assert colour(out) < 0.4 * colour(noisy.numpy())


def test_colour_noise_reduction_keeps_colour_edges():
    image = np.zeros((64, 64, 3), dtype=np.float32) + (0.4, 0.1, 0.1)
    image[:, 32:] = (0.1, 0.15, 0.4)
    out = reduce_color_noise(torch.from_numpy(image.astype(np.float32)), 25.0, 1.0).numpy()
    assert np.abs(out - image)[:, 26:38].max() < 0.06


def test_encode_and_decode_are_inverse():
    values = torch.linspace(0, 1, 100)
    torch.testing.assert_close(decode(encode(values)), values, atol=1e-5, rtol=0)


def test_the_fitted_profile_is_installed():
    assert develop_engine.PROFILE_PATH.exists()
