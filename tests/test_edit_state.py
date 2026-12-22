from core.edit_state import EditState
from core.lens_correction import LensSettings
from core.tone_pipeline import ENGINE_CURRENT, ENGINE_LEGACY, ToneSettings


def test_default_state_round_trips():
    state = EditState()
    assert EditState.from_json(state.to_json()) == state


def test_populated_state_round_trips():
    state = EditState(
        tone=ToneSettings(exposure=1.5, contrast=20.0, highlights=-30.0, shadows=40.0, whites=10.0, blacks=-5.0),
        lens=LensSettings(distortion=25.0, vignetting=-60.0, remove_chromatic_aberration=True),
        denoise_enabled=True,
    )
    assert EditState.from_json(state.to_json()) == state


def test_none_and_empty_json_yield_defaults():
    assert EditState.from_json(None) == EditState()
    assert EditState.from_json("") == EditState()


def test_corrupt_json_yields_defaults_instead_of_raising():
    assert EditState.from_json("{not valid json") == EditState()
    assert EditState.from_json("[1, 2, 3]") == EditState()


def test_missing_keys_fall_back_to_defaults():
    partial = '{"tone": {"exposure": 2.0}}'
    result = EditState.from_json(partial)

    assert result.tone.exposure == 2.0
    assert result.tone.contrast == 0.0  # missing -> default
    assert result.lens == LensSettings()  # whole section missing -> default
    assert result.denoise_enabled is False


def test_unknown_keys_are_ignored():
    forward_compatible = '{"tone": {"exposure": 1.0, "future_slider": 99.0}, "brand_new_section": {}}'
    result = EditState.from_json(forward_compatible)

    assert result.tone.exposure == 1.0
    assert not hasattr(result.tone, "future_slider")


def test_wrong_typed_values_fall_back_to_defaults():
    result = EditState.from_json('{"tone": {"exposure": "not a number"}}')
    assert result.tone.exposure == 0.0


def test_is_default_distinguishes_edited_from_untouched():
    assert EditState().is_default()
    assert not EditState(denoise_enabled=True).is_default()
    assert not EditState(tone=ToneSettings(exposure=0.5)).is_default()


# ---------- tone engine version ----------


def test_edits_saved_before_engines_existed_stay_on_the_legacy_engine():
    for saved in (
        '{"tone": {"exposure": 2.0}}',
        '{"lens": {"vignetting": 20.0}}',
        '{"denoise_enabled": true}',
    ):
        assert EditState.from_json(saved).tone.engine == ENGINE_LEGACY


def test_untouched_photos_move_to_the_current_engine():
    """Merely opening a photo used to save an all-defaults record."""
    assert EditState.from_json('{"tone": {"exposure": 0.0}, "denoise_amount": 0.75}') == EditState()


def test_engine_round_trips():
    for engine in (ENGINE_LEGACY, ENGINE_CURRENT):
        state = EditState(tone=ToneSettings(exposure=1.0, engine=engine))
        assert EditState.from_json(state.to_json()) == state


def test_a_preset_does_not_change_the_photos_engine():
    preset = EditState(tone=ToneSettings(contrast=30.0, engine=ENGINE_LEGACY))
    assert preset.merged_with(EditState()).tone.engine == ENGINE_CURRENT
    legacy_photo = EditState(tone=ToneSettings(engine=ENGINE_LEGACY))
    assert EditState(tone=ToneSettings(contrast=30.0)).merged_with(legacy_photo).tone.engine == ENGINE_LEGACY
