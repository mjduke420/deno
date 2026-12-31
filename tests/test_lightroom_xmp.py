from core.edit_state import EditState
from core.lightroom_xmp import (
    as_shot_white_balance,
    parse_lightroom_xmp,
    read_lightroom_settings,
    relative_temperature,
)
from core.look_settings import LINEAR_CURVE, LookSettings
from core.tone_pipeline import ENGINE_CURRENT, NEUTRAL_TEMPERATURE

PACKET = b"""<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:ProcessVersion="15.4"
 crs:RawFileName="IMG_1.CR3" crs:WhiteBalance="As Shot" crs:Temperature="4400" crs:Exposure2012="+0.50"
 crs:Highlights2012="-23" crs:Texture="+23" crs:SaturationAdjustmentGreen="-81" crs:SplitToningShadowHue="39"
 crs:Sharpness="40" crs:HasCrop="True">
<crs:ToneCurvePV2012><rdf:Seq><rdf:li>11, 13</rdf:li><rdf:li>128, 137</rdf:li><rdf:li>255, 255</rdf:li></rdf:Seq></crs:ToneCurvePV2012>
<crs:MaskGroupBasedCorrections><rdf:Seq><rdf:li>x</rdf:li></rdf:Seq></crs:MaskGroupBasedCorrections>
<crs:Look><rdf:Description crs:Name="Adobe Color" crs:Exposure2012="+4"><crs:Parameters><rdf:Description>
<crs:ToneCurvePV2012Red><rdf:Seq><rdf:li>0, 9</rdf:li><rdf:li>255, 9</rdf:li></rdf:Seq></crs:ToneCurvePV2012Red>
</rdf:Description></crs:Parameters></rdf:Description></crs:Look>
</rdf:Description></rdf:RDF></x:xmpmeta>"""


def test_sliders_and_curves_are_read():
    settings = parse_lightroom_xmp(PACKET)
    assert (settings.tone.exposure, settings.tone.highlights, settings.tone.texture) == (0.5, -23.0, 23.0)
    assert settings.look.saturation == (0.0, 0.0, 0.0, -81.0, 0.0, 0.0, 0.0, 0.0)
    assert settings.look.curve_master == ((11.0, 13.0), (128.0, 137.0), (255.0, 255.0))
    assert settings.tone.engine == ENGINE_CURRENT


def test_the_camera_profiles_own_settings_are_not_mistaken_for_the_users():
    assert parse_lightroom_xmp(PACKET).look.curve_red == LINEAR_CURVE


def test_what_cannot_be_carried_over_is_named():
    assert parse_lightroom_xmp(PACKET).not_supported == ("masks", "crop")


def test_as_shot_leaves_white_balance_alone():
    assert parse_lightroom_xmp(PACKET).temperature is None


def test_files_without_settings_give_none(tmp_path):
    plain = tmp_path / "a.jpg"
    plain.write_bytes(b"\xff\xd8 nothing here")
    assert read_lightroom_settings(plain) is None
    assert parse_lightroom_xmp(b"<x:xmpmeta") is None


def test_temperature_is_relative_to_as_shot():
    assert relative_temperature(4400.0, 4400.0) == NEUTRAL_TEMPERATURE
    assert relative_temperature(6000.0, 4400.0) > NEUTRAL_TEMPERATURE > relative_temperature(3500.0, 4400.0)


def test_as_shot_estimate_matches_lightroom():
    kelvin, tint = as_shot_white_balance([2.0, 1.0, 1.408, 1.0])  # Lightroom: 5600, +3
    assert abs(kelvin - 5600) < 100 and abs(tint - 3) < 2


def test_look_settings_survive_the_catalog():
    settings = parse_lightroom_xmp(PACKET)
    state = EditState(tone=settings.tone, look=settings.look)
    assert EditState.from_json(state.to_json()) == state


def test_damaged_look_settings_fall_back_to_defaults():
    broken = {"hue": [1, 2], "curve_red": [[0, 0]], "sharpen_amount": "lots", "unknown": 1, "red_hue": 5}
    assert LookSettings.from_dict(broken) == LookSettings(red_hue=5.0)
