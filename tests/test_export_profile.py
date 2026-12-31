from tools.export_profile import TARGET, packed


def test_the_rust_version_has_the_current_profile():
    assert TARGET.read_bytes() == packed(), "run `python -m tools.export_profile`"
