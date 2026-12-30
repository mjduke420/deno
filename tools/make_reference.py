"""Record what the Python version renders, for the Rust version to be compared against.

    .venv/bin/python -m tools.make_reference            # write everything
    .venv/bin/python -m tools.make_reference --check    # render again, compare, write nothing
    .venv/bin/python -m tools.make_reference --list

Goes to ~/.local/share/deno-reference, or $DENO_REFERENCE. Several GB, so not in git; the
list of photos is (`tests/reference/photos.json`). Only ever reads the photos.

Everything is rendered on the CPU, where the same input gives the same bytes every time.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # before torch is imported anywhere

import argparse
import hashlib
import io
import json
import random
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import rawpy
import torch

from core import detail, develop_engine
from core.edit_state import EditState
from core.lens_correction import LensSettings, apply_lens_correction
from core.look_settings import HSL_BANDS, LookSettings
from core.raw_loader import _trim_to_frame, load_raw_wide
from core.rendering import correct_for_lens, render_finished, to_8bit
from core.tone_pipeline import ToneSettings

REPO = Path(__file__).parent.parent
PHOTOS = REPO / "tests" / "reference" / "photos.json"
LONG_EDGE = 1500
SLIDER_PHOTOS = (0, 3, 12, 17)  # the rose, half blown, portrait zoom, TG-5

# If any of these change, the references are out of date.
_RENDERED_BY = (
    "raw_loader.py", "develop_engine.py", "detail.py", "lens_profile.py", "lens_correction.py",
    "rendering.py", "look_settings.py", "tone_pipeline.py", "profile.npz",
)  # fmt: skip

# Engine functions whose results are saved as a photo passes through them, in this order.
_STAGES = (
    (detail, "reduce_color_noise", "color_noise"),
    (develop_engine, "_calibrate", "white_balance_calibration"),
    (develop_engine, "_apply_profile", "profile"),
    (develop_engine, "_smooth_regions", "regions"),
    (develop_engine, "_local_contrast", "local_contrast"),
    (develop_engine, "_tone_all", "tone_curve"),
    (develop_engine, "_adjust_colour", "colour"),
    (develop_engine, "render", "before_sharpening"),
)

_S_CURVE = ((0.0, 0.0), (64.0, 44.0), (192.0, 214.0), (255.0, 255.0))
_FADED = ((0.0, 30.0), (128.0, 128.0), (255.0, 235.0))


class Store:
    """Writes files, or compares them with the ones written before."""

    def __init__(self, folder: Path, checking: bool):
        self.folder, self.checking = folder, checking
        self.hashes: dict[str, str] = {}
        self.recorded = json.loads((folder / "manifest.json").read_text())["files"] if checking else {}
        self.wrong: list[str] = []

    def save(self, name: str, content: np.ndarray | dict) -> None:
        if isinstance(content, dict):
            data = (json.dumps(content, indent=1) + "\n").encode()
        else:
            buffer = io.BytesIO()
            np.save(buffer, np.ascontiguousarray(content))
            data = buffer.getvalue()
        self.hashes[name] = hashlib.sha256(data).hexdigest()
        target = self.folder / name
        if self.checking:
            on_disk = hashlib.sha256(target.read_bytes()).hexdigest() if target.exists() else None
            if not self.hashes[name] == self.recorded.get(name) == on_disk:
                self.wrong.append(name)
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def reference_folder() -> Path:
    return Path(os.environ.get("DENO_REFERENCE") or Path.home() / ".local" / "share" / "deno-reference")


def photo_list() -> list[Path]:
    return [Path(entry["path"]).expanduser() for entry in json.loads(PHOTOS.read_text())]


def rendered_by() -> dict[str, str]:
    return {name: hashlib.sha256((REPO / "core" / name).read_bytes()).hexdigest() for name in _RENDERED_BY}


def every_adjustment(seed: int) -> EditState:
    """Settings that use every part of the engine at once, different for each photo."""
    rng = random.Random(seed)

    def some(reach: float) -> float:
        return float(rng.choice((-1, 1)) * rng.randint(round(reach * 0.2), round(reach)))

    zones = {
        f"{zone}_{part}": value
        for zone in ("shadow", "midtone", "highlight", "global")
        for part, value in (("hue", float(rng.randrange(360))), ("sat", float(rng.randint(5, 40))), ("lum", some(30)))
    }
    return EditState(
        tone=ToneSettings(
            temperature=float(rng.randint(4500, 7000)), tint=some(20), exposure=some(100) / 100,
            contrast=some(40), highlights=some(90), shadows=some(80), whites=some(40), blacks=some(40),
            clarity=some(40), vibrance=some(50), saturation=some(30), dehaze=some(30), texture=some(40),
        ),
        look=LookSettings(
            curve_shadows=some(30), curve_darks=some(30), curve_lights=some(30), curve_highlights=some(30),
            curve_master=_S_CURVE, curve_red=_FADED, curve_blue=_S_CURVE,
            hue=tuple(some(60) for _ in HSL_BANDS),
            saturation=tuple(some(60) for _ in HSL_BANDS),
            luminance=tuple(some(60) for _ in HSL_BANDS),
            grade_blending=float(rng.randint(10, 90)), grade_balance=some(50), **zones,
            shadow_tint=some(40), red_hue=some(40), red_sat=some(40), green_hue=some(40), green_sat=some(40),
            blue_hue=some(40), blue_sat=some(40),
            sharpen_amount=80.0, sharpen_radius=1.4, sharpen_detail=40.0, sharpen_masking=30.0, color_noise=40.0,
        ),
    )  # fmt: skip


def slider_extremes() -> dict[str, EditState]:
    """Each control on its own, at both ends."""
    plain, found = EditState(), {}

    def add(section: str, name: str, low, high, label: str | None = None, base: EditState = plain) -> None:
        for end, value in (("low", low), ("high", high)):
            changed = replace(getattr(base, section), **{name: value})
            found[f"{label or name}-{end}"] = replace(base, **{section: changed})

    add("tone", "temperature", 2000.0, 12000.0)
    add("tone", "tint", -150.0, 150.0)
    add("tone", "exposure", -5.0, 5.0)
    for name in ("contrast", "highlights", "shadows", "whites", "blacks", "clarity", "vibrance", "saturation",
                 "dehaze", "texture"):  # fmt: skip
        add("tone", name, -100.0, 100.0)
    for name in ("curve_shadows", "curve_darks", "curve_lights", "curve_highlights", "shadow_tint", "red_hue",
                 "red_sat", "green_hue", "green_sat", "blue_hue", "blue_sat"):  # fmt: skip
        add("look", name, -100.0, 100.0)
    for channel in ("master", "red", "green", "blue"):
        add("look", f"curve_{channel}", _FADED, _S_CURVE)
    for part in ("hue", "saturation", "luminance"):
        for band, colour in enumerate(HSL_BANDS):
            ends = [tuple(end if i == band else 0.0 for i in range(len(HSL_BANDS))) for end in (-100.0, 100.0)]
            add("look", part, *ends, label=f"{part}-{colour}")
    for zone in ("shadow", "midtone", "highlight", "global"):
        tinted = replace(plain, look=replace(plain.look, **{f"{zone}_sat": 100.0}))
        add("look", f"{zone}_hue", 40.0, 220.0, base=tinted)
        add("look", f"{zone}_lum", -100.0, 100.0)
    split = replace(plain, look=replace(plain.look, shadow_hue=220.0, shadow_sat=60.0, highlight_hue=40.0,
                                        highlight_sat=60.0))  # fmt: skip
    add("look", "grade_blending", 0.0, 100.0, base=split)
    add("look", "grade_balance", -100.0, 100.0, base=split)
    add("look", "sharpen_amount", 0.0, 150.0)
    strong = replace(plain, look=replace(plain.look, sharpen_amount=150.0, sharpen_radius=3.0))
    add("look", "sharpen_radius", 0.5, 3.0, base=strong)
    add("look", "sharpen_detail", 0.0, 100.0, base=strong)
    add("look", "sharpen_masking", 0.0, 100.0, base=strong)
    add("look", "color_noise", 0.0, 100.0)
    add("lens", "distortion", -100.0, 100.0)
    add("lens", "vignetting", -100.0, 100.0)
    add("lens", "remove_chromatic_aberration", False, True)
    return found


@contextmanager
def recording(stages: list[tuple[str, np.ndarray]]):
    """Note what each stage of the engine returns while a photo is rendered."""
    originals = [(module, function, getattr(module, function)) for module, function, _ in _STAGES]

    def listen(original, label):
        def wrapped(*args, **kwargs):
            result = original(*args, **kwargs)
            stages.append((label, result.numpy().copy()))
            return result

        return wrapped

    try:
        for (module, function, label), (_, _, original) in zip(_STAGES, originals):
            setattr(module, function, listen(original, label))
        yield
    finally:
        for module, function, original in originals:
            setattr(module, function, original)


def develop_small(linear: np.ndarray, edits: EditState, pixel_scale: float) -> np.ndarray:
    image = apply_lens_correction(linear, edits.lens, pixel_scale)
    tensor = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))
    return to_8bit(develop_engine.develop(tensor, edits.tone, edits.look, True, pixel_scale)).numpy()


def record_photo(store: Store, index: int, path: Path) -> None:
    folder = f"{index:02d}_{path.stem}"
    with rawpy.imread(str(path)) as raw:
        sizes = raw.sizes
        decoder = {
            "flip": sizes.flip,
            "black_levels": list(raw.black_level_per_channel),
            "white_level": raw.white_level,
            "camera_whitebalance": list(raw.camera_whitebalance),
            "rgb_xyz_matrix": raw.rgb_xyz_matrix.tolist(),
            "sizes": sizes._asdict(),
        }
    # `load_raw_wide` does not trim half-size decodes: LibRaw halves the sizes it reports once
    # it has made one, and they no longer add up. These were read before.
    half = _trim_to_frame(load_raw_wide(path, half_size=True).rgb, sizes, 2)
    full = load_raw_wide(path)
    height, width = full.rgb.shape[:2]
    scale = LONG_EDGE / max(height, width)
    size = (round(width * scale), round(height * scale))
    if half.shape[:2] != (height // 2, width // 2):
        raise ValueError(f"{path.name}: half-size decode is {half.shape[:2]}, not half of {(height, width)}")
    small = cv2.resize(half, size, interpolation=cv2.INTER_AREA)
    edits = every_adjustment(index)
    store.save(f"{folder}/info.json", {
        "path": str(path), "width": width, "height": height, "pixel_scale": scale,
        "lens_model": full.lens_model, "focal_length_mm": full.focal_length_mm, "aperture": full.aperture,
        "iso": full.iso, "decoder": decoder, "edits": json.loads(edits.to_json()),
    })  # fmt: skip
    store.save(f"{folder}/decode_small.npy", small)
    store.save(f"{folder}/decode_full.npy", np.round(full.rgb * 65535.0).astype(np.uint16))
    store.save(f"{folder}/default_small.npy", develop_small(small, EditState(), scale))

    stages: list[tuple[str, np.ndarray]] = []
    with recording(stages):
        store.save(f"{folder}/edited_small.npy", develop_small(small, edits, scale))
    for number, (label, pixels) in enumerate(stages):
        store.save(f"{folder}/stages/{number:02d}_{label}.npy", pixels)

    straight = correct_for_lens(full.rgb, full, LensSettings())
    store.save(f"{folder}/lens_full.npy", np.round(np.clip(straight, 0, 1) * 65535.0).astype(np.uint16))
    for name, state in (("default", EditState()), ("edited", edits)):
        store.save(f"{folder}/{name}_full.npy", render_finished(straight, full, state.lens, state.tone, state.look))

    if index in SLIDER_PHOTOS:
        record_sliders(store, folder, small, scale)


def keep_photo(store: Store, index: int, path: Path) -> None:
    """For a photo that is no longer there: keep what was recorded, and render again only what
    starts from the recorded decode."""
    folder = f"{index:02d}_{path.stem}"
    for name in json.loads((store.folder / "manifest.json").read_text())["files"]:
        if name.startswith(f"{folder}/"):
            store.hashes[name] = hashlib.sha256((store.folder / name).read_bytes()).hexdigest()
            if store.checking and store.hashes[name] != store.recorded[name]:
                store.wrong.append(name)
    if index in SLIDER_PHOTOS:
        scale = json.loads((store.folder / folder / "info.json").read_text())["pixel_scale"]
        record_sliders(store, folder, np.load(store.folder / folder / "decode_small.npy"), scale)


def record_sliders(store: Store, folder: str, small: np.ndarray, scale: float) -> None:
    for name, state in slider_extremes().items():
        store.save(f"{folder}/sliders/{name}.npy", develop_small(small, state, scale))
        store.save(f"{folder}/sliders/{name}.json", json.loads(state.to_json()))
        if state.lens == LensSettings():
            plain = replace(state, look=replace(state.look, sharpen_amount=0.0, color_noise=0.0))
            store.save(f"{folder}/sliders_no_detail/{name}.npy", develop_small(small, plain, scale))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="render again and compare; writes nothing")
    parser.add_argument("--list", action="store_true", help="show what would be recorded")
    parser.add_argument("--only", type=int, nargs="*", help="photo numbers, for a quicker --check")
    options = parser.parse_args()
    photos, folder = photo_list(), reference_folder()

    if options.list:
        for index, path in enumerate(photos):
            print(f"{index:2d}  {path}{'' if path.exists() else '  MISSING'}")
        print(f"{len(photos)} photos, {len(slider_extremes())} single-control renders for photos {SLIDER_PHOTOS}")
        return 0
    if options.only and not options.check:
        parser.error("--only goes with --check: a partial set would look complete")
    recorded_before = (folder / "manifest.json").exists()
    missing = [str(path) for path in photos if not path.exists()]
    if missing:
        print("These photos are gone:", *missing, sep="\n  ")
        if not recorded_before:
            return 1
        print("Keeping what was recorded of them.")
    if options.check:
        manifest = json.loads((folder / "manifest.json").read_text())
        changed = [name for name, digest in rendered_by().items() if manifest["rendered_by"].get(name) != digest]
        if changed:
            print("The Python engine changed since these were recorded:", ", ".join(changed))

    store = Store(folder, options.check)
    for index, path in enumerate(photos):
        if options.only and index not in options.only:
            continue
        (record_photo if path.exists() else keep_photo)(store, index, path)
        print(f"{index + 1}/{len(photos)}  {path.name}", flush=True)
    if options.check:
        unrendered = set() if options.only else set(store.recorded) - set(store.hashes)
        for name in [*store.wrong, *sorted(unrendered)]:
            print("DIFFERENT:", name)
        print(f"{len(store.hashes)} files compared, {len(store.wrong) + len(unrendered)} different")
        return 1 if store.wrong or unrendered else 0

    manifest = {"rendered_by": rendered_by(), "slider_photos": SLIDER_PHOTOS, "files": store.hashes}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"{len(store.hashes)} files in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
