"""Fit `core/profile.npz` to photos developed in Lightroom.

    .venv/bin/python -m tools.fit_profile <folder of Lightroom JPEGs> <folder of RAWs>

Lightroom writes its slider values into the JPEGs it exports. Given those and the RAW a
JPEG came from, the only unknown left is how strongly each slider acts, which is what
this solves for: it renders every RAW with the JPEG's own settings and adjusts the
numbers until the results match. Whole shooting days are held back to check the fit on
photos it has never seen. Only ever reads the photos.
"""
from __future__ import annotations

import argparse
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from core import develop_engine as engine
from core.lens_profile import FALLOFF_KNOTS, at, bend, falloff_gain, falloff_position
from core.lightroom_xmp import read_lightroom_settings
from core.raw_loader import load_raw_wide
from core.formats import RAW_SUFFIXES
from core.scanner import find_photos, read_metadata

_FIT_LONG_EDGE = 600
# Settings that only ever appear together in presets can't be told apart by a fit: it once
# decided that raising Saturation removes colour. These keep their designed values.
_NOT_FITTED = ("band_centres", "band_hue", "band_sat_up", "band_sat_down", "saturation_up", "calibration")
_ENOUGH_PATCHES = 60
_CANNOT_MATCH = {"masks", "healing", "crop", "black and white", "vignette"}


def load_pair(job):
    jpeg, raw_path = job
    settings = read_lightroom_settings(jpeg)
    if settings is None or settings.temperature is not None or _CANNOT_MATCH & set(settings.not_supported):
        return None
    if b"Adobe Color" not in Path(jpeg).read_bytes()[:600_000] and b"Enhance" not in Path(jpeg).read_bytes()[:600_000]:
        return None  # a different creative profile, which is a different look
    raw = load_raw_wide(raw_path, half_size=True)
    with Image.open(jpeg) as image:
        target = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    if np.abs(target[::20, ::20] - target[::20, ::20].mean(-1, keepdims=True)).max() < 0.06:
        return None  # black and white
    height, width = target.shape[:2]
    if (width > height) != (raw.rgb.shape[1] > raw.rgb.shape[0]):
        return None
    scale = _FIT_LONG_EDGE / max(width, height)
    size = (round(width * scale), round(height * scale))
    linear = np.where(target <= 0.04045, target / 12.92, ((target + 0.055) / 1.055) ** 2.4).astype(np.float32)
    small = cv2.resize(linear, size, interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
    grey = cv2.resize(grey, (raw.rgb.shape[1], raw.rgb.shape[0]), interpolation=cv2.INTER_AREA)
    red, green, blue = (np.clip(raw.rgb[..., index], 0, 1) ** (1 / 2.2) for index in range(3))
    day = (read_metadata(raw_path).captured_at or str(raw_path))[:10]
    return {
        "name": Path(jpeg).stem,
        "day": day,
        "settings": settings,
        "raw": cv2.resize(raw.rgb, size, interpolation=cv2.INTER_AREA),
        "target": np.where(small <= 0.0031308, small * 12.92, 1.055 * np.maximum(small, 0.0031308) ** (1 / 2.4) - 0.055),
        "lens": (raw.lens_model, raw.focal_length_mm, raw.aperture),
        "bend": measure_shift(grey, green),
        "fringe": (measure_shift(green, red), measure_shift(green, blue)),
    }


def measure_shift(reference, other, window: int = 128) -> np.ndarray:
    """How far detail in `other` sits from the same detail in `reference`, in patches over
    the frame. Rows of (squared radius, outward shift * radius), radius 1 at the corners."""

    def detail(image):
        image = cv2.GaussianBlur(image, (0, 0), 1)
        image = image - cv2.GaussianBlur(image, (0, 0), 4)
        return image / np.sqrt(cv2.GaussianBlur(image * image, (0, 0), 12) + 1e-6)

    first, second = detail(reference.astype(np.float32)), detail(other.astype(np.float32))
    height, width = first.shape
    half, taper, rows = math.hypot(height, width) / 2, cv2.createHanningWindow((window, window), cv2.CV_32F), []
    for top in range(8, height - window - 8, window):
        for left in range(8, width - window - 8, window):
            patch = np.s_[top : top + window, left : left + window]
            (dx, dy), certainty = cv2.phaseCorrelate(first[patch], second[patch], taper)
            if certainty > 0.25 and max(abs(dx), abs(dy)) < 50:
                x, y = (left + window / 2 - width / 2) / half, (top + window / 2 - height / 2) / half
                rows.append((x * x + y * y, (dx * x + dy * y) / half))
    return np.array(rows, dtype=np.float64).reshape(-1, 2)


def fit_radial(measured, positions, powers: int, tie: float = 0.5) -> np.ndarray:
    """Radial coefficients at each knot, from many photos' shifts. Robust: patches of sky or
    moving water give wild answers, which are weighted out."""
    columns, values = [], []
    for rows, position in zip(measured, positions):
        if len(rows) < _ENOUGH_PATCHES:
            continue  # nearly all blur, whose colour edges say nothing about the lens
        share = np.interp(range(FALLOFF_KNOTS), [position - 1, position, position + 1], [0.0, 1.0, 0.0])
        radial = np.stack([rows[:, 0] ** (power + 1) for power in range(powers)], axis=1)
        columns.append((share[None, :, None] * radial[:, None, :]).reshape(len(rows), -1))
        values.append(rows[:, 1])
    if not columns:
        return np.zeros((FALLOFF_KNOTS, powers), dtype=np.float32)
    system, wanted = np.concatenate(columns), np.concatenate(values)
    # A weak pull toward neighbouring knots fills in the ones no photo was taken at.
    ties = np.zeros(((FALLOFF_KNOTS - 1) * powers, FALLOFF_KNOTS * powers))
    for row in range(len(ties)):
        ties[row, row], ties[row, row + powers] = 1.0, -1.0
    weights = np.ones(len(wanted))
    for _ in range(25):
        left = np.concatenate((system * weights[:, None], ties * tie))
        right = np.concatenate((wanted * weights, np.zeros(len(ties))))
        solved = np.linalg.lstsq(left, right, rcond=None)[0]
        error = wanted - system @ solved
        weights = 1 / np.sqrt(1 + (error / (2 * np.median(np.abs(error)) + 1e-9)) ** 2)
    return solved.reshape(FALLOFF_KNOTS, powers).astype(np.float32)


def fit_lenses(pairs) -> dict[str, dict[str, np.ndarray]]:
    found = {}
    for lens in sorted({pair["lens"][0] for pair in pairs if pair["lens"][0]}):
        shot = [pair for pair in pairs if pair["lens"][0] == lens]
        positions = [falloff_position(*pair["lens"]) for pair in shot]
        fringe = [fit_radial([pair["fringe"][side] for pair in shot], positions, 1, tie=20.0) for side in (0, 1)]
        found[lens] = {
            "distortion": fit_radial([pair["bend"] for pair in shot], positions, 3),
            "fringe": np.concatenate(fringe, axis=1),
        }
        corner = math.hypot(3000, 2000)
        print(f"{lens}: {len(shot)} photos, distortion {np.round(found[lens]['distortion'], 4).tolist()}, "
              f"red/blue fringe at the corner {np.round(found[lens]['fringe'] * corner, 2).tolist()} px")
    return found


def find_pairs(jpegs: Path, raws: Path):
    by_stem = {path.stem: path for path in find_photos(raws) if path.suffix.lower() in RAW_SUFFIXES}
    for path in sorted(jpegs.rglob("*.jpg")):
        found = re.search(rb'crs:RawFileName="([^"]*)\.\w+"', path.read_bytes()[:600_000])
        if found and found[1].decode() in by_stem:
            yield str(path), str(by_stem[found[1].decode()])


def render_pair(pair, params, falloff):
    image = pair["raw_t"]
    if pair["lens"][0] in falloff:
        image = image * falloff_gain(image, falloff[pair["lens"][0]], falloff_position(*pair["lens"]))[..., None]
    return engine.render(image, pair["settings"].tone, pair["settings"].look, params)


def delta_e(rendered, target) -> float:
    """Mean CIEDE2000-ish distance (plain CIE76 in Lab): about 2 is just noticeable side by side."""
    labs = [cv2.cvtColor(x.detach().clamp(0, 1).cpu().numpy().astype(np.float32), cv2.COLOR_RGB2LAB) for x in (rendered, target)]
    return float(np.linalg.norm(labs[0] - labs[1], axis=-1).mean())


def roughness(params) -> torch.Tensor:
    """Penalty for wiggly curves and tables, so gaps in the data are filled smoothly."""
    total = 0.0
    for name in ("base_slope", "curve_slope", "region_slope"):
        total = total + params[name].diff(n=2, dim=-1).square().mean() * 0.3
    total = total + (params["curve_slope"].square().mean() + params["region_slope"].square().mean()) * 2e-4
    for name in ("curve_slope", "curve_mid", "region_slope", "region_mid"):
        # Without evidence for one direction, assume it mirrors the other.
        total = total + (params[name][0] - params[name][1]).square().mean() * 2e-3
    lut = params["lut"]
    for axis in (1, 2, 3):
        total = total + lut.diff(n=2, dim=axis).square().mean() * 0.5
    total = total + lut.square().mean() * 2e-3
    start = {k: torch.from_numpy(v).to(lut.device) for k, v in engine.default_params().items()}
    for name in ("band_lum", "grade", "clarity", "vibrance"):
        total = total + (params[name] - start[name]).square().mean() * 2e-2
    return total


def fit(pairs, device: str, epochs: int):
    params = {k: torch.from_numpy(v).to(device).requires_grad_() for k, v in engine.default_params().items()}
    lenses = sorted({pair["lens"][0] for pair in pairs if pair["lens"][0]})
    falloff = {lens: torch.zeros(FALLOFF_KNOTS, 2, device=device, requires_grad=True) for lens in lenses}
    for name in _NOT_FITTED:
        params[name].requires_grad_(False)
    slow = [params["lut"], *falloff.values()]
    fast = [p for p in params.values() if p.requires_grad and p is not params["lut"]]
    optimiser = torch.optim.Adam([{"params": fast, "lr": 0.02}, {"params": slow, "lr": 0.005}])
    batch = 6
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=[0.03, 0.008], total_steps=epochs * -(-len(pairs) // batch)
    )
    order = np.random.default_rng(0)
    for epoch in range(epochs):
        shuffled, running = order.permutation(len(pairs)), 0.0
        for start in range(0, len(pairs), batch):
            chosen = shuffled[start : start + batch]
            optimiser.zero_grad()
            for index in chosen:
                pair = pairs[index]
                error = (render_pair(pair, params, falloff) - pair["target_t"]).abs()
                loss = (error.mean() + 0.5 * (error.square() + 1e-8).mean().sqrt()) / len(chosen)
                loss.backward()
                running += float(loss.detach()) * len(chosen)
            roughness(params).backward()
            optimiser.step()
            schedule.step()
        if epoch % 5 == 4:
            print(f"epoch {epoch + 1}: {running / len(pairs):.4f}", flush=True)
    return {k: v.detach() for k, v in params.items()}, {k: v.detach() for k, v in falloff.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jpegs", type=Path)
    parser.add_argument("raws", type=Path)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--hold-out", action="append", default=[], help="a day (YYYY-MM-DD) to always hold back")
    parser.add_argument("--use-all", action="store_true", help="fit every day, once the held-back score is known")
    parser.add_argument("--output", type=Path, default=engine.PROFILE_PATH)
    options = parser.parse_args()

    jobs = list(find_pairs(options.jpegs, options.raws))
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        pairs = [pair for pair in pool.map(load_pair, jobs) if pair]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for pair in pairs:
        pair["raw_t"] = torch.from_numpy(np.ascontiguousarray(pair["raw"], np.float32)).to(device)
        pair["target_t"] = torch.from_numpy(np.ascontiguousarray(pair["target"], np.float32)).to(device)
    days = sorted({pair["day"] for pair in pairs})
    held_days = set() if options.use_all else set(days[::5]) | set(options.hold_out)
    train = [pair for pair in pairs if pair["day"] not in held_days]
    held = [pair for pair in pairs if pair["day"] in held_days]
    print(f"{len(jobs)} pairs found, {len(pairs)} usable; fitting {len(train)}, holding back {len(held)}")

    lenses = fit_lenses(train)
    for pair in pairs:
        if pair["lens"][0] in lenses:
            position = falloff_position(*pair["lens"])
            tables = {name: torch.from_numpy(table).to(device) for name, table in lenses[pair["lens"][0]].items()}
            # Colour is fitted on straightened photos, so that detail lines up. Falloff is
            # solved for with them already straight, a difference too small to matter.
            pair["raw_t"] = bend(pair["raw_t"], at(tables["distortion"], position), at(tables["fringe"], position))
    params, falloff = fit(train, device, options.epochs)
    for label, group in (("fitted", train), ("held back", held)):
        if not group:
            continue
        scores = sorted((delta_e(render_pair(p, params, falloff), p["target_t"]), p["name"]) for p in group)
        values = [score for score, _ in scores]
        print(f"{label}: median {np.median(values):.2f}, worst {[(n, round(s, 1)) for s, n in scores[-4:]]}")
    arrays = {name: value.cpu().numpy() for name, value in params.items()}
    arrays.update({f"falloff:{lens}": value.cpu().numpy() for lens, value in falloff.items()})
    arrays.update({f"{kind}:{lens}": table for lens, tables in lenses.items() for kind, table in tables.items()})
    np.savez_compressed(options.output, **arrays)
    print(f"wrote {options.output}")


if __name__ == "__main__":
    main()
