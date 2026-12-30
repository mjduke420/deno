"""A web page of 100% crops: the Python version's demosaic beside the Rust version's.

    cargo build --release -p deno-cli
    .venv/bin/python -m tools.demosaic_sheet ~/deno-review/demosaic.html

Both go through the same engine at default settings, so the demosaic is the only difference.
The crops are not chosen by hand: for each photo, the sharpest spot and the spot where the two
versions differ most. Needs the references from `tools.make_reference`.
"""
from __future__ import annotations

import base64
import html
import json
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from core.lens_correction import LensSettings
from core.look_settings import LookSettings
from core.raw_loader import RawImage
from core.rendering import correct_for_lens, render_finished
from core.tone_pipeline import ToneSettings
from tools.make_reference import PHOTOS, REPO, reference_folder

CLI = REPO / "target" / "release" / "deno-cli"
CROP_WIDTH, CROP_HEIGHT = 480, 360
# The rose, sunlight, high ISO, portrait, birds and winter light, and the TG-5.
SHOWN = (0, 1, 2, 7, 9, 10, 12, 13, 14, 15, 17, 18)


def develop(linear: np.ndarray, info: dict) -> np.ndarray:
    raw = RawImage(
        rgb=linear.astype(np.float32) / 65535.0, iso=info["iso"], lens_model=info["lens_model"],
        focal_length_mm=info["focal_length_mm"], aperture=info["aperture"], shutter_speed=None,
        scene_linear=True, wide_gamut=True,
    )  # fmt: skip
    raw = replace(raw, rgb=correct_for_lens(raw.rgb, raw, LensSettings()))
    return render_finished(raw.rgb, raw, LensSettings(), ToneSettings(), LookSettings())


def best_spot(score: np.ndarray, taken: list[tuple[int, int]]) -> tuple[int, int]:
    """Top left corner of the crop with the highest average score, away from those taken."""
    summed = cv2.boxFilter(score, -1, (CROP_WIDTH, CROP_HEIGHT), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
    summed = summed[: score.shape[0] - CROP_HEIGHT, : score.shape[1] - CROP_WIDTH].copy()
    for top, left in taken:
        summed[max(0, top - CROP_HEIGHT) : top + CROP_HEIGHT, max(0, left - CROP_WIDTH) : left + CROP_WIDTH] = -1
    top, left = np.unravel_index(np.argmax(summed), summed.shape)
    return int(top), int(left)


def spots(theirs: np.ndarray, ours: np.ndarray) -> list[tuple[str, tuple[int, int]]]:
    grey = cv2.cvtColor(theirs, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Detail counts only where it stands out from noise, which is much the same everywhere.
    smooth = cv2.GaussianBlur(grey, (0, 0), 1.2)
    detail = np.minimum(np.abs(cv2.Laplacian(smooth, cv2.CV_32F)), 25.0)
    sharpest = best_spot(detail, [])
    change = np.abs(theirs.astype(np.float32) - ours.astype(np.float32)).max(-1)
    return [("Finest detail", sharpest), ("Biggest difference", best_spot(change, [sharpest]))]


def embedded(pixels: np.ndarray) -> str:
    _, data = cv2.imencode(".png", pixels[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 9])
    return "data:image/png;base64," + base64.b64encode(data).decode()


def photo_section(folder: Path, why: str, scratch: Path) -> str:
    info = json.loads((folder / "info.json").read_text())
    decoded = scratch / f"{folder.name}.npy"
    subprocess.run([CLI, "demosaic", info["path"], decoded], check=True, stdout=subprocess.DEVNULL)
    theirs = develop(np.load(folder / "decode_full.npy"), info)
    ours = develop(np.load(decoded), info)
    decoded.unlink()

    height, width = theirs.shape[:2]
    where = 150 / max(height, width)
    small = cv2.resize(theirs, (round(width * where), round(height * where)), interpolation=cv2.INTER_AREA)
    rows = []
    for label, (top, left) in spots(theirs, ours):
        crop = np.s_[top : top + CROP_HEIGHT, left : left + CROP_WIDTH]
        change = float(np.abs(theirs[crop].astype(int) - ours[crop].astype(int)).mean())
        map_ = small.copy()
        corners = [round(value * where) for value in (left, top, left + CROP_WIDTH, top + CROP_HEIGHT)]
        cv2.rectangle(map_, corners[:2], corners[2:], (255, 60, 60), 2)
        rows.append(f"""
  <div class="row">
    <div class="where"><img src="{embedded(map_)}" alt="Where the crop is"><b>{label}</b>
      <span>differs by {change:.1f} of 255 on average</span></div>
    <figure><figcaption>Python, today</figcaption><div class="view"><img src="{embedded(theirs[crop])}"></div></figure>
    <figure><figcaption>Rust, new</figcaption><div class="view"><img src="{embedded(ours[crop])}"></div></figure>
  </div>""")
    lens = info["lens_model"] or "Olympus TG-5"
    title = f"{Path(info['path']).name}: {why}"
    return f"""<section>
  <h2>{html.escape(title)}</h2>
  <p>{html.escape(lens)}, ISO {info["iso"]:.0f}</p>{"".join(rows)}
</section>
"""


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    out = Path(sys.argv[1]).expanduser()
    reasons = [entry["why"] for entry in json.loads(PHOTOS.read_text())]
    folders = sorted(path for path in reference_folder().iterdir() if path.is_dir())
    sections = []
    with tempfile.TemporaryDirectory() as scratch:
        for index in SHOWN:
            sections.append(photo_section(folders[index], reasons[index], Path(scratch)))
            print(folders[index].name, flush=True)
    page = (Path(__file__).parent / "demosaic_sheet.html").read_text().replace("<!-- photos -->", "".join(sections))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page)
    print(f"{out}, {out.stat().st_size / 1e6:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
