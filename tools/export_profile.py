"""Write the engine's fitted numbers where the Rust version reads them.

    .venv/bin/python -m tools.export_profile

Run it after `tools.fit_profile`. A line of JSON says what is where; the numbers follow it as
32-bit floats, one table after the other.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from core.develop_engine import PROFILE_PATH, default_params

TARGET = Path(__file__).parent.parent / "crates" / "deno-engine" / "src" / "profile.bin"


def packed() -> bytes:
    tables = default_params()
    with np.load(PROFILE_PATH) as stored:
        tables.update({name: stored[name] for name in stored.files})
    index, numbers, start = {}, [], 0
    for name in sorted(tables):
        table = np.ascontiguousarray(tables[name], dtype="<f4")
        index[name] = {"start": start, "shape": table.shape}
        numbers.append(table.tobytes())
        start += table.size
    return json.dumps(index).encode() + b"\n" + b"".join(numbers)


if __name__ == "__main__":
    TARGET.write_bytes(packed())
    print(f"{TARGET}: {TARGET.stat().st_size} bytes")
