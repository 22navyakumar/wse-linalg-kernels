"""Helpers shared by the SDK host scripts (run under ``cs_python``)."""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def decode_timestamps(time_buf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack the 3 x 32-bit words per PE written by the kernels' exit task.

    ``time_buf`` has shape (h, w, 3) as float32. Returns (start, end) as
    48-bit cycle counters, shape (h, w).
    """
    w = time_buf.astype(np.float32).view(np.uint32).astype(np.uint64)
    lo16 = np.uint64(0xFFFF)
    start = (w[..., 0] & lo16) | ((w[..., 0] >> 16) << 16) \
        | ((w[..., 1] & lo16) << 32)
    end = (w[..., 1] >> 16) | ((w[..., 2] & lo16) << 16) \
        | ((w[..., 2] >> 16) << 32)
    return start.astype(np.int64), end.astype(np.int64)


def kernel_cycles(time_buf: np.ndarray) -> int:
    """Makespan = latest end - earliest start over all PEs.

    Assumes PE timestamp counters are (approximately) synchronised, as in the
    SDK simulator. On hardware, add a fabric-wide sync before timing.
    """
    start, end = decode_timestamps(time_buf)
    return int(end.max() - start.min())


def record(path: str | None, row: dict) -> None:
    """Append one measurement row for ``python -m wsekit.calibrate``."""
    if not path:
        return
    new = not os.path.exists(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
