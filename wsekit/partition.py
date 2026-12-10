"""Block partitioning helpers shared by the model and the SDK host scripts."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


def split_sizes(n: int, parts: int) -> List[int]:
    """Sizes of ``parts`` near-equal contiguous chunks of ``n`` (larger first)."""
    if parts < 1 or parts > n:
        raise ValueError(f"cannot split {n} into {parts} non-empty parts")
    q, r = divmod(n, parts)
    return [q + 1 if i < r else q for i in range(parts)]


def bounds(n: int, parts: int) -> List[Tuple[int, int]]:
    out, lo = [], 0
    for s in split_sizes(n, parts):
        out.append((lo, lo + s))
        lo += s
    return out


def blocks(a: np.ndarray, row_parts: int, col_parts: int):
    """2D block view: blocks[i][j] is the (i, j) tile of ``a``."""
    rb, cb = bounds(a.shape[0], row_parts), bounds(a.shape[1], col_parts)
    return [[a[r0:r1, c0:c1] for (c0, c1) in cb] for (r0, r1) in rb]


def to_pe_major(a: np.ndarray, ph: int, pw: int, col_major: bool = True
                ) -> np.ndarray:
    """Pack a matrix into the per-PE layout the CSL kernels expect.

    Returns an array of shape (ph, pw, tile_elems). Requires even splits,
    since CSL tile sizes are compile-time constants.
    """
    M, N = a.shape
    if M % ph or N % pw:
        raise ValueError("CSL layout needs M % ph == 0 and N % pw == 0")
    mt, nt = M // ph, N // pw
    t = a.reshape(ph, mt, pw, nt).transpose(0, 2, 1, 3)  # ph, pw, mt, nt
    if col_major:
        t = t.transpose(0, 1, 3, 2)
    return np.ascontiguousarray(t).reshape(ph, pw, mt * nt)


def mesh_shapes(max_rows: int, max_cols: int, total: int | None = None):
    """All (rows, cols) mesh shapes within limits (optionally with r*c=total)."""
    for r in range(1, max_rows + 1):
        for c in range(1, max_cols + 1):
            if total is None or r * c == total:
                yield (r, c)
