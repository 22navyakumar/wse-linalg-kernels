"""Distributed GEMV  y = A x + b  on a ph x pw PE mesh.

Layout (matches ``csl/gemv``):
* A is split into ph x pw tiles; PE (i, j) holds A_ij (Mt_i x Nt_j),
  column-major, so the local product is Nt_j column AXPYs of length Mt_i.
* x_j sits on every PE of column j ("preloaded" by the host), or only on
  row 0 and is multicast down each column ("broadcast"; included in time).
* b_i is folded into the partial on column 0.
* Partials y_ij are reduced along each PE row with a ``collectives`` strategy.
"""

from __future__ import annotations

import numpy as np

from ..collectives import line_reduce
from ..fabric import FabricParams, Mesh, Report, finish_report
from ..partition import bounds

WORD = 4


def gemv(A: np.ndarray, x: np.ndarray, b: np.ndarray | None = None,
         mesh_shape=(1, 1), reduce: str = "chain",
         x_source: str = "preloaded",
         params: FabricParams = FabricParams()):
    M, N = A.shape
    ph, pw = mesh_shape
    if b is None:
        b = np.zeros(M, dtype=np.float32)
    A32, x32, b32 = (np.asarray(v, dtype=np.float32) for v in (A, x, b))
    rb, cb = bounds(M, ph), bounds(N, pw)
    mesh = Mesh(ph, pw, params)

    # Optional: x_j enters at row 0 and is multicast down column j.
    if x_source == "broadcast":
        for j, (c0, c1) in enumerate(cb):
            mesh.multicast((0, j), [(i, j) for i in range(ph)], c1 - c0,
                           blocking_send=True)
    elif x_source != "preloaded":
        raise ValueError("x_source must be 'preloaded' or 'broadcast'")

    y = np.empty(M, dtype=np.float32)
    for i, (r0, r1) in enumerate(rb):
        parts = []
        for j, (c0, c1) in enumerate(cb):
            mt, nt = r1 - r0, c1 - c0
            # Column-oriented AXPYs: y += A[:, k] * x[k]
            acc = b32[r0:r1].copy() if j == 0 else np.zeros(mt, np.float32)
            acc += A32[r0:r1, c0:c1] @ x32[c0:c1]
            parts.append(acc)
            mesh.fmac((i, j), mt * nt, n_ops=nt)
        line = [(i, j) for j in range(pw)]
        res, _root = line_reduce(mesh, line, parts, reduce)
        y[r0:r1] = res

    mt_max = max(r1 - r0 for r0, r1 in rb)
    nt_max = max(c1 - c0 for c0, c1 in cb)
    rx_buf = mt_max if reduce in ("bidir", "tree") else 0
    sram = WORD * (mt_max * nt_max + nt_max + mt_max + rx_buf)

    ref = A.astype(np.float64) @ x.astype(np.float64) + b.astype(np.float64)
    cfg = {"M": M, "N": N, "ph": ph, "pw": pw, "reduce": reduce,
           "x_source": x_source}
    return y, finish_report(mesh, "gemv", cfg, 2.0 * M * N, sram, y, ref)
