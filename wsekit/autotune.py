"""Exhaustive design-space search over kernel configurations on the model.

The search space is small enough (mesh shapes x a few discrete knobs) that a
pruned grid search is exact. Configurations whose per-PE working set exceeds
``params.sram_bytes`` are kept in the output but marked infeasible.
"""

from __future__ import annotations

import csv
import itertools
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np

from .collectives import STRATEGIES
from .fabric import FabricParams
from .kernels import gemm, gemv, softmax


def _shapes(max_rows: int, max_cols: int, pow2: bool = True):
    rs = [2 ** k for k in range(int(np.log2(max_rows)) + 1)] if pow2 \
        else range(1, max_rows + 1)
    cs = [2 ** k for k in range(int(np.log2(max_cols)) + 1)] if pow2 \
        else range(1, max_cols + 1)
    return list(itertools.product(rs, cs))


def search_space(kernel: str, M: int, N: int, K: int | None = None,
                 max_rows: int = 32, max_cols: int = 32) -> List[Dict]:
    shapes = [(r, c) for r, c in _shapes(max_rows, max_cols)
              if r <= M and c <= N and (K is None or max(r, c) <= K)]
    out = []
    if kernel == "gemv":
        for (r, c), red in itertools.product(shapes, STRATEGIES):
            out.append({"mesh_shape": (r, c), "reduce": red})
    elif kernel == "gemm":
        for (r, c), kb, nb in itertools.product(shapes, (4, 8, 16, 32),
                                                (1, 2)):
            out.append({"mesh_shape": (r, c), "kb": kb, "nbuf": nb})
    elif kernel == "softmax":
        for (r, c), m, red in itertools.product(
                shapes, ("two_pass", "online"), STRATEGIES):
            out.append({"mesh_shape": (r, c), "method": m, "reduce": red})
    else:
        raise ValueError(kernel)
    return out


def run_config(kernel: str, M: int, N: int, K: int | None, cfg: Dict,
               params: FabricParams, seed: int = 0):
    rng = np.random.default_rng(seed)
    if kernel == "gemv":
        A = rng.standard_normal((M, N)).astype(np.float32)
        x = rng.standard_normal(N).astype(np.float32)
        b = rng.standard_normal(M).astype(np.float32)
        return gemv(A, x, b, params=params, **cfg)[1]
    if kernel == "gemm":
        A = rng.standard_normal((M, K)).astype(np.float32)
        B = rng.standard_normal((K, N)).astype(np.float32)
        return gemm(A, B, params=params, **cfg)[1]
    X = (3 * rng.standard_normal((M, N))).astype(np.float32)
    return softmax(X, params=params, **cfg)[1]


def autotune(kernel: str, M: int, N: int, K: int | None = None,
             params: FabricParams = FabricParams(), max_rows: int = 32,
             max_cols: int = 32, space: Iterable[Dict] | None = None,
             max_pes: int | None = None) -> List[Dict]:
    """Return one result row per configuration, best (feasible) first."""
    rows = []
    for cfg in (space or search_space(kernel, M, N, K, max_rows, max_cols)):
        r, c = cfg["mesh_shape"]
        if max_pes and r * c > max_pes:
            continue
        rep = run_config(kernel, M, N, K, cfg, params)
        row = rep.row()
        row["pes"] = r * c
        rows.append(row)
    rows.sort(key=lambda d: (not d["sram_ok"], d["cycles"]))
    return rows


def write_csv(rows: List[Dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
