"""Fit FabricParams to cycle counts measured on the Cerebras SDK simulator.

Input: a CSV written by the ``csl/*/run.py`` host scripts (``--record``),
with columns ``kernel, M, N, [K], ph, pw, <knobs...>, measured_cycles``.

The fit minimises mean squared log error between modelled and measured
cycles with a derivative-free coordinate search in log-parameter space, so
it needs nothing beyond numpy. With only a handful of measurements, fit only
the parameters your experiments actually vary (``--fit``).

Usage:
    python -m wsekit.calibrate results/measured.csv \
        --fit task_overhead pipe_latency dsd_overhead
"""

from __future__ import annotations

import argparse
import csv
import json
from typing import Dict, List, Sequence

import numpy as np

from .autotune import run_config
from .fabric import FabricParams

KNOBS = {"gemv": ("reduce",), "gemm": ("kb", "nbuf"),
         "softmax": ("method", "reduce")}
INT_KNOBS = {"kb", "nbuf"}


def load(path: str) -> List[Dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def _predict(rows: Sequence[Dict], params: FabricParams) -> np.ndarray:
    out = []
    for r in rows:
        k = r["kernel"]
        cfg = {"mesh_shape": (int(r["ph"]), int(r["pw"]))}
        for knob in KNOBS[k]:
            if r.get(knob, "") != "":
                cfg[knob] = int(r[knob]) if knob in INT_KNOBS else r[knob]
        K = int(r["K"]) if r.get("K") else None
        out.append(run_config(k, int(r["M"]), int(r["N"]), K, cfg, params)
                   .cycles)
    return np.array(out)


def loss(rows, params) -> float:
    meas = np.array([float(r["measured_cycles"]) for r in rows])
    return float(np.mean((np.log(_predict(rows, params)) - np.log(meas)) ** 2))


def fit(rows: Sequence[Dict], names: Sequence[str],
        params: FabricParams = FabricParams(), iters: int = 40):
    cur = params
    best = loss(rows, cur)
    step = 1.0  # factor of e in log space
    for _ in range(iters):
        improved = False
        for n in names:
            for sgn in (+1, -1):
                v = getattr(cur, n) * float(np.exp(sgn * step))
                cand = cur.replace(**{n: v})
                l = loss(rows, cand)
                if l < best:
                    cur, best, improved = cand, l, True
        if not improved:
            step /= 2
            if step < 1e-3:
                break
    return cur, best


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv")
    ap.add_argument("--fit", nargs="+",
                    default=["task_overhead", "pipe_latency", "dsd_overhead",
                             "fmac_per_cycle"])
    ap.add_argument("--out", default="results/calibrated_params.json")
    a = ap.parse_args(argv)
    rows = load(a.csv)
    p0 = FabricParams()
    print(f"initial MSLE {loss(rows, p0):.4f}")
    p, l = fit(rows, a.fit, p0)
    print(f"fitted  MSLE {l:.4f}")
    d = p.replace(name="calibrated").to_dict()
    with open(a.out, "w") as f:
        json.dump(d, f, indent=2)
    print(json.dumps({k: d[k] for k in a.fit}, indent=2))


if __name__ == "__main__":
    main()
