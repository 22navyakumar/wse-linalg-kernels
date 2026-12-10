"""Distributed row-wise softmax on a ph x pw PE mesh.

X (M x N) is tiled like GEMV: PE (i, j) holds X_ij (Mt_i x Nt_j). Each row of
X is spread over a PE row, so every softmax row needs cross-PE reductions.

Methods
-------
two_pass  Numerically stable textbook version:
          m = allreduce_max(local max); e = exp(x - m);
          s = allreduce_sum(local sum e); y = e / s.
          Two allreduce rounds (each a reduction + broadcast) of Mt words.
online    Single allreduce of (max, sum) pairs, using the online-softmax
          combine  (m1,s1) + (m2,s2) -> (m, s1 e^(m1-m) + s2 e^(m2-m)).
          Half the communication rounds, but the combine needs exps, so the
          reduction stream is compute-bound rather than link-bound.
"""

from __future__ import annotations

import numpy as np

from ..collectives import line_allreduce
from ..fabric import FabricParams, Mesh, finish_report
from ..partition import bounds

WORD = 4


def _pair_combine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a, b are (2, Mt) arrays of (max, sum)."""
    m = np.maximum(a[0], b[0])
    s = a[1] * np.exp(a[0] - m) + b[1] * np.exp(b[0] - m)
    return np.stack([m, s]).astype(np.float32)


def softmax(X: np.ndarray, mesh_shape=(1, 1), method: str = "two_pass",
            reduce: str = "chain", params: FabricParams = FabricParams()):
    M, N = X.shape
    ph, pw = mesh_shape
    X32 = X.astype(np.float32)
    rb, cb = bounds(M, ph), bounds(N, pw)
    mesh = Mesh(ph, pw, params)
    p = params
    Y = np.empty_like(X32)

    for i, (r0, r1) in enumerate(rb):
        mt = r1 - r0
        line = [(i, j) for j in range(pw)]
        tiles = [X32[r0:r1, c0:c1] for (c0, c1) in cb]
        nts = [c1 - c0 for (c0, c1) in cb]

        if method == "two_pass":
            for j, nt in enumerate(nts):
                mesh.compute((i, j), mt * nt, n_ops=nt)          # local max
            gmax = line_allreduce(mesh, line,
                                  [t.max(axis=1) for t in tiles], reduce,
                                  combine=np.maximum)
            exps = []
            for j, (t, nt) in enumerate(zip(tiles, nts)):
                e = np.exp(t - gmax[:, None]).astype(np.float32)
                exps.append(e)
                mesh.compute((i, j), mt * nt * (1 + p.exp_cycles), n_ops=nt)
                mesh.compute((i, j), mt * nt, n_ops=nt)          # local sum
            gsum = line_allreduce(mesh, line,
                                  [e.sum(axis=1, dtype=np.float32)
                                   for e in exps], reduce)
            for j, (e, nt) in enumerate(zip(exps, nts)):
                inv = (1.0 / gsum).astype(np.float32)
                mesh.compute((i, j), mt * p.div_cycles, n_ops=1)
                mesh.compute((i, j), mt * nt, n_ops=nt)          # scale
                c0, c1 = cb[j]
                Y[r0:r1, c0:c1] = e * inv[:, None]

        elif method == "online":
            exps, pairs = [], []
            for j, (t, nt) in enumerate(zip(tiles, nts)):
                m_loc = t.max(axis=1)
                e = np.exp(t - m_loc[:, None]).astype(np.float32)
                exps.append((e, m_loc))
                pairs.append(np.stack([m_loc, e.sum(axis=1,
                                                    dtype=np.float32)]))
                mesh.compute((i, j), mt * nt, n_ops=nt)          # local max
                mesh.compute((i, j), mt * nt * (1 + p.exp_cycles), n_ops=nt)
                mesh.compute((i, j), mt * nt, n_ops=nt)          # local sum
            # Per pair of words: 2 exps + ~4 flops, i.e. half that per word.
            cc = (2 * p.exp_cycles + 4) / 2
            g = line_allreduce(mesh, line, pairs, reduce,
                               combine=_pair_combine, combine_cycles=cc)
            for j, ((e, m_loc), nt) in enumerate(zip(exps, nts)):
                scale = (np.exp(m_loc - g[0]) / g[1]).astype(np.float32)
                mesh.compute((i, j), mt * (p.exp_cycles + p.div_cycles),
                             n_ops=2)
                mesh.compute((i, j), mt * nt, n_ops=nt)
                c0, c1 = cb[j]
                Y[r0:r1, c0:c1] = e * scale[:, None]
        else:
            raise ValueError("method must be 'two_pass' or 'online'")

    mt_max = rb[0][1] - rb[0][0]
    nt_max = cb[0][1] - cb[0][0]
    words_red = 2 * mt_max if method == "online" else mt_max
    sram = WORD * (mt_max * nt_max + 2 * words_red + mt_max)
    x64 = X.astype(np.float64)
    ex = np.exp(x64 - x64.max(axis=1, keepdims=True))
    ref = ex / ex.sum(axis=1, keepdims=True)
    cfg = {"M": M, "N": N, "ph": ph, "pw": pw, "method": method,
           "reduce": reduce}
    # Count exp as one "flop" per element for throughput reporting.
    return Y, finish_report(mesh, "softmax", cfg, 5.0 * M * N, sram, Y, ref)
