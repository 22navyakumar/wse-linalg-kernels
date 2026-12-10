"""Distributed GEMM  C = A B  (SUMMA) on a ph x pw PE mesh.

Layout (matches ``csl/gemm``):
* C tile C_ij (Mt_i x Nt_j) lives on PE (i, j).
* A is split by rows into ph blocks and by K into pw chunks: PE (i, j)
  owns A[rows_i, Kchunk_j]. B is split by K into ph chunks and by columns
  into pw blocks: PE (i, j) owns B[Kchunk_i, cols_j].
* For each K-panel of width <= kb: the owner column multicasts its A panel
  along each PE row, the owner row multicasts its B panel down each column,
  and every PE does a rank-kb update.
* ``nbuf`` receive buffers per operand. With nbuf=2 the next panel streams in
  while the current one is used (double buffering); with nbuf=1 the stream
  is back-pressured until the PE finishes computing.
"""

from __future__ import annotations

import numpy as np

from ..fabric import FabricParams, Mesh, finish_report
from ..partition import bounds

WORD = 4


def _panels(K: int, ph: int, pw: int, kb: int):
    cuts = {0, K}
    cuts |= {lo for lo, _ in bounds(K, pw)}
    cuts |= {lo for lo, _ in bounds(K, ph)}
    cuts |= set(range(0, K, kb))
    cuts = sorted(cuts)
    a_owner = bounds(K, pw)
    b_owner = bounds(K, ph)

    def owner(bnds, k):
        for idx, (lo, hi) in enumerate(bnds):
            if lo <= k < hi:
                return idx
        raise AssertionError

    for k0, k1 in zip(cuts[:-1], cuts[1:]):
        # Never exceed kb even when chunk boundaries are sparse.
        for s in range(k0, k1, kb):
            e = min(s + kb, k1)
            yield s, e, owner(a_owner, s), owner(b_owner, s)


def gemm(A: np.ndarray, B: np.ndarray, mesh_shape=(1, 1), kb: int = 8,
         nbuf: int = 2, params: FabricParams = FabricParams()):
    M, K = A.shape
    K2, N = B.shape
    if K != K2:
        raise ValueError("inner dimensions differ")
    if nbuf not in (1, 2):
        raise ValueError("nbuf must be 1 or 2")
    ph, pw = mesh_shape
    if K < max(ph, pw):
        raise ValueError("K must be >= max(ph, pw) for the SUMMA layout")
    A32, B32 = A.astype(np.float32), B.astype(np.float32)
    rb, cb = bounds(M, ph), bounds(N, pw)
    mesh = Mesh(ph, pw, params)
    C = [[np.zeros((r1 - r0, c1 - c0), np.float32) for (c0, c1) in cb]
         for (r0, r1) in rb]
    buf_free = np.zeros((nbuf, ph, pw))

    for t, (k0, k1, a_col, b_row) in enumerate(_panels(K, ph, pw, kb)):
        w = k1 - k0
        slot = t % nbuf
        ready_a = np.zeros((ph, pw))
        ready_b = np.zeros((ph, pw))
        # A panels along rows.
        for i, (r0, r1) in enumerate(rb):
            src = (i, a_col)
            row = [(i, j) for j in range(pw)]
            gate = max(buf_free[slot, i, j] for j in range(pw) if j != a_col) \
                if pw > 1 else 0.0
            arr = mesh.multicast(src, row, (r1 - r0) * w, ready=gate,
                                 blocking_send=False, blocking_recv=False,
                                 recv_not_before={p: buf_free[(slot,) + p]
                                                  for p in row})
            for p, tm in arr.items():
                ready_a[p] = tm
        # B panels down columns.
        for j, (c0, c1) in enumerate(cb):
            src = (b_row, j)
            col = [(i, j) for i in range(ph)]
            gate = max(buf_free[slot, i, j] for i in range(ph) if i != b_row) \
                if ph > 1 else 0.0
            arr = mesh.multicast(src, col, (c1 - c0) * w, ready=gate,
                                 blocking_send=False, blocking_recv=False,
                                 recv_not_before={p: buf_free[(slot,) + p]
                                                  for p in col})
            for p, tm in arr.items():
                ready_b[p] = tm
        # Rank-w updates.
        for i, (r0, r1) in enumerate(rb):
            for j, (c0, c1) in enumerate(cb):
                mt, nt = r1 - r0, c1 - c0
                C[i][j] += A32[r0:r1, k0:k1] @ B32[k0:k1, c0:c1]
                done = mesh.fmac((i, j), mt * nt * w, n_ops=w * nt,
                                 not_before=max(ready_a[i, j], ready_b[i, j]))
                buf_free[slot, i, j] = done

    out = np.block(C)
    mt, nt = rb[0][1] - rb[0][0], cb[0][1] - cb[0][0]
    ka = bounds(K, pw)[0][1]
    kbx = bounds(K, ph)[0][1]
    sram = WORD * (mt * nt + mt * ka + kbx * nt + nbuf * kb * (mt + nt))
    ref = A.astype(np.float64) @ B.astype(np.float64)
    cfg = {"M": M, "N": N, "K": K, "ph": ph, "pw": pw, "kb": kb,
           "nbuf": nbuf}
    return out, finish_report(mesh, "gemm", cfg, 2.0 * M * N * K, sram,
                              out, ref)
