#!/usr/bin/env cs_python
"""Host program for csl/gemm (SUMMA). Run via commands.sh (needs the SDK)."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from host_utils import kernel_cycles, record  # noqa: E402
from wsekit.partition import to_pe_major  # noqa: E402

from cerebras.sdk.runtime.sdkruntimepybind import (  # noqa: E402
    MemcpyDataType, MemcpyOrder, SdkRuntime)

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="out")
ap.add_argument("--cmaddr")
for k in ("P", "Mt", "Kt", "Nt", "kb", "nbuf"):
    ap.add_argument(f"--{k}", type=int, required=True)
ap.add_argument("--record")
a = ap.parse_args()

P, Mt, Kt, Nt = a.P, a.Mt, a.Kt, a.Nt
M, K, N = P * Mt, P * Kt, P * Nt
rng = np.random.default_rng(0)
A = rng.standard_normal((M, K)).astype(np.float32)
B = rng.standard_normal((K, N)).astype(np.float32)

A_pe = to_pe_major(A, P, P, col_major=True)    # Mt x Kt tiles, col-major
B_pe = to_pe_major(B, P, P, col_major=False)   # Kt x Nt tiles, row-major

runner = SdkRuntime(a.name, cmaddr=a.cmaddr)
sym = {s: runner.get_id(s) for s in ("A", "B", "C", "time_buf")}
runner.load()
runner.run()
kw = dict(streaming=False, order=MemcpyOrder.ROW_MAJOR,
          data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
runner.memcpy_h2d(sym["A"], A_pe.ravel(), 0, 0, P, P, Mt * Kt, **kw)
runner.memcpy_h2d(sym["B"], B_pe.ravel(), 0, 0, P, P, Kt * Nt, **kw)
runner.launch("main", nonblock=False)

C_pe = np.zeros(P * P * Mt * Nt, np.float32)
runner.memcpy_d2h(C_pe, sym["C"], 0, 0, P, P, Mt * Nt, **kw)
tbuf = np.zeros(P * P * 3, np.float32)
runner.memcpy_d2h(tbuf, sym["time_buf"], 0, 0, P, P, 3, **kw)
runner.stop()

# Tiles come back (py, px, Nt, Mt) because C is column-major per PE.
C = C_pe.reshape(P, P, Nt, Mt).transpose(0, 3, 1, 2).reshape(M, N)
np.testing.assert_allclose(C, A.astype(np.float64) @ B, rtol=1e-3, atol=1e-3)
cycles = kernel_cycles(tbuf.reshape(P, P, 3))
print(f"SUCCESS  {M}x{K}x{N} mesh={P}x{P} kb={a.kb} nbuf={a.nbuf} "
      f"cycles={cycles} flops/cycle={2 * M * N * K / cycles:.2f}")
record(a.record, {"kernel": "gemm", "M": M, "N": N, "K": K, "ph": P,
                  "pw": P, "reduce": "", "kb": a.kb, "nbuf": a.nbuf,
                  "method": "", "measured_cycles": cycles})
