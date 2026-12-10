#!/usr/bin/env cs_python
"""Host program for csl/softmax. Run via commands.sh (needs the SDK)."""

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
for k in ("ph", "pw", "Mt", "Nt"):
    ap.add_argument(f"--{k}", type=int, required=True)
ap.add_argument("--record")
a = ap.parse_args()

ph, pw, Mt, Nt = a.ph, a.pw, a.Mt, a.Nt
M, N = ph * Mt, pw * Nt
X = (4 * np.random.default_rng(0).standard_normal((M, N))).astype(np.float32)

runner = SdkRuntime(a.name, cmaddr=a.cmaddr)
sym = {s: runner.get_id(s) for s in ("X", "time_buf")}
runner.load()
runner.run()
kw = dict(streaming=False, order=MemcpyOrder.ROW_MAJOR,
          data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
runner.memcpy_h2d(sym["X"], to_pe_major(X, ph, pw).ravel(), 0, 0, pw, ph,
                  Mt * Nt, **kw)
runner.launch("main", nonblock=False)
Y_pe = np.zeros(M * N, np.float32)
runner.memcpy_d2h(Y_pe, sym["X"], 0, 0, pw, ph, Mt * Nt, **kw)
tbuf = np.zeros(ph * pw * 3, np.float32)
runner.memcpy_d2h(tbuf, sym["time_buf"], 0, 0, pw, ph, 3, **kw)
runner.stop()

Y = Y_pe.reshape(ph, pw, Nt, Mt).transpose(0, 3, 1, 2).reshape(M, N)
x64 = X.astype(np.float64)
e = np.exp(x64 - x64.max(axis=1, keepdims=True))
np.testing.assert_allclose(Y, e / e.sum(axis=1, keepdims=True),
                           rtol=1e-4, atol=1e-6)
cycles = kernel_cycles(tbuf.reshape(ph, pw, 3))
print(f"SUCCESS  {M}x{N} mesh={ph}x{pw} cycles={cycles}")
record(a.record, {"kernel": "softmax", "M": M, "N": N, "K": "", "ph": ph,
                  "pw": pw, "reduce": "chain", "kb": "", "nbuf": "",
                  "method": "two_pass", "measured_cycles": cycles})
