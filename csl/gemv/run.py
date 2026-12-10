#!/usr/bin/env cs_python
"""Host program for csl/gemv. Run via commands.sh (needs the Cerebras SDK).

Loads A, x, b; launches the kernel; checks y against NumPy; reports measured
cycles and, with --record, appends them to a CSV for wsekit.calibrate.
"""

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
ap.add_argument("--name", default="out", help="compiled output directory")
ap.add_argument("--cmaddr", help="IP:port of a CS system; omit to simulate")
ap.add_argument("--ph", type=int, required=True)
ap.add_argument("--pw", type=int, required=True)
ap.add_argument("--Mt", type=int, required=True)
ap.add_argument("--Nt", type=int, required=True)
ap.add_argument("--record", help="CSV to append the measurement to")
args = ap.parse_args()

ph, pw, Mt, Nt = args.ph, args.pw, args.Mt, args.Nt
M, N = ph * Mt, pw * Nt
rng = np.random.default_rng(0)
A = rng.standard_normal((M, N)).astype(np.float32)
x = rng.standard_normal(N).astype(np.float32)
b = rng.standard_normal(M).astype(np.float32)

# Host-side layouts, row-major over (py, px, elems).
A_pe = to_pe_major(A, ph, pw, col_major=True)                    # (ph,pw,Mt*Nt)
x_pe = np.broadcast_to(x.reshape(1, pw, Nt), (ph, pw, Nt)).copy()
y_pe = np.zeros((ph, pw, Mt), np.float32)
y_pe[:, 0, :] = b.reshape(ph, Mt)

runner = SdkRuntime(args.name, cmaddr=args.cmaddr)
sym = {s: runner.get_id(s) for s in ("A", "x", "y", "time_buf")}
runner.load()
runner.run()

kw = dict(streaming=False, order=MemcpyOrder.ROW_MAJOR,
          data_type=MemcpyDataType.MEMCPY_32BIT, nonblock=False)
runner.memcpy_h2d(sym["A"], A_pe.ravel(), 0, 0, pw, ph, Mt * Nt, **kw)
runner.memcpy_h2d(sym["x"], x_pe.ravel(), 0, 0, pw, ph, Nt, **kw)
runner.memcpy_h2d(sym["y"], y_pe.ravel(), 0, 0, pw, ph, Mt, **kw)

runner.launch("compute", nonblock=False)

y_out = np.zeros(ph * Mt, np.float32)
runner.memcpy_d2h(y_out, sym["y"], pw - 1, 0, 1, ph, Mt, **kw)
tbuf = np.zeros(ph * pw * 3, np.float32)
runner.memcpy_d2h(tbuf, sym["time_buf"], 0, 0, pw, ph, 3, **kw)
runner.stop()

ref = A.astype(np.float64) @ x + b
np.testing.assert_allclose(y_out, ref, rtol=1e-4, atol=1e-4)
cycles = kernel_cycles(tbuf.reshape(ph, pw, 3))
print(f"SUCCESS  M={M} N={N} mesh={ph}x{pw}  cycles={cycles}  "
      f"flops/cycle={2 * M * N / cycles:.2f}")
record(args.record, {"kernel": "gemv", "M": M, "N": N, "K": "", "ph": ph,
                     "pw": pw, "reduce": "chain", "kb": "", "nbuf": "",
                     "method": "", "measured_cycles": cycles})
