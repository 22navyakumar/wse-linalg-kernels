# wse-linalg-kernels

Distributed linear-algebra kernels for the **Cerebras Wafer-Scale Engine**,
written in CSL, plus a Python toolkit (`wsekit`) for modelling, autotuning
and calibrating them.

| Kernel | Algorithm | Design knobs explored |
|---|---|---|
| GEMV `y = Ax + b` | 2D tiling, cut-through row reduction | mesh shape, reduction (chain / bidirectional / tree), x preloaded vs. broadcast |
| GEMM `C = AB` | SUMMA with row/column multicast | mesh shape, panel width `kb`, single vs. double buffering |
| Softmax (row-wise) | numerically stable, distributed max/sum | two-pass vs. online (fused max+sum) reduction, reduction strategy |

## Status: read this first

| Part | State |
|---|---|
| `wsekit` model, autotuner, calibration | Runs anywhere. 105 tests check every kernel and configuration against NumPy. |
| `csl/` kernels and host scripts | Targets SDK 2.10 (ported using the official 2.10 examples). **Not yet compiled or run**: the SDK needs approved access ([docs/SETUP.md](docs/SETUP.md)). |
| Performance numbers | Every number in `results/` so far comes from the **model**, not from measurement. Measured simulator cycles go in `results/measured/`. |

None of the numbers in this repo are measured performance claims. The
workflow is built to replace model estimates with measurements:

```
csl/<kernel>/commands.sh  ->  results/measured/measured.csv   (SDK simulator cycles)
python -m wsekit.calibrate results/measured/measured.csv      (fit model params)
python -m wsekit.bench --params results/calibrated_params.json report
```

## Why a model?

On a spatial dataflow machine, the data layout and the communication pattern
are the program. Choices such as reducing along a chain or a tree, the SUMMA
panel width, or whether double buffering is worth the extra SRAM depend on
latency/bandwidth trade-offs that you can reason about analytically.

`wsekit.fabric` is a small latency/bandwidth model of a PE mesh. It models
cut-through streams, multicast, per-instruction overheads and the 48 KB PE
SRAM limit, and it runs the real numerics in the order the dataflow would.
The model lets you:

1. search thousands of configurations in seconds, then confirm only the
   most promising ones on the (slow) cycle-accurate simulator, and
2. find where the model and the simulator disagree, which points at the
   hardware behaviour the model leaves out (such as link contention and
   queue limits).

## Quick start (no SDK needed)

```bash
pip install -r requirements.txt
python -m pytest -q
python -m wsekit.bench tune gemv --M 1024 --N 1024 --max-rows 64 --max-cols 64
python -m wsekit.bench tune gemm --M 256 --N 256 --K 256 --max-rows 16 --max-cols 16
python -m wsekit.bench report          # sweeps + figures -> results/MODEL_RESULTS.md
```

## With the SDK

```bash
cd csl/gemv    && ./commands.sh 4 4 32 32        # ph pw Mt Nt
cd csl/gemm    && ./commands.sh 4 16 16 16 4 2   # P Mt Kt Nt kb nbuf
cd csl/softmax && ./commands.sh 2 4 16 32        # ph pw Mt Nt
```

Each run checks the result against NumPy, prints the measured cycle count
(from on-PE timestamps) and appends a row to `results/measured/measured.csv`.

## Layout

```
csl/                 CSL kernels (layout.csl, pe_program.csl), host run.py, commands.sh
  common/            timestamp decoding, measurement recording
wsekit/
  fabric.py          mesh timing model (streams, relay, multicast, SRAM)
  collectives.py     chain / bidir / tree reductions + broadcast (numerics + timing)
  kernels/           gemv.py, gemm.py, softmax.py  (same layouts as the CSL)
  autotune.py        design-space search
  calibrate.py       fit model parameters to measured cycles
  bench.py           CLI: tune / report
docs/                SETUP (SDK access + install), DESIGN, ROADMAP
results/             model sweeps and figures (results/measured/ for simulator data)
tests/               pytest suite
```

See [docs/DESIGN.md](docs/DESIGN.md) for the algorithms and model, and
[docs/ROADMAP.md](docs/ROADMAP.md) for the plan and what's left.
