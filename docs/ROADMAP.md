# Roadmap

Time estimates are rough; tick items off as they land.

## Day 1: environment and CSL fundamentals (3–5 h)
- [ ] Request SDK access (docs/SETUP.md)
- [ ] Install SDK on an x86 Linux machine; run an official tutorial
- [x] Mesh model + tests run without the SDK
- [ ] `csl/gemv/commands.sh 2 2 8 8` compiles and passes

## Day 2: GEMV (4–6 h)
- [x] Chain-reduction GEMV in CSL (checkerboard colors, cut-through `@fadds`)
- [x] Host script: layout, correctness check, on-PE timestamps, CSV recording
- [ ] Measured sweep: pw ∈ {1,2,4,8}, ph ∈ {1,2,4}, Mt/Nt ∈ {16,32,64}
- [ ] CSL bidirectional reduction (the model predicts it wins for long rows)

## Day 3: GEMM (5–7 h)
- [x] SUMMA in CSL with `<collectives_2d>`, panel width `kb`, nbuf ∈ {1,2}
- [ ] Measured kb sweep, single vs. double buffer
- [ ] Rectangular meshes in CSL (supported in the model already)

## Day 4: softmax and reductions (4–6 h)
- [x] Two-pass softmax in CSL
- [ ] Online (fused max/sum) softmax in CSL: needs a custom chain reduction
      with a pair-combine, since collectives only offer fixed ops
- [ ] Compare measured vs. model for both methods

## Day 5: performance optimization (4–6 h)
- [ ] Calibrate the model: `python -m wsekit.calibrate results/measured/measured.csv`
- [ ] Report model-vs-measured error per kernel; explain the outliers
- [ ] Optimise the slowest measured phase (e.g. unroll the inner loops,
      tune DSD lengths, overlap reductions with compute)

## Day 6–7: autotuning, testing, documentation (5–10 h)
- [x] Autotuner + CLI + figures
- [ ] Re-run `wsekit.bench report` with calibrated parameters
- [ ] Write the technical report (results/REPORT.md) using measured numbers only

## SDK 2.10 notes (check these first if compilation fails)
The kernels were ported to SDK 2.10 using only APIs that appear in the
official 2.10 examples (github.com/Cerebras/sdk-examples):
- `param memcpy_params;` / `param c2d_params;` (untyped): `comptime_struct`
  was removed in 2.10.
- Fabric queues are initialized explicitly with `@initialize_queue`
  (automatic input-queue initialization was removed in 2.10). On WSE-3,
  `fabout_dsd` takes its color from the queue, not `.fabric_color`.
- No `@rpc(...LAUNCH)` line: 2.10 examples export the function and the host
  calls `runner.launch(...)`.
- Collectives: `broadcast`, `gather`, `reduce_fadds` (as in the examples).
  Softmax computes the row max with gather + local max, since no
  max-reduce appears in the examples.

Still unverified, because the docs site could not be reached from the
machine where the port was written:
- `<math>` exp name: `math.exp_f32` in `csl/softmax/pe_program.csl` (single
  `expf` wrapper; `sqrt_f32` is confirmed in the examples).
- Pointer-to-element casts `@ptrcast([*]f32, &A_tile[off])` in
  `csl/gemm/pe_program.csl` (the 25-pt-stencil example uses the 2D form).
