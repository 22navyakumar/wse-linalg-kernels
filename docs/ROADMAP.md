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

## Known SDK-version risks (check these first if compilation fails)
- `@rpc(@get_data_task_id(sys_mod.LAUNCH))`: newer SDKs may not need or allow it.
- Queue setup: on WSE-3, `@initialize_queue` is required (handled in GEMV, but
  check the collectives-based kernels too).
- `<collectives_2d>` import parameters and the `broadcast` /
  `reduce_fadd` / `reduce_fmax` signatures: compare with the SDK's
  `gemm-collectives_2d` example.
- `<math>` f32 exp name (`expf` wrapper in `csl/softmax/pe_program.csl`).
- `@set_dsd_base_addr` usage in `csl/gemm/pe_program.csl`.
