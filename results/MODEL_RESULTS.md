# Model results (auto-generated)

> Model estimate (wsekit.fabric, uncalibrated defaults) - not measured. Parameters: `{"name": "default-model", "fmac_per_cycle": 1.0, "words_per_cycle": 1.0, "hop_latency": 1.0, "pipe_latency": 4.0, "task_overhead": 20.0, "dsd_overhead": 4.0, "exp_cycles": 12.0, "div_cycles": 8.0, "sram_bytes": 49152, "clock_ghz": 1.0}`

Regenerate with `python -m wsekit.bench report`.

## GEMV 1024x1024, best configurations (<= 64x64 PEs)

| ph | pw | reduce | cycles | flops_per_cycle | max_sram_bytes | utilization |
|---|---|---|---|---|---|---|
| 64 | 64 | bidir | 513 | 4.09e+03 | 1216 | 0.499 |
| 64 | 64 | tree | 605 | 3.47e+03 | 1216 | 0.423 |
| 64 | 64 | chain | 668 | 3.14e+03 | 1152 | 0.383 |
| 64 | 32 | bidir | 753 | 2.79e+03 | 2304 | 0.68 |
| 32 | 64 | bidir | 785 | 2.67e+03 | 2368 | 0.652 |


## GEMM 256^3, best configurations (<= 16x16 PEs)

| ph | pw | kb | nbuf | cycles | flops_per_cycle | max_sram_bytes | utilization |
|---|---|---|---|---|---|---|---|
| 16 | 16 | 4 | 2 | 8.21e+04 | 409 | 4096 | 0.798 |
| 16 | 16 | 8 | 2 | 8.22e+04 | 408 | 5120 | 0.797 |
| 16 | 16 | 16 | 2 | 8.25e+04 | 407 | 7168 | 0.794 |
| 16 | 16 | 32 | 2 | 8.25e+04 | 407 | 11264 | 0.794 |
| 16 | 16 | 8 | 1 | 8.93e+04 | 376 | 4096 | 0.734 |


## Softmax 64x2048, best configurations (<= 16x32 PEs)

| ph | pw | method | reduce | cycles | max_sram_bytes | utilization |
|---|---|---|---|---|---|---|
| 16 | 32 | two_pass | bidir | 5.44e+03 | 1072 | 0.759 |
| 16 | 32 | online | bidir | 5.46e+03 | 1104 | 0.784 |
| 16 | 32 | online | chain | 5.55e+03 | 1104 | 0.772 |
| 16 | 32 | two_pass | tree | 5.58e+03 | 1072 | 0.74 |
| 16 | 32 | two_pass | chain | 5.62e+03 | 1072 | 0.735 |


## Figures

![gemm_panel](figures/gemm_panel.png)

![gemv_reduce_M16](figures/gemv_reduce_M16.png)

![gemv_reduce_M256](figures/gemv_reduce_M256.png)

![gemv_scaling](figures/gemv_scaling.png)

![softmax_methods](figures/softmax_methods.png)
