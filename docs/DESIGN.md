# Design

## Machine abstraction

The WSE is a 2D mesh of processing elements (PEs). Each PE has a small
private SRAM (48 KB) and a router linked to its four neighbours. Data moves
as 32-bit *wavelets* on routes ("colors") that are configured statically. A
PE's instructions work on *data structure descriptors* (DSDs), which can
read from memory or straight from a fabric input, and can write to memory or
straight to a fabric output. That is what makes cut-through compute
possible: `@fadds(out_east, in_west, local)` adds a passing stream to local
data and forwards it in a single instruction.

The CUDA analogy breaks down in useful ways:

| CUDA | WSE |
|---|---|
| shared memory and caches between threads | no shared memory; every byte lives in a specific PE's SRAM |
| warp shuffles / atomics for reductions | streams routed through neighbours, combined in flight |
| occupancy, latency hiding through threads | latency hiding through async DSDs (microthreads) and double buffering |
| roofline: FLOPs vs. DRAM bandwidth | per-PE compute vs. per-link bandwidth vs. hop/launch latency |

## Model (`wsekit/fabric.py`)

Each stream is modelled by the times its first and last words pass a point:

* `send`: starts after `task_overhead` and lasts `n / words_per_cycle`.
* `travel`: adds `hops * hop_latency`.
* `relay`: receive, combine and forward. The first word leaves
  `pipe_latency` after it arrives, so a chain of P relays costs about
  `n + P*(hop + pipe)`, not `P*n`. If combining costs more than one cycle
  per word (as with the online-softmax combine), the stream slows to that
  rate.
* `multicast`: router fan-out is free; each destination sees the stream
  after its own hop distance.
* `compute`: `n_ops * dsd_overhead + work`. This term rewards fewer, longer
  vector instructions, so tile aspect ratio matters.
* SRAM: every kernel reports its per-PE working set, and the autotuner
  marks configurations over 48 KB as infeasible.

Not modelled (yet): contention between streams that share a link, input
queue depth limits, memory-bank conflicts, and the start-up cost of the
memcpy infrastructure. Calibrating against simulator measurements shows how
much these matter.

## Kernels

### GEMV
A is split into ph x pw tiles. PE (i, j) computes `A_ij x_j` as Nt
column-AXPYs, and b is folded in on column 0. The partial vectors are reduced
along each PE row:

* **chain**: west→east cut-through. Latency ≈ `Mt + pw*(hop+pipe)`.
* **bidir**: two chains meet in the middle. The middle PE fuses both inputs,
  which roughly halves the hop/pipe term.
* **tree**: recursive halving over log2(pw) rounds. It isn't cut-through,
  so each round pays the full `Mt`. It wins only when the vectors are short
  and per-hop costs dominate.

### GEMM (SUMMA)
C_ij stays on PE (i, j). For each K panel of width kb, the owning column
multicasts its A panel along each row and the owning row multicasts its B
panel down each column. Every PE then does a rank-kb update. Storing A tiles
column-major and B tiles row-major makes every panel contiguous, so each
broadcast is one DSD. With `nbuf=2` the next panel streams in during the
current update. Back-pressure is modelled: a multicast can't start until
every receiver's buffer is free.

### Softmax
Rows of X are spread across PE rows.
* **two_pass**: allreduce max, exp, allreduce sum, scale. Two
  reduce+broadcast rounds of Mt words each.
* **online**: each PE reduces its slice to a pair `(m, s)` of row max and
  sum of `exp(x - m)`. The pairs combine as
  `(m1,s1)⊕(m2,s2) = (max, s1·e^(m1-m) + s2·e^(m2-m))`.
  That is one round of 2·Mt words, but the combine step needs exps and is
  compute-bound. With the default parameters the model favours two_pass,
  and online only catches up when hop and launch latencies dominate.
  Whether the hardware agrees is an open question for the simulator.

## Validation

Every model kernel computes real numerics in the dataflow's own order. The
tests compare all mesh shapes, strategies and knobs against NumPy. They
include uneven tile splits, 1x1 meshes and large-range softmax inputs, which
check numerical stability.
