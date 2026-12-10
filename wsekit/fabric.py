"""Latency/bandwidth timing model of a 2D mesh of processing elements (PEs).

This is NOT the Cerebras simulator. It is a small analytical model used to
reason about data layouts and communication patterns before (and after)
running real CSL code on the SDK's simulator. Every parameter in
``FabricParams`` is an assumption to be calibrated against measured cycle
counts (see ``wsekit.calibrate``).

Model summary
-------------
* Each PE has a compute timeline (``clock``) and an outgoing-stream timeline
  (``tx_free``).
* Data moves as *streams* of 32-bit words (wavelets). A stream is described by
  the time its first and last word pass a point, so pipelined (cut-through)
  forwarding is modelled: a PE that receives, combines and forwards a vector
  adds only a small pipeline latency, not the full vector length.
* Router fan-out (multicast) is free: one stream can be delivered to many PEs
  along a row or column, as fabric routes allow.
* Link contention between independent streams is NOT modelled; the kernels in
  this package use disjoint links per stream (separate rows/columns/colors).
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Iterable, Optional, Tuple

import numpy as np

PE = Tuple[int, int]  # (row, col)


@dataclass(frozen=True)
class FabricParams:
    """Model parameters (cycles unless noted). All are assumptions."""

    name: str = "default-model"
    fmac_per_cycle: float = 1.0       # fp32 multiply-adds per PE per cycle
    words_per_cycle: float = 1.0      # 32-bit wavelets per cycle per link
    hop_latency: float = 1.0          # cycles per router hop
    pipe_latency: float = 4.0         # receive->combine->send latency in a PE
    task_overhead: float = 20.0       # cost to launch a task / DSD operation
    dsd_overhead: float = 4.0         # per-vector-instruction setup cost
    exp_cycles: float = 12.0          # cycles per fp32 exp (software routine)
    div_cycles: float = 8.0           # cycles per fp32 divide
    sram_bytes: int = 48 * 1024       # local memory per PE
    clock_ghz: float = 1.0            # only used to convert cycles to seconds

    def to_dict(self) -> dict:
        return asdict(self)

    def replace(self, **kw) -> "FabricParams":
        d = self.to_dict()
        d.update(kw)
        return FabricParams(**d)


@dataclass
class Stream:
    """A vector of ``n`` words in flight: times its first/last word pass."""

    t_first: float
    t_last: float
    n: int


@dataclass
class MeshStats:
    word_hops: float = 0.0           # sum over words of links traversed
    words_sent: float = 0.0
    compute_cycles: np.ndarray = field(default=None)  # useful work per PE
    fmacs: float = 0.0


class Mesh:
    def __init__(self, rows: int, cols: int, params: FabricParams):
        if rows < 1 or cols < 1:
            raise ValueError("mesh must be at least 1x1")
        self.rows, self.cols, self.p = rows, cols, params
        self.clock = np.zeros((rows, cols))
        self.tx_free = np.zeros((rows, cols))
        self.stats = MeshStats(compute_cycles=np.zeros((rows, cols)))

    # ------------------------------------------------------------------ basics
    @property
    def period(self) -> float:
        return 1.0 / self.p.words_per_cycle

    def pes(self) -> Iterable[PE]:
        for r in range(self.rows):
            for c in range(self.cols):
                yield (r, c)

    @staticmethod
    def dist(a: PE, b: PE) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def makespan(self) -> float:
        return float(max(self.clock.max(), self.tx_free.max()))

    # ----------------------------------------------------------------- compute
    def compute(self, pe: PE, cycles: float, n_ops: int = 1,
                fmacs: float = 0.0, not_before: float = 0.0) -> float:
        """Run ``n_ops`` vector instructions totalling ``cycles`` of work."""
        start = max(self.clock[pe], not_before)
        cost = n_ops * self.p.dsd_overhead + cycles
        self.clock[pe] = start + cost
        self.stats.compute_cycles[pe] += cycles
        self.stats.fmacs += fmacs
        return self.clock[pe]

    def fmac(self, pe: PE, n_fmacs: float, n_ops: int = 1,
             not_before: float = 0.0) -> float:
        return self.compute(pe, n_fmacs / self.p.fmac_per_cycle, n_ops,
                            fmacs=n_fmacs, not_before=not_before)

    # ----------------------------------------------------------- communication
    def send(self, src: PE, n: int, ready: Optional[float] = None,
             period: Optional[float] = None, blocking: bool = True) -> Stream:
        """Start streaming ``n`` words out of ``src``'s memory.

        ``ready`` is when the data (and every receiver's buffer) is ready;
        defaults to the PE's compute clock. A blocking send occupies the
        compute timeline; a non-blocking one (async DSD on a microthread)
        only occupies the PE's transmit timeline.
        """
        per = max(self.period, period or 0.0)
        t0 = max(self.clock[src] if ready is None else ready,
                 self.tx_free[src]) + self.p.task_overhead
        s = Stream(t0, t0 + n * per, n)
        self.tx_free[src] = s.t_last
        if blocking:
            self.clock[src] = max(self.clock[src], s.t_last)
        self.stats.words_sent += n
        return s

    def travel(self, s: Stream, hops: int) -> Stream:
        self.stats.word_hops += s.n * hops
        d = hops * self.p.hop_latency
        return Stream(s.t_first + d, s.t_last + d, s.n)

    def recv(self, pe: PE, s: Stream, blocking: bool = True,
             not_before: Optional[float] = None,
             combine_cycles: float = 0.0) -> float:
        """Land a stream in ``pe``'s memory (optionally fused with an add).

        Returns the time the last word is stored. A blocking receive advances
        the PE's compute clock; a non-blocking one models an async DSD that
        runs alongside compute.
        """
        base = self.clock[pe] if not_before is None else not_before
        start = base + self.p.task_overhead
        per = max(self.period, combine_cycles)
        done = max(max(start, s.t_first) + s.n * per,
                   s.t_last + self.period)
        if combine_cycles:
            self.stats.compute_cycles[pe] += s.n * combine_cycles
        if blocking:
            self.clock[pe] = max(self.clock[pe], done)
        return done

    def relay(self, pe: PE, s_in: Stream, combine_cycles: float = 0.0
              ) -> Stream:
        """Receive a stream, combine it with local data, forward it on.

        Cut-through: the output starts ``pipe_latency`` after the first input
        word, so a chain of P relays costs ~P*pipe + n, not P*n.
        """
        per = max(self.period, combine_cycles)
        start = max(self.clock[pe], self.tx_free[pe]) + self.p.task_overhead
        t_first = max(start, s_in.t_first) + self.p.pipe_latency
        t_last = max(t_first + s_in.n * per, s_in.t_last + self.p.pipe_latency)
        self.clock[pe] = t_last
        self.tx_free[pe] = t_last
        self.stats.words_sent += s_in.n
        if combine_cycles:
            self.stats.compute_cycles[pe] += s_in.n * combine_cycles
        return Stream(t_first, t_last, s_in.n)

    def multicast(self, src: PE, dsts: Iterable[PE], n: int,
                  ready: Optional[float] = None, blocking_send: bool = False,
                  blocking_recv: bool = True,
                  recv_not_before: Optional[dict] = None) -> dict:
        """Send one stream from ``src`` to every PE in ``dsts`` (router fan-out).

        Returns ``{dst: time data is in dst's memory}``. ``src`` may be in
        ``dsts`` (its copy is local and free).
        """
        dsts = list(dsts)
        others = [d for d in dsts if d != src]
        out = {}
        if src in dsts:
            out[src] = ready if ready is not None else self.clock[src]
        if not others:
            return out
        s = self.send(src, n, ready=ready, blocking=blocking_send)
        # Links used by a row/column multicast tree: span on each side.
        span = 0
        rows = {d[0] for d in others} | {src[0]}
        cols = {d[1] for d in others} | {src[1]}
        span += (max(cols) - min(cols)) + (max(rows) - min(rows))
        self.stats.word_hops += n * span
        for d in others:
            arr = Stream(s.t_first + self.dist(src, d) * self.p.hop_latency,
                         s.t_last + self.dist(src, d) * self.p.hop_latency, n)
            nb = None if recv_not_before is None else recv_not_before.get(d)
            out[d] = self.recv(d, arr, blocking=blocking_recv, not_before=nb)
        return out


@dataclass
class Report:
    """Result of running a kernel on the model."""

    kernel: str
    config: dict
    cycles: float
    fmacs: float
    flops: float
    max_sram_bytes: int
    sram_ok: bool
    word_hops: float
    utilization: float           # mean useful compute / makespan over PEs
    max_abs_err: float = float("nan")
    rel_err: float = float("nan")

    @property
    def seconds(self) -> float:
        return self.cycles / (self.config.get("clock_ghz", 1.0) * 1e9)

    def row(self) -> dict:
        d = {"kernel": self.kernel, **self.config, "cycles": self.cycles,
             "flops": self.flops, "flops_per_cycle": self.flops / self.cycles
             if self.cycles else 0.0, "max_sram_bytes": self.max_sram_bytes,
             "sram_ok": self.sram_ok, "word_hops": self.word_hops,
             "utilization": self.utilization, "rel_err": self.rel_err}
        return d


def finish_report(mesh: Mesh, kernel: str, config: dict, flops: float,
                  sram_bytes: int, out: np.ndarray, ref: np.ndarray) -> Report:
    span = mesh.makespan()
    err = np.abs(out.astype(np.float64) - ref)
    denom = max(np.abs(ref).max(), 1e-30)
    cfg = dict(config)
    cfg.setdefault("clock_ghz", mesh.p.clock_ghz)
    return Report(
        kernel=kernel, config=cfg, cycles=span, fmacs=mesh.stats.fmacs,
        flops=flops, max_sram_bytes=int(sram_bytes),
        sram_ok=sram_bytes <= mesh.p.sram_bytes,
        word_hops=mesh.stats.word_hops,
        utilization=float(mesh.stats.compute_cycles.mean() / span)
        if span else 0.0,
        max_abs_err=float(err.max()), rel_err=float(err.max() / denom))
