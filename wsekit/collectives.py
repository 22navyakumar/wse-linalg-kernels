"""Reductions and broadcasts along a line (row or column) of PEs.

Each function does two things at once, in the same order:
* functional: combines the numpy partials exactly as the dataflow would, so
  floating-point results reflect the real summation order;
* timing: advances the ``Mesh`` model.

Strategies
----------
chain  Partial results stream from one end to the other. Each PE receives,
       adds its own partial and forwards (cut-through). Root = last PE.
bidir  Two chains run toward the middle PE from both ends, halving the
       number of hops on the critical path. Root = middle PE.
tree   Recursive halving: at step d, PE i (i % 2d == d) sends its whole
       vector d hops to PE i-d. log2(P) steps, no cut-through. Root = first.
"""

from __future__ import annotations

from typing import Callable, List, Sequence, Tuple

import numpy as np

from .fabric import Mesh, PE, Stream

STRATEGIES = ("chain", "bidir", "tree")

Combine = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _chain(mesh: Mesh, line: Sequence[PE], parts: Sequence[np.ndarray],
           combine: Combine, cc: float) -> Tuple[Stream, np.ndarray]:
    """Stream from line[0] through line[1:], each relaying. Returns the stream
    after it left line[-1] (not yet travelled) and the combined value."""
    acc = parts[0]
    n = acc.size
    s = mesh.send(line[0], n)
    for k in range(1, len(line)):
        s = mesh.travel(s, mesh.dist(line[k - 1], line[k]))
        s = mesh.relay(line[k], s, combine_cycles=cc)
        acc = combine(acc, parts[k])
    return s, acc


def line_reduce(mesh: Mesh, line: Sequence[PE], parts: Sequence[np.ndarray],
                strategy: str = "chain", combine: Combine = np.add,
                combine_cycles: float = 0.0) -> Tuple[np.ndarray, PE]:
    """Reduce one partial per PE in ``line``. Returns (result, root PE)."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}")
    P = len(line)
    parts = list(parts)
    if P == 1:
        return parts[0], line[0]
    cc = combine_cycles

    if strategy == "chain":
        s, acc = _chain(mesh, line[:-1], parts[:-1], combine, cc)
        root = line[-1]
        s = mesh.travel(s, mesh.dist(line[-2], root))
        mesh.recv(root, s, combine_cycles=cc)
        return combine(acc, parts[-1]), root

    if strategy == "bidir":
        # Two chains meet at the middle PE, which consumes both fabric inputs
        # in one fused op (e.g. @fadds(y, in_west, in_east)) and adds its own.
        m = P // 2
        root = line[m]
        sw, accw = _chain(mesh, line[:m], parts[:m], combine, cc)
        sw = mesh.travel(sw, mesh.dist(line[m - 1], root))
        streams = [sw]
        result = combine(accw, parts[m])
        if m + 1 < P:
            east = list(range(P - 1, m, -1))
            se, acce = _chain(mesh, [line[i] for i in east],
                              [parts[i] for i in east], combine, cc)
            se = mesh.travel(se, mesh.dist(line[m + 1], root))
            streams.append(se)
            result = combine(result, acce)
        joined = Stream(max(s.t_first for s in streams),
                        max(s.t_last for s in streams), sw.n)
        mesh.recv(root, joined, combine_cycles=cc)
        return result, root

    # tree
    vals = list(parts)
    d = 1
    while d < P:
        for i in range(d, P, 2 * d):
            src, dst = line[i], line[i - d]
            s = mesh.send(src, vals[i].size)
            s = mesh.travel(s, mesh.dist(src, dst))
            mesh.recv(dst, s, combine_cycles=cc)
            vals[i - d] = combine(vals[i - d], vals[i])
        d *= 2
    return vals[0], line[0]


def line_bcast(mesh: Mesh, root: PE, line: Sequence[PE], n: int) -> dict:
    """Multicast ``n`` words from ``root`` to every PE in ``line``."""
    return mesh.multicast(root, line, n, blocking_send=True)


def line_allreduce(mesh: Mesh, line: Sequence[PE],
                   parts: Sequence[np.ndarray], strategy: str = "chain",
                   combine: Combine = np.add,
                   combine_cycles: float = 0.0) -> np.ndarray:
    res, root = line_reduce(mesh, line, parts, strategy, combine,
                            combine_cycles)
    line_bcast(mesh, root, line, res.size)
    return res
