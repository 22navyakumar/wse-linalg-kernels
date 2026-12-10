import numpy as np
import pytest

from wsekit import FabricParams, gemm, gemv, softmax
from wsekit.autotune import autotune
from wsekit.calibrate import fit, loss
from wsekit.collectives import STRATEGIES, line_reduce
from wsekit.fabric import Mesh
from wsekit.partition import bounds, split_sizes, to_pe_major

RNG = np.random.default_rng(1234)
SHAPES = [(1, 1), (1, 3), (3, 1), (2, 2), (3, 5), (4, 8)]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("reduce", STRATEGIES)
@pytest.mark.parametrize("x_source", ["preloaded", "broadcast"])
def test_gemv_matches_numpy(shape, reduce, x_source):
    A = RNG.standard_normal((37, 53))
    x, b = RNG.standard_normal(53), RNG.standard_normal(37)
    y, rep = gemv(A, x, b, shape, reduce, x_source)
    np.testing.assert_allclose(y, A @ x + b, rtol=1e-4, atol=1e-4)
    assert rep.cycles > 0 and rep.rel_err < 1e-5


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("kb,nbuf", [(1, 1), (3, 2), (8, 2), (64, 1)])
def test_gemm_matches_numpy(shape, kb, nbuf):
    A, B = RNG.standard_normal((19, 23)), RNG.standard_normal((23, 17))
    C, rep = gemm(A, B, shape, kb, nbuf)
    np.testing.assert_allclose(C, A @ B, rtol=1e-4, atol=1e-4)
    assert rep.fmacs == pytest.approx(19 * 23 * 17)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("method", ["two_pass", "online"])
@pytest.mark.parametrize("reduce", STRATEGIES)
def test_softmax_matches_numpy(shape, method, reduce):
    X = 10 * RNG.standard_normal((11, 40))  # large range: stability matters
    Y, rep = softmax(X, shape, method, reduce)
    e = np.exp(X - X.max(axis=1, keepdims=True))
    np.testing.assert_allclose(Y, e / e.sum(axis=1, keepdims=True),
                               rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(Y.sum(axis=1), 1.0, rtol=1e-5)


def test_double_buffering_never_slower():
    A, B = RNG.standard_normal((128, 128)), RNG.standard_normal((128, 128))
    for kb in (4, 16):
        t1 = gemm(A, B, (4, 4), kb, 1)[1].cycles
        t2 = gemm(A, B, (4, 4), kb, 2)[1].cycles
        assert t2 <= t1


def test_more_pes_reduce_compute_bound_gemv_time():
    A, x = RNG.standard_normal((512, 512)), RNG.standard_normal(512)
    t = [gemv(A, x, None, (k, k))[1].cycles for k in (1, 2, 4, 8)]
    assert all(a > b for a, b in zip(t, t[1:]))


def test_chain_is_pipelined_not_store_and_forward():
    """A chain over P PEs must cost ~ n + P*latency, not P*n."""
    p = FabricParams()
    n, P = 1000, 32
    mesh = Mesh(1, P, p)
    parts = [np.ones(n, np.float32)] * P
    res, root = line_reduce(mesh, [(0, j) for j in range(P)], parts, "chain")
    assert root == (0, P - 1) and np.all(res == P)
    assert mesh.makespan() < 2 * n + P * (p.pipe_latency + p.hop_latency
                                          + p.task_overhead)


def test_sram_flagging():
    A, x = np.ones((1024, 1024)), np.ones(1024)
    assert not gemv(A, x, None, (1, 1))[1].sram_ok
    assert gemv(A, x, None, (32, 32))[1].sram_ok


def test_partition_helpers():
    assert split_sizes(10, 3) == [4, 3, 3]
    assert bounds(10, 3) == [(0, 4), (4, 7), (7, 10)]
    a = np.arange(24, dtype=np.float32).reshape(4, 6)
    t = to_pe_major(a, 2, 3, col_major=True)
    assert t.shape == (2, 3, 4)
    np.testing.assert_array_equal(t[1, 2], a[2:4, 4:6].T.ravel())
    with pytest.raises(ValueError):
        to_pe_major(a, 3, 3)


def test_autotune_orders_feasible_first():
    rows = autotune("gemv", 256, 256, max_rows=8, max_cols=8)
    oks = [r["sram_ok"] for r in rows]
    assert oks == sorted(oks, reverse=True)
    feas = [r["cycles"] for r in rows if r["sram_ok"]]
    assert feas == sorted(feas)


def test_calibration_recovers_parameter():
    truth = FabricParams(task_overhead=55.0)
    from wsekit.autotune import run_config
    rows = []
    for pw in (2, 8, 32):
        for red in ("chain", "tree"):
            cyc = run_config("gemv", 32, 64 * pw, None,
                             {"mesh_shape": (1, pw), "reduce": red},
                             truth).cycles
            rows.append({"kernel": "gemv", "M": 32, "N": 64 * pw, "ph": 1,
                         "pw": pw, "reduce": red, "measured_cycles": cyc})
    fitted, l = fit(rows, ["task_overhead"])
    assert l < loss(rows, FabricParams())
    assert fitted.task_overhead == pytest.approx(55.0, rel=0.1)


def _csl_pack(start, end):
    """Mirror of the exit-task packing in csl/*/pe_program.csl."""
    s = [(start >> (16 * k)) & 0xFFFF for k in range(3)]
    e = [(end >> (16 * k)) & 0xFFFF for k in range(3)]
    words = np.array([(s[1] << 16) | s[0], (e[0] << 16) | s[2],
                      (e[2] << 16) | e[1]], dtype=np.uint32)
    return words.view(np.float32)


def test_timestamp_decode_roundtrip():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parents[1] / "csl" / "common"))
    from host_utils import decode_timestamps, kernel_cycles
    pairs = [(0, 1), (123456789012, 123456799999), (2**48 - 10, 2**48 - 1)]
    buf = np.stack([_csl_pack(s, e) for s, e in pairs]).reshape(1, 3, 3)
    st, en = decode_timestamps(buf)
    assert st.ravel().tolist() == [p[0] for p in pairs]
    assert en.ravel().tolist() == [p[1] for p in pairs]
    assert kernel_cycles(buf) == pairs[2][1] - pairs[0][0]


def test_host_tile_layout_roundtrip():
    """The reshape used by csl/gemm/run.py and csl/softmax/run.py to rebuild
    a matrix from column-major per-PE tiles inverts to_pe_major."""
    ph, pw, mt, nt = 3, 4, 5, 2
    C = RNG.standard_normal((ph * mt, pw * nt)).astype(np.float32)
    back = to_pe_major(C, ph, pw).reshape(ph, pw, nt, mt) \
        .transpose(0, 3, 1, 2).reshape(ph * mt, pw * nt)
    np.testing.assert_array_equal(back, C)
