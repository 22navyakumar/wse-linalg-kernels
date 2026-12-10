"""Benchmark / autotune CLI for the mesh model.

    python -m wsekit.bench tune gemv --M 1024 --N 1024 --max-rows 64 --max-cols 64
    python -m wsekit.bench report            # all sweeps + figures + summary

Every number this produces is a MODEL ESTIMATE from ``wsekit.fabric`` with the
given (default or calibrated) parameters. Measured SDK-simulator numbers are
recorded separately by ``csl/*/run.py`` and live in ``results/measured/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .autotune import autotune, run_config, write_csv
from .collectives import STRATEGIES
from .fabric import FabricParams

# Reference categorical slots 1-3 (validated adjacent + all-pairs).
COLORS = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
CAVEAT = "Model estimate (wsekit.fabric, uncalibrated defaults) - not measured"


def load_params(path: str | None) -> FabricParams:
    if not path:
        return FabricParams()
    with open(path) as f:
        return FabricParams(**json.load(f))


# ---------------------------------------------------------------- plotting
def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    ax.set_xlabel(xlabel, color=TEXT2)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2)


def _lines(path, series, title, xlabel, ylabel, logx=True, logy=True,
           note=CAVEAT):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    for (name, xs, ys, ok), col in zip(series, COLORS):
        ax.plot(xs, ys, color=col, linewidth=2, label=name, zorder=3)
        for x, y, good in zip(xs, ys, ok):
            ax.plot([x], [y], marker="o", markersize=6, zorder=4,
                    markerfacecolor=col if good else "white",
                    markeredgecolor=col, markeredgewidth=1.5)
    if logx:
        ax.set_xscale("log", base=2)
    if logy:
        ax.set_yscale("log")
    _style(ax, title, xlabel, ylabel)
    ax.legend(frameon=False, labelcolor=TEXT)
    fig.text(0.01, 0.01, note + "; hollow marker = exceeds 48 KB PE SRAM",
             fontsize=7, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


# ------------------------------------------------------------------ sweeps
def sweep_gemv(params, out):
    M = N = 1024
    rows = []
    for k in range(2, 7):
        sh = (2 ** k, 2 ** k)
        for red in STRATEGIES:
            r = run_config("gemv", M, N, None,
                           {"mesh_shape": sh, "reduce": red}, params).row()
            r["pes"] = sh[0] * sh[1]
            rows.append(r)
    write_csv(rows, out / "model" / "gemv_scaling.csv")
    series = []
    for red in STRATEGIES:
        rs = [r for r in rows if r["reduce"] == red]
        series.append((red, [r["pes"] for r in rs], [r["cycles"] for r in rs],
                       [r["sram_ok"] for r in rs]))
    _lines(out / "figures" / "gemv_scaling.png", series,
           "GEMV 1024x1024: cycles vs. PEs (square meshes)", "PEs",
           "cycles (model)")
    return rows


def sweep_gemv_reduce(params, out):
    """Reduction strategy vs. row length: where does each win?"""
    rows = []
    for M in (16, 256):
        for k in range(1, 8):
            pw = 2 ** k
            for red in STRATEGIES:
                r = run_config("gemv", M, 128 * pw, None,
                               {"mesh_shape": (1, pw), "reduce": red},
                               params).row()
                r["pes"] = pw
                rows.append(r)
    write_csv(rows, out / "model" / "gemv_reduce.csv")
    for M in (16, 256):
        series = []
        for red in STRATEGIES:
            rs = [r for r in rows if r["reduce"] == red and r["M"] == M]
            series.append((red, [r["pw"] for r in rs],
                           [r["cycles"] for r in rs],
                           [r["sram_ok"] for r in rs]))
        _lines(out / "figures" / f"gemv_reduce_M{M}.png", series,
               f"GEMV row reduction, {M}-word partials, 1 x pw mesh "
               "(N = 128*pw)", "pw (PEs in the row)", "cycles (model)",
               logy=False)
    return rows


def sweep_gemm(params, out):
    M = N = K = 512
    rows = []
    for kb in (2, 4, 8, 16, 32, 64):
        for nb in (1, 2):
            r = run_config("gemm", M, N, K, {"mesh_shape": (16, 16), "kb": kb,
                                             "nbuf": nb}, params).row()
            rows.append(r)
    write_csv(rows, out / "model" / "gemm_panel.csv")
    series = []
    for nb, name in ((1, "single buffer"), (2, "double buffer")):
        rs = [r for r in rows if r["nbuf"] == nb]
        series.append((name, [r["kb"] for r in rs], [r["cycles"] for r in rs],
                       [r["sram_ok"] for r in rs]))
    _lines(out / "figures" / "gemm_panel.png", series,
           "SUMMA GEMM 512^3 on 16x16 PEs: cycles vs. panel width kb",
           "panel width kb", "cycles (model)", logy=False)
    return rows


def sweep_softmax(params, out):
    rows = []
    for k in range(1, 8):
        pw = 2 ** k
        for m in ("two_pass", "online"):
            r = run_config("softmax", 32, 64 * pw, None,
                           {"mesh_shape": (1, pw), "method": m,
                            "reduce": "chain"}, params).row()
            rows.append(r)
    write_csv(rows, out / "model" / "softmax_methods.csv")
    series = []
    for m in ("two_pass", "online"):
        rs = [r for r in rows if r["method"] == m]
        series.append((m, [r["pw"] for r in rs], [r["cycles"] for r in rs],
                       [r["sram_ok"] for r in rs]))
    _lines(out / "figures" / "softmax_methods.png", series,
           "Row softmax, 32 rows x 64 cols per PE, 1 x pw mesh",
           "pw (PEs per row)", "cycles (model)", logy=False)
    return rows


def _md_table(rows, cols, n=5):
    rows = rows[:n]
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = ""
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c)
            vals.append(f"{v:.3g}" if isinstance(v, float) else str(v))
        body += "| " + " | ".join(vals) + " |\n"
    return head + body


def report(params, out: Path):
    out = Path(out)
    sweep_gemv(params, out)
    sweep_gemv_reduce(params, out)
    sweep_gemm(params, out)
    sweep_softmax(params, out)
    md = ["# Model results (auto-generated)\n",
          f"> {CAVEAT}. Parameters: `{json.dumps(params.to_dict())}`\n",
          "Regenerate with `python -m wsekit.bench report`.\n"]
    cols_v = ["ph", "pw", "reduce", "cycles", "flops_per_cycle",
              "max_sram_bytes", "utilization"]
    tv = autotune("gemv", 1024, 1024, params=params, max_rows=64,
                  max_cols=64)
    write_csv(tv, out / "model" / "tune_gemv_1024.csv")
    md += ["## GEMV 1024x1024, best configurations (<= 64x64 PEs)\n",
           _md_table(tv, cols_v)]
    tg = autotune("gemm", 256, 256, 256, params=params, max_rows=16,
                  max_cols=16)
    write_csv(tg, out / "model" / "tune_gemm_256.csv")
    md += ["\n## GEMM 256^3, best configurations (<= 16x16 PEs)\n",
           _md_table(tg, ["ph", "pw", "kb", "nbuf", "cycles",
                          "flops_per_cycle", "max_sram_bytes",
                          "utilization"])]
    ts = autotune("softmax", 64, 2048, params=params, max_rows=16,
                  max_cols=32)
    write_csv(ts, out / "model" / "tune_softmax_64x2048.csv")
    md += ["\n## Softmax 64x2048, best configurations (<= 16x32 PEs)\n",
           _md_table(ts, ["ph", "pw", "method", "reduce", "cycles",
                          "max_sram_bytes", "utilization"])]
    md += ["\n## Figures\n"] + [f"![{p.stem}](figures/{p.name})\n"
                                 for p in sorted((out / "figures")
                                                 .glob("*.png"))]
    (out / "MODEL_RESULTS.md").write_text("\n".join(md))
    print(f"wrote {out / 'MODEL_RESULTS.md'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="wsekit model benchmarks")
    ap.add_argument("--params", help="JSON from wsekit.calibrate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tune")
    t.add_argument("kernel", choices=["gemv", "gemm", "softmax"])
    t.add_argument("--M", type=int, required=True)
    t.add_argument("--N", type=int, required=True)
    t.add_argument("--K", type=int)
    t.add_argument("--max-rows", type=int, default=32)
    t.add_argument("--max-cols", type=int, default=32)
    t.add_argument("--top", type=int, default=10)
    t.add_argument("--out")
    r = sub.add_parser("report")
    r.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    params = load_params(a.params)
    if a.cmd == "tune":
        if a.kernel == "gemm" and not a.K:
            ap.error("gemm needs --K")
        rows = autotune(a.kernel, a.M, a.N, a.K, params, a.max_rows,
                        a.max_cols)
        if a.out:
            write_csv(rows, a.out)
        keys = [k for k in ("ph", "pw", "reduce", "method", "kb", "nbuf",
                            "cycles", "flops_per_cycle", "max_sram_bytes",
                            "sram_ok", "utilization") if k in rows[0]]
        print(_md_table(rows, keys, a.top))
    else:
        report(params, Path(a.out))


if __name__ == "__main__":
    main()
