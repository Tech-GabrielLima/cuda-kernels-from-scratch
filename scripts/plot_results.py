#!/usr/bin/env python3
"""Generate benchmark plots from the CSVs in results/.

Produces (into results/):
  gemm_gflops.png      GFLOP/s vs matrix size for every GEMM kernel + peak line
  gemm_pct_cublas.png  % of cuBLAS SGEMM reached, at the largest size
  reduce_bandwidth.png achieved GB/s vs n, vs theoretical DRAM peak
  conv2d_gflops.png    naive vs tiled conv2d
  transformer_bw.png   softmax & layernorm achieved bandwidth

Only depends on matplotlib (no pandas/seaborn). CSVs that are missing are
skipped, so you can plot a partial run.
"""
import csv
import os
import sys
from collections import defaultdict

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("matplotlib is required:  pip install matplotlib")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def read_csv(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        print(f"  (skip {name}: not found)")
        return None
    with open(path) as f:
        return list(csv.DictReader(f))


def save(fig, name):
    path = os.path.join(RES, name)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"  wrote {os.path.relpath(path, ROOT)}")


# --- GEMM --------------------------------------------------------------------
def plot_gemm():
    rows = read_csv("gemm.csv")
    if not rows:
        return
    order = ["naive", "coalesced", "smem", "register", "cublas", "wmma", "cublas_tc"]
    by_kernel = defaultdict(list)  # name -> [(size, gflops, pct_peak)]
    peak = 0.0
    for r in rows:
        size = int(r["M"])
        gflops = float(r["gflops"])
        pct = float(r["pct_peak"])
        by_kernel[r["kernel"]].append((size, gflops, pct))
        if pct > 0:
            peak = max(peak, gflops / (pct / 100.0))

    # GFLOP/s vs size
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in order:
        if name not in by_kernel:
            continue
        pts = sorted(by_kernel[name])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        style = "--" if name in ("cublas", "cublas_tc") else "-o"
        ax.plot(xs, ys, style, label=name, linewidth=2)
    if peak > 0:
        ax.axhline(peak, color="gray", ls=":", label=f"FP32 peak ~{peak/1000:.1f} TFLOP/s")
    ax.set_xlabel("matrix size N (N x N x N)")
    ax.set_ylabel("GFLOP/s")
    ax.set_title("Hand-written GEMM vs cuBLAS")
    ax.set_xscale("log", base=2)
    ax.grid(True, alpha=0.3)
    ax.legend()
    save(fig, "gemm_gflops.png")

    # % of cuBLAS at the largest size
    sizes = sorted({int(r["M"]) for r in rows})
    big = sizes[-1]
    cublas_at_big = next((g for s, g, _ in by_kernel.get("cublas", []) if s == big), None)
    fig, ax = plt.subplots(figsize=(8, 5))
    names, vals = [], []
    if cublas_at_big:
        for name in order:
            if name == "cublas":
                continue
            for s, g, _ in by_kernel.get(name, []):
                if s == big:
                    names.append(name)
                    vals.append(100.0 * g / cublas_at_big)
    if names:
        bars = ax.bar(names, vals, color="#4C72B0")
        ax.bar_label(bars, fmt="%.0f%%")
        ax.axhline(100, color="gray", ls=":")
        ax.set_ylabel("% of cuBLAS SGEMM throughput")
        ax.set_title(f"Fraction of cuBLAS reached at {big}x{big}x{big}")
        ax.grid(True, axis="y", alpha=0.3)
        save(fig, "gemm_pct_cublas.png")


# --- reductions --------------------------------------------------------------
def plot_reduce():
    rows = read_csv("reduce.csv")
    if not rows:
        return
    peak = 0.0
    by_op = defaultdict(list)
    for r in rows:
        n = int(r["n"])
        gbps = float(r["gbps"])
        pct = float(r["pct_peak"])
        by_op[r["op"]].append((n, gbps))
        if pct > 0:
            peak = max(peak, gbps / (pct / 100.0))
    fig, ax = plt.subplots(figsize=(8, 5))
    for op, pts in by_op.items():
        pts = sorted(pts)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", label=op, linewidth=2)
    if peak > 0:
        ax.axhline(peak, color="gray", ls=":", label=f"DRAM peak ~{peak:.0f} GB/s")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("number of elements")
    ax.set_ylabel("achieved bandwidth (GB/s)")
    ax.set_title("Warp-shuffle reductions: bandwidth vs peak")
    ax.grid(True, alpha=0.3)
    ax.legend()
    save(fig, "reduce_bandwidth.png")


# --- conv2d ------------------------------------------------------------------
def plot_conv2d():
    rows = read_csv("conv2d.csv")
    if not rows:
        return
    labels, naive, tiled = [], {}, {}
    for r in rows:
        key = f"{r['H']}^2\n{r['R']}x{r['S']}"
        (naive if r["kernel"] == "naive" else tiled)[key] = float(r["gflops"])
    labels = list(naive.keys())
    import numpy as np
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - 0.2, [naive[k] for k in labels], 0.4, label="naive")
    ax.bar(x + 0.2, [tiled.get(k, 0) for k in labels], 0.4, label="tiled (smem)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("GFLOP/s")
    ax.set_title("2D convolution: naive vs shared-memory tiling")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    save(fig, "conv2d_gflops.png")


# --- transformer ops ---------------------------------------------------------
def plot_transformer():
    sm = read_csv("softmax.csv")
    ln = read_csv("layernorm.csv")
    if not sm and not ln:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for rows, label in ((sm, "softmax"), (ln, "layernorm")):
        if not rows:
            continue
        pts = sorted((int(r["cols"]), float(r["gbps"])) for r in rows)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", label=label, linewidth=2)
    peak = 0.0
    for rows in (sm, ln):
        for r in (rows or []):
            p = float(r["pct_peak"])
            if p > 0:
                peak = max(peak, float(r["gbps"]) / (p / 100.0))
    if peak > 0:
        ax.axhline(peak, color="gray", ls=":", label=f"DRAM peak ~{peak:.0f} GB/s")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("row width (cols)")
    ax.set_ylabel("achieved bandwidth (GB/s)")
    ax.set_title("Transformer ops: softmax & layernorm bandwidth")
    ax.grid(True, alpha=0.3)
    ax.legend()
    save(fig, "transformer_bw.png")


def main():
    print("Generating plots into results/ ...")
    plot_gemm()
    plot_reduce()
    plot_conv2d()
    plot_transformer()
    print("Done.")


if __name__ == "__main__":
    main()
