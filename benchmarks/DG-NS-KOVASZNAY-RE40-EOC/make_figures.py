#!/usr/bin/env python3
"""Generate report figures for DG-NS-KOVASZNAY-RE40-EOC.

Inputs (in this directory):
  results.json                      -- ladder results (from run.py)
  checkpoints/final_mesh32_d2.pt    -- final DG state, 32x32 P2 (from run.py)

Outputs:
  figures/fig1_convergence.png      -- L2 error vs mesh, design-order lines
  figures/fig2_fields.png           -- steady u/v fields vs exact (32x32 P2)

Usage (from repo root):
    PYTHONPATH=. python3 benchmarks/DG-NS-KOVASZNAY-RE40-EOC/make_figures.py
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from tensordg.kovasznay import (  # noqa: E402
    default_domain,
    decay_rate,
    kovasznay_exact,
    modal_evaluator,
)

CASE = json.load(open(os.path.join(HERE, "case.json")))
P = CASE["params"]
RE = float(P["Re"])
K = float(P["k"])
DOMAIN = default_domain(K)
LAM = decay_rate(RE, K)


def fig1_convergence(results):
    res = results["results"]
    eocs = results["eocs"]
    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=150)
    colors = {1: "tab:blue", 2: "tab:orange", 3: "tab:green"}
    for deg in sorted({r["degree"] for r in res}):
        good = [r for r in res if r["degree"] == deg and not r.get("diverged")]
        bad = [r for r in res if r["degree"] == deg and r.get("diverged")]
        if good:
            pts = sorted((r["ncells"], r["velocity_l2_error"]) for r in good)
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax.loglog(xs, ys, "o-", color=colors[deg], label=f"P{deg}")
            # design-order reference line through the coarsest point
            slope = deg + 1
            xref = np.array([xs[0], max(xs)])
            yref = ys[0] * (xref / xs[0]) ** (-slope)
            ax.loglog(xref, yref, "--", color=colors[deg], alpha=0.45,
                      label=f"P{deg} design O(h^{slope})")
        for r in bad:
            ax.loglog([r["ncells"]], [r["velocity_l2_error"]], "x",
                      color="red", ms=12, mew=2,
                      label=f"P{deg} n={r['ncells']} DIVERGED")
            ax.annotate(
                f"P{deg} n={r['ncells']}: diverged\n"
                f"(max|u|={r['velocity_l2_error_full']['max_velocity']:.1f})",
                xy=(r["ncells"], r["velocity_l2_error"]),
                xytext=(r["ncells"] * 1.15, r["velocity_l2_error"] * 1.5),
                fontsize=8, color="red",
                arrowprops=dict(arrowstyle="->", color="red", lw=0.8))
    for i, (deg, eoc_list) in enumerate(eocs.items()):
        if eoc_list:
            ax.text(
                0.03, 0.97 - 0.09 * i, f"{deg}: EOC={eoc_list[0]:.2f}",
                transform=ax.transAxes, fontsize=9, va="top",
                bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.85),
            )
    ax.set_xlabel("cells per side (n)")
    ax.set_ylabel("velocity L2 error (relative)")
    ax.set_title(f"Kovasznay Re={RE:g}, k={K:.4g}: DG mesh convergence")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    out = os.path.join(HERE, "figures", "fig1_convergence.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def fig2_fields(results, ckpt_dir=None):
    base = ckpt_dir or os.path.join(HERE, "checkpoints")
    ckpt = os.path.join(base, "final_mesh32_d1.pt")
    if not os.path.exists(ckpt):
        print("no final state checkpoint; skipping fig2")
        return None
    coeff = torch.load(ckpt, map_location="cpu")
    evaluate = modal_evaluator(coeff, ncells=32, degree=1, domain=DOMAIN)
    nx = ny = 240
    (xmin, xmax), (ymin, ymax) = DOMAIN
    x = np.linspace(xmin, xmax, nx)
    y = np.linspace(ymin, ymax, ny)
    X, Y = np.meshgrid(x, y)
    xt = torch.as_tensor(X, dtype=torch.float64)
    yt = torch.as_tensor(Y, dtype=torch.float64)
    _, u_num, v_num, _ = evaluate(xt, yt)
    u_num = u_num.numpy()
    v_num = v_num.numpy()
    ex = kovasznay_exact(xt, yt, RE, K)
    u_ex = ex["u"].numpy()
    v_ex = ex["v"].numpy()

    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.4), dpi=150)
    vmax = max(np.abs(u_num).max(), np.abs(u_ex).max())
    for j, (name, num, exv) in enumerate(
        [("u", u_num, u_ex), ("v", v_num, v_ex)]
    ):
        im0 = axes[0, j].contourf(X, Y, num, levels=18, cmap="coolwarm",
                                  vmin=-vmax, vmax=vmax)
        axes[0, j].set_title(f"DG P2 32x32 steady {name}")
        fig.colorbar(im0, ax=axes[0, j], fraction=0.046)
        im1 = axes[1, j].contourf(X, Y, exv, levels=18, cmap="coolwarm",
                                  vmin=-vmax, vmax=vmax)
        axes[1, j].set_title(f"exact {name}")
        fig.colorbar(im1, ax=axes[1, j], fraction=0.046)
        err = np.abs(num - exv)
        im2 = axes[0, j + 1].contourf(X, Y, err, levels=18, cmap="viridis")
        axes[0, j + 1].set_title(f"|{name}_DG - {name}_exact| max={err.max():.2e}")
        fig.colorbar(im2, ax=axes[0, j + 1], fraction=0.046)
    for ax in axes.ravel():
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.suptitle(f"Kovasznay Re={RE:g} t=1.0 state, 32x32 P1 (lambda={LAM:.6f})")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = os.path.join(HERE, "figures", "fig2_fields.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default=None,
                    help="directory holding final_mesh*.pt checkpoints")
    args = ap.parse_args()
    results = json.load(open(os.path.join(HERE, "results.json")))
    out1 = fig1_convergence(results)
    out2 = fig2_fields(results, args.ckpt_dir)
    print("fig1:", out1)
    print("fig2:", out2)


if __name__ == "__main__":
    main()
