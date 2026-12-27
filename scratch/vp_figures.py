"""Generate report figures for DG-EULER-VORTEX-PAIR-2D.

Figures:
  fig1_initial_vorticity.png : exact vs DG-projected (t=0) vorticity field.
  fig2_final_vorticity.png   : DG vorticity field at t=1.0 (from results).
  fig3_evolution.png         : separation & total circulation vs time (32-cell ladder).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path("/root/tp-agent/work/m35551")
sys.path.insert(0, str(REPO))
from tensordg import euler_dg_2d as dg2  # noqa: E402
import importlib.util
spec = importlib.util.spec_from_file_location(
    "vp", str(REPO / "benchmarks/DG-EULER-VORTEX-PAIR-2D/run.py"))
vp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vp)

OUT = REPO / "benchmarks/DG-EULER-VORTEX-PAIR-2D/figures"
OUT.mkdir(parents=True, exist_ok=True)

CENTERS = [(0.25, 0.5), (0.75, 0.5)]
CIRCS = [1.0, -1.0]
R0 = 0.05


def exact_vorticity(Xg, Yg):
    w = np.zeros_like(Xg)
    for (cx, cy), g in zip(CENTERS, CIRCS):
        r2 = (Xg - cx) ** 2 + (Yg - cy) ** 2
        w += (g / (math.pi * R0 ** 2)) * np.exp(-r2 / R0 ** 2)
    return w


def dg_field(ncells, final_time, degree=2, threads=16):
    torch.set_num_threads(threads)
    initial = vp.make_initial(CENTERS, CIRCS, R0, 1.0, 1.0)
    domain = ((0.0, 1.0), (0.0, 1.0))
    x, y, coeff, meta = dg2.solve_euler_dg_2d(
        initial, ncells=ncells, degree=degree, domain=domain,
        final_time=final_time, cfl=0.5, periodic=(True, True),
        initial_projection="l2", device="cpu", dtype=torch.float64)
    dx = 1.0 / ncells
    U, V, X, Y = vp.evaluate_on_grid(coeff, dx, dx, ncells, ncells, degree)
    dx_f = X[0, 1] - X[0, 0]
    m = vp.measure(U, V, X, Y, dx_f, dx_f)
    dV_dx = (np.roll(V, -1, axis=1) - np.roll(V, 1, axis=1)) / (2 * dx_f)
    dU_dy = (np.roll(U, -1, axis=0) - np.roll(U, 1, axis=0)) / (2 * dx_f)
    omega = dV_dx - dU_dy
    return omega, U, V, X, Y, m, meta


def main():
    # ---- Fig 1: initial vorticity, exact vs DG-projected (64 cells) ----
    N = 1024
    X = np.arange(N) / N
    Y = np.arange(N) / N
    Xg, Yg = np.meshgrid(X, Y, indexing="xy")
    w_exact = exact_vorticity(Xg, Yg)

    omega0, U0, V0, X0, Y0, m0, meta0 = dg_field(64, 0.0)
    vmax = max(abs(w_exact.max()), abs(w_exact.min()))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    im0 = axes[0].pcolormesh(Xg, Yg, w_exact, shading="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
    axes[0].set_title("Exact initial vorticity $\\omega(x,y,0)$")
    axes[0].set_xlabel("x"); axes[0].set_ylabel("y"); axes[0].set_aspect("equal")
    im1 = axes[1].pcolormesh(X0, Y0, omega0, shading="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
    axes[1].set_title("DG P2 projected (t=0, 64$\\times$64)")
    axes[1].set_xlabel("x"); axes[1].set_ylabel("y"); axes[1].set_aspect("equal")
    fig.colorbar(im0, ax=axes, label="vorticity $\\omega$")
    fig.suptitle("DG-EULER-VORTEX-PAIR-2D: initial vorticity field (Gaussian cores, $\\Gamma=\\pm1$, $r_0=0.05$)")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_initial_vorticity.png", dpi=130)
    plt.close(fig)
    print("fig1 done; t=0 measured:", {k: m0[k] for k in ("total_circulation", "separation")})

    # ---- Fig 3: evolution ladder at 32 cells ----
    times = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    seps, circs, sep_cent = [], [], []
    for t in times:
        om, U, V, X, Y, m, meta = dg_field(32, t)
        seps.append(m["separation"])
        circs.append(m["total_circulation"])
        sep_cent.append(m["centroid_separation"])
        print(f"t={t:.1f} sep(core)={m['separation']:.4f} sep(centroid)={m['centroid_separation']:.4f} circ={m['total_circulation']:.2e} steps={meta['steps']}")

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(times, seps, "o-", label="core-center separation (max $|\\omega|$)")
    ax.plot(times, sep_cent, "s--", label="vorticity-centroid separation")
    ax.axhline(0.5, color="k", lw=1, ls=":", label="reference 0.5")
    ax.set_xlabel("time $t$"); ax.set_ylabel("vortex-center separation")
    ax.set_title("Vortex-pair separation vs time (32$\\times$32 P2 preview)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_evolution.png", dpi=130)
    plt.close(fig)

    np.savez(OUT / "ladder_32.npz", times=np.array(times),
             sep_core=np.array(seps), sep_centroid=np.array(sep_cent),
             circ=np.array(circs))
    print("fig3 done")


if __name__ == "__main__":
    main()
