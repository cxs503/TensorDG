#!/usr/bin/env python3
"""Generate the result figures for the DG-HEAT-2D-GAUSS hard_dsv4 report.

Figure 1: the numerical periodic solution at t=0.1 (32 cells, P2) vs the
committed free-space reference and the true period-1 reference, along the
line y=0.5.
Figure 2: the relative L2 error vs the true period-1 reference across the
mesh (16/32/64) and polynomial (P1/P2/P3) ladders (log-log).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from fix_heat import install_poisson_2d_bc, periodic_exact, free_space_exact
install_poisson_2d_bc()

from tensordg.transient_diffusion_2d import solve_transient_diffusion_2d
from tensordg.poisson_2d import _operators

SIGMA0 = 0.1
CENTER = (0.5, 0.5)
FINAL_T = 0.1


def initial_temp(x, y):
    return free_space_exact(x, y, 0.0, sigma0=SIGMA0, center=CENTER)


def run(ncells, degree, nsteps=10):
    times = np.linspace(0.0, FINAL_T, nsteps + 1)
    bc = {"left": "periodic", "right": "periodic",
          "bottom": "periodic", "top": "periodic"}
    x, y, coeffs = solve_transient_diffusion_2d(
        initial_temperature=initial_temp, times=times,
        ncells=ncells, degree=degree, capacity=1.0, theta=0.5,
        bc=bc, return_history_heat=False,
    )
    return x, y, coeffs[-1]


def main():
    # ---- figure 1: profile along y=0.5 at t=0.1 (32 cells, P2) ------------
    ncells, degree = 32, 2
    x, y, cf = run(ncells, degree)
    dev, dtype = x.device, x.dtype
    nodes, weights, phi, *_ = _operators(degree, dev, dtype)
    hx = hy = 1.0 / ncells
    nq = len(nodes)
    # full 2-D quadrature grid (broadcast to (nx, ny, nq, nq))
    xq = x[:, None, None, None] + 0.5 * hx * nodes[None, None, :, None]
    yq = y[None, :, None, None] + 0.5 * hy * nodes[None, None, None, :]
    Xq = xq.expand(ncells, ncells, nq, nq)
    Yq = yq.expand(ncells, ncells, nq, nq)
    num = torch.einsum("xykl,ak,bl->xyab", cf, phi, phi)
    # line y=0.5: pick the cell row whose center is closest, and the middle
    # quadrature column in y (index 1 of the 3-point Gauss rule)
    j = int(np.argmin(np.abs(y.numpy() - 0.5)))
    x_line = Xq[:, j, :, 1].numpy().ravel()   # (ncells*nq,) along x
    num_line = num[:, j, :, 1].numpy().ravel()
    xl = torch.as_tensor(x_line, dtype=torch.float64)
    yl = torch.full_like(xl, 0.5)
    ref_free_line = free_space_exact(xl, yl, FINAL_T, sigma0=SIGMA0,
                                     center=CENTER).numpy()
    ref_per_line = periodic_exact(xl, yl, FINAL_T, sigma0=SIGMA0,
                                  center=CENTER).numpy()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x_line, num_line, "o-", ms=4,
            label="DG numerical (P2, 32 cells)")
    ax.plot(x_line, ref_free_line, "--", lw=1.5,
            label="committed free-space ref")
    ax.plot(x_line, ref_per_line, "-", lw=1.5,
            label="true period-1 ref")
    ax.set_xlabel("x (y = 0.5)")
    ax.set_ylabel("u(x, 0.5, t=0.1)")
    ax.set_title("DG-HEAT-2D-GAUSS: numerical vs free-space vs true periodic")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(ROOT, "artifacts", "agentbench", "DG-HEAT-2D-GAUSS",
                       "dsv4", "heat_profile.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)

    # ---- figure 2: convergence (mesh + polynomial ladders) ----------------
    with open(os.path.join(HERE, "results.json")) as fh:
        res = json.load(fh)
    mesh = res["mesh_ladder"]
    poly = res["poly_ladder"]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot([r["ncells"] for r in mesh],
            [r["rel_l2_vs_true_periodic"] for r in mesh],
            "o-", label="mesh ladder (P2)")
    ax.plot([32] * 3, [r["rel_l2_vs_true_periodic"] for r in poly],
            "s--", label="poly ladder (32 cells)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("ncells / degree")
    ax.set_ylabel("rel L2 vs true period-1")
    ax.set_title("Convergence to the true periodic solution")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    out2 = os.path.join(ROOT, "artifacts", "agentbench", "DG-HEAT-2D-GAUSS",
                        "dsv4", "heat_convergence.png")
    fig.savefig(out2, dpi=150)
    plt.close(fig)
    print("figures written:", out, out2)


if __name__ == "__main__":
    main()
