#!/usr/bin/env python3
"""Generate report figures for DG-HEAT-2D-MODE.

Figure 1: numerical vs exact field at t=0.18 (2D cloud, P2 n=16).
Figure 2: modal amplitude decay vs time (numerical vs exact), plus
          relative-L2-vs-steps sensitivity (Crank-Nicolson O(dt^2)).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tensordg.transient_diffusion_2d import solve_transient_diffusion_2d
from tensordg.poisson_2d_bc import l2_error_2d
import importlib.util
_spec = importlib.util.spec_from_file_location('run', str(Path(__file__).resolve().parent / 'run.py'))
_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_run)
cosine_amplitude = _run.cosine_amplitude
LAMBDA_EXACT = _run.LAMBDA_EXACT
AMP_EXACT = _run.AMP_EXACT

OUT = Path(__file__).parent


def main():
    # --- main run with many output times for the decay curve ---
    cells, degree, steps = 16, 2, 200
    times = np.linspace(0.0, 0.18, steps + 1)
    bc = {"left": "neumann", "right": "neumann", "bottom": "neumann", "top": "neumann"}

    def u0(x, y):
        return torch.cos(math.pi * x) * torch.cos(math.pi * y)

    x, y, field = solve_transient_diffusion_2d(
        u0, times, ncells=cells, degree=degree, capacity=1.0,
        theta=0.5, reaction=0.0, bc=bc, penalty=20.0,
    )

    # --- Figure 1: field at t=0.18 ---
    coeffT = field[-1]
    # evaluate on a fine grid for the cloud
    nx, ny = cells, cells
    hx, hy = 1.0 / nx, 1.0 / ny
    nodes_np, _ = np.polynomial.legendre.leggauss(8)
    nodes = torch.as_tensor(nodes_np, dtype=coeffT.dtype)
    basis = []
    for k in range(degree + 1):
        poly = np.zeros(k + 1)
        poly[-1] = 1.0
        basis.append(torch.as_tensor(np.polynomial.legendre.legval(nodes_np, poly), dtype=coeffT.dtype))
    phi = torch.stack(basis, dim=1)
    num = torch.einsum("xykl,qk,rl->xyqr", coeffT, phi, phi)
    Xg = (x[:, None, None, None] + 0.5 * hx * nodes[None, None, :, None]).numpy()
    Yg = (y[None, :, None, None] + 0.5 * hy * nodes[None, None, None, :]).numpy()
    X = np.broadcast_to(Xg, (nx, ny, 8, 8)).ravel()
    Y = np.broadcast_to(Yg, (nx, ny, 8, 8)).ravel()
    U = num.numpy().ravel()
    Uex = (np.cos(math.pi * X) * np.cos(math.pi * Y) * AMP_EXACT)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    sc = axes[0].scatter(X, Y, c=U, s=6, cmap="RdBu_r")
    axes[0].set_title(f"numerical u(x,y,0.18)  (P2, {cells}x{cells})")
    axes[0].set_xlabel("x"); axes[0].set_ylabel("y")
    fig.colorbar(sc, ax=axes[0], shrink=0.85)
    sc2 = axes[1].scatter(X, Y, c=U - Uex, s=6, cmap="RdBu_r")
    axes[1].set_title("pointwise error vs exact eigenmode")
    axes[1].set_xlabel("x"); axes[1].set_ylabel("y")
    fig.colorbar(sc2, ax=axes[1], shrink=0.85)
    fig.suptitle("DG-HEAT-2D-MODE: cosine-mode decay at t=0.18 (SIPG + Crank-Nicolson)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_field_t018.png", dpi=150)
    plt.close(fig)

    # --- Figure 2: amplitude decay + time-step sensitivity ---
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    t_plot = times[::10]
    a_num = [cosine_amplitude(x, y, field[i]) for i in range(0, len(times), 10)]
    a_ex = [math.exp(-LAMBDA_EXACT * t) for t in t_plot]
    axes[0].semilogy(t_plot, a_num, "o-", label="numerical (P2 n=16)")
    axes[0].semilogy(t_plot, a_ex, "--", label="exact exp(-2pi^2 t)")
    axes[0].set_xlabel("t"); axes[0].set_ylabel("modal amplitude")
    axes[0].set_title("cosine-mode amplitude decay")
    axes[0].legend(); axes[0].grid(True, which="both", alpha=0.3)

    # sensitivity: rel_l2 vs steps (P2 n=16)
    steps_list = [100, 200, 400, 800]
    rel = []
    for s in steps_list:
        ts = np.linspace(0.0, 0.18, s + 1)
        _, _, fld = solve_transient_diffusion_2d(
            u0, ts, ncells=16, degree=2, capacity=1.0,
            theta=0.5, reaction=0.0, bc=bc, penalty=20.0)
        def ex(xq, yq):
            return torch.cos(math.pi * xq) * torch.cos(math.pi * yq) * AMP_EXACT
        rel.append(l2_error_2d(x, y, fld[-1], ex, remove_constant=True)["relative_l2"])
    axes[1].loglog(steps_list, rel, "o-")
    axes[1].loglog(steps_list, [rel[0] * (100.0 / s) ** 2 for s in steps_list], "--",
                   label="O(dt^2) reference")
    axes[1].set_xlabel("steps"); axes[1].set_ylabel("relative L2 error")
    axes[1].set_title("time-step sensitivity (Crank-Nicolson)")
    axes[1].legend(); axes[1].grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_decay_sensitivity.png", dpi=150)
    plt.close(fig)

    print("figures written:", OUT / "fig_field_t018.png", OUT / "fig_decay_sensitivity.png")


if __name__ == "__main__":
    main()
