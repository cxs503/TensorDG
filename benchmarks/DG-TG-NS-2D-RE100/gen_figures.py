#!/usr/bin/env python
"""Generate report figures for the DG-TG-NS-2D-RE100 benchmark (m30658).

Plots the 2-D Taylor--Green vortex at t = 0.1 (Re = 100, P2, 16x16 for a
fast local figure; the 32x32 numbers are in results.json):
  1. u-velocity field (numerical DG solution) -- the decaying vortex array;
  2. v-velocity field (numerical DG solution);
  3. pressure field (numerical vs exact);
  4. error field |u_num - u_exact| (log scale) -- shows the error is O(1e-4).
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tensordg.ns_dg_2d import (
    legendre_operators,
    solve_taylor_green_dg_2d,
    taylor_green_exact,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GAMMA = 1.4
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)


def main():
    Re, t = 100, 0.1
    cells, degree = (16, 16), 2
    nu = 2 * np.pi / Re
    mu = nu

    x, y, coeff, meta = solve_taylor_green_dg_2d(
        ncells=cells, degree=degree, final_time=t, amplitude=0.1,
        wavenumber=1.0, mu=mu, pressure=1.0, temperature=1.0,
        domain=((0, 2 * np.pi), (0, 2 * np.pi)),
        device="cpu", dtype=torch.float64,
    )

    nx, ny = cells
    order = max(degree + 2, 3)
    nodes, weights, basis, derivative, signs = legendre_operators(
        degree, order, torch.device("cpu"), torch.float64
    )
    dx, dy = 2 * np.pi / nx, 2 * np.pi / ny
    xc = (torch.arange(nx, dtype=torch.float64) + 0.5) * dx
    yc = (torch.arange(ny, dtype=torch.float64) + 0.5) * dy
    xq = xc[:, None, None, None] + 0.5 * dx * nodes[None, None, :, None]
    yq = yc[None, :, None, None] + 0.5 * dy * nodes[None, None, None, :]

    nodal = torch.einsum("xyklv,ak,bl->xyabv", coeff, basis, basis)
    rho = nodal[..., 0].clamp_min(1e-12)
    u_num = nodal[..., 1] / rho
    v_num = nodal[..., 2] / rho
    p_num = (GAMMA - 1.0) * (nodal[..., 3] - 0.5 * rho * (u_num ** 2 + v_num ** 2))

    exact = taylor_green_exact(xq, yq, t, 0.1, 1.0, nu, 1.0, 1.0)
    u_ex = exact["velocity_x"]
    v_ex = exact["velocity_y"]
    p_ex = exact["pressure"]

    # Collapse the quadrature points to cell-centre values for plotting.
    u_c = u_num[..., 0, 0].numpy()
    v_c = v_num[..., 0, 0].numpy()
    p_c = p_num[..., 0, 0].numpy()
    u_e = u_ex[..., 0, 0].numpy()
    v_e = v_ex[..., 0, 0].numpy()
    p_e = p_ex[..., 0, 0].numpy()
    err_u = np.abs(u_c - u_e)

    X = xc.numpy()
    Y = yc.numpy()

    # --- Figure 1: u-velocity field (numerical) ---
    fig, ax = plt.subplots(figsize=(6, 5))
    cf = ax.contourf(X, Y, u_c.T, levels=40, cmap="RdBu_r")
    fig.colorbar(cf, ax=ax, label=r"$u$")
    ax.set_xlabel(r"$x$"); ax.set_ylabel(r"$y$")
    ax.set_title("Taylor-Green vortex, $u$ field (DG, P2, 16$\\times$16, $t=0.1$)")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "tgv_u_field.png"), dpi=150)
    plt.close(fig)

    # --- Figure 2: v-velocity field (numerical) ---
    fig, ax = plt.subplots(figsize=(6, 5))
    cf = ax.contourf(X, Y, v_c.T, levels=40, cmap="RdBu_r")
    fig.colorbar(cf, ax=ax, label=r"$v$")
    ax.set_xlabel(r"$x$"); ax.set_ylabel(r"$y$")
    ax.set_title("Taylor-Green vortex, $v$ field (DG, P2, 16$\\times$16, $t=0.1$)")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "tgv_v_field.png"), dpi=150)
    plt.close(fig)

    # --- Figure 3: pressure field (numerical vs exact) ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, data, title in zip(axes, (p_c, p_e), ("numerical", "exact")):
        cf = ax.contourf(X, Y, data.T, levels=40, cmap="viridis")
        fig.colorbar(cf, ax=ax, label=r"$p$")
        ax.set_xlabel(r"$x$"); ax.set_ylabel(r"$y$")
        ax.set_title(f"Pressure, {title}")
        ax.set_aspect("equal")
    fig.suptitle("Taylor-Green vortex, pressure (DG vs exact, $t=0.1$)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "tgv_pressure.png"), dpi=150)
    plt.close(fig)

    # --- Figure 4: error field |u_num - u_exact| (log scale) ---
    fig, ax = plt.subplots(figsize=(6, 5))
    cf = ax.contourf(X, Y, np.log10(err_u.T + 1e-12), levels=40, cmap="magma")
    fig.colorbar(cf, ax=ax, label=r"$\log_{10}|u_{num}-u_{exact}|$")
    ax.set_xlabel(r"$x$"); ax.set_ylabel(r"$y$")
    ax.set_title("TGV velocity error field (DG, P2, 16$\\times$16, $t=0.1$)")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "tgv_error_field.png"), dpi=150)
    plt.close(fig)

    # --- Figure 5: comparison along a horizontal line y = pi ---
    fig, ax = plt.subplots(figsize=(7, 5))
    j = ny // 2
    ax.plot(X, u_c[:, j], "o-", label="DG numerical", markersize=4)
    ax.plot(X, u_e[:, j], "s--", label="Exact (T&G 1937)", markersize=4)
    ax.set_xlabel(r"$x$"); ax.set_ylabel(r"$u(x, y=\pi)$")
    ax.set_title("TGV $u$ profile along $y=\\pi$ (DG vs exact, $t=0.1$)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "tgv_profile.png"), dpi=150)
    plt.close(fig)

    print(f"Figures written to {OUT}")
    print(f"err_u (16x16 P2) = {np.sqrt(((u_c-u_e)**2).sum())/np.sqrt((u_e**2).sum()):.6e}")


if __name__ == "__main__":
    main()
