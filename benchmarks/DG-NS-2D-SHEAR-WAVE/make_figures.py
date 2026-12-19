#!/usr/bin/env python3
"""Figures for the DG-NS-2D-SHEAR-WAVE benchmark report.

Re-runs the three benchmark cases (deterministic, ~1 min total) and writes:

    figures/shear_wave_field.png     u_h(x, y) heatmap + u(y) profile vs exact
    figures/shear_wave_convergence.png  relative L2 error vs y-cells, P1/P2
    figures/shear_wave_decay.png     analytic decay envelope + measured amplitudes

Usage (from the repository root):

    python benchmarks/DG-NS-2D-SHEAR-WAVE/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tensordg.ns_dg_2d import solve_shear_wave_dg_2d  # noqa: E402

CASE_DIR = Path(__file__).resolve().parent
FIG_DIR = CASE_DIR / "figures"


def _dense_u(coeff_np: np.ndarray, degree: int, nxi: int = 33):
    """Dense per-cell reconstruction of u on the mesh.

    Returns (x_dense (nx*nxi,), y_dense (ny*nxi,), u_lines (nx*nxi, ny*nxi)).
    """
    nx, ny = coeff_np.shape[0], coeff_np.shape[1]
    dx, dy = 1.0 / nx, 1.0 / ny
    xi = np.linspace(-1.0, 1.0, nxi)
    vand = np.polynomial.legendre.legvander(xi, degree)  # (nxi, degree+1)
    xc = ((np.arange(nx) + 0.5)[:, None] * dx + 0.5 * dx * xi[None, :]).reshape(-1)
    yc = ((np.arange(ny) + 0.5)[:, None] * dy + 0.5 * dy * xi[None, :]).reshape(-1)
    u_lines = np.empty((nx * nxi, ny * nxi))
    for i in range(nx):
        for j in range(ny):
            c = coeff_np[i, j]  # (kx+1, ky+1, 4)
            rho = np.einsum("ak,kl,bl->ab", vand, c[:, :, 0], vand)
            uu = np.einsum("ak,kl,bl->ab", vand, c[:, :, 1], vand)
            u_lines[i * nxi:(i + 1) * nxi, j * nxi:(j + 1) * nxi] = uu / rho
    return xc, yc, u_lines


def main() -> None:
    case = json.loads((CASE_DIR / "case.json").read_text())
    params = case["params"]
    final_time = params["final_time"]
    A, k, nu = params["amplitude"], params["wavenumber"], params["kinematic_viscosity"]
    FIG_DIR.mkdir(exist_ok=True)

    runs = [("2x8xP1", (2, 8), 1), ("2x12xP1", (2, 12), 1), ("2x8xP2", (2, 8), 2)]
    data = {}
    for label, ncells, degree in runs:
        _x, _y, coeff, meta = solve_shear_wave_dg_2d(
            ncells=ncells, degree=degree, final_time=final_time,
            amplitude=A, wavenumber=k, mu=params["mu"],
            pressure=params["pressure"], temperature=params["temperature"],
            cfl=params["cfl"], cfl_viscous=params["cfl_viscous"],
        )
        data[label] = {"coeff": coeff.numpy(), "ncells": ncells, "degree": degree,
                       "steps": meta["steps"]}
        print(f"[{label}] steps={meta['steps']}", flush=True)

    # ---------------- figure 1: field heatmap + profile ----------------
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    ax = axes[0]
    xd, yd, u_dense = _dense_u(data["2x8xP1"]["coeff"], 1, nxi=9)
    mesh = ax.pcolormesh(xd, yd, u_dense.T, shading="nearest", cmap="RdBu_r")
    fig.colorbar(mesh, ax=ax, label="$u_h$")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_title("$u_h(x,y)$ at $t=0.1$, P1 (2,8): shear mode, $v=0$")

    ax = axes[1]
    y_fine = np.linspace(0.0, 1.0, 400)
    decay = np.exp(-nu * k ** 2 * final_time)
    ax.plot(y_fine, A * np.sin(k * y_fine) * decay, "k-", lw=1.5,
            label=r"exact $A\sin(ky)e^{-\nu k^2 t}$")
    markers = ["o", "s", "^"]
    for (label, _nc, _deg), marker in zip(runs, markers):
        _xd, yd2, u_lines = _dense_u(data[label]["coeff"], data[label]["degree"])
        mid = u_lines.shape[0] // 2  # x = 0.5 vertical slice
        ax.plot(yd2, u_lines[mid, :], marker, ms=2.0, lw=0.7,
                alpha=0.7, label=f"DG {label}")
    ax.set_xlabel("$y$")
    ax.set_ylabel("$u$")
    ax.set_title("velocity profile at $t=0.1$: DG vs exact")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "shear_wave_field.png", dpi=150)
    plt.close(fig)
    print("figure ->", FIG_DIR / "shear_wave_field.png", flush=True)

    # ---------------- figure 2: convergence ----------------
    results = json.loads((CASE_DIR / "results.json").read_text())
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    p1 = [r for r in results["runs"] if r["degree"] == 1]
    p2 = [r for r in results["runs"] if r["degree"] == 2]
    ny1 = np.array([r["ncells"][1] for r in p1], dtype=float)
    e1 = np.array([r["relative_l2_velocity_x"] for r in p1], dtype=float)
    ax.loglog(ny1, e1, "o-", label="DG P1 measured")
    ax.loglog(ny1, e1[0] * (ny1[0] / ny1) ** 2, "k--", label="slope 2 (P1 design)")
    ny2 = np.array([r["ncells"][1] for r in p2], dtype=float)
    e2 = np.array([r["relative_l2_velocity_x"] for r in p2], dtype=float)
    ax.loglog(ny2, e2, "s-", label="DG P2 measured")
    ax.loglog(ny2, e2[0] * (ny2[0] / ny2) ** 3, "k:", label="slope 3 (P2 design)")
    ax.set_xlabel("cells in $y$ (2 in $x$)")
    ax.set_ylabel(r"relative $L_2$ error of $u$ at $t=0.1$")
    ax.set_title("SIPG viscous operator: design-order convergence")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "shear_wave_convergence.png", dpi=150)
    plt.close(fig)
    print("figure ->", FIG_DIR / "shear_wave_convergence.png", flush=True)

    # ---------------- figure 3: decay envelope ----------------
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    times = np.linspace(0.0, final_time, 200)
    ax.plot(times, A * np.exp(-nu * k ** 2 * times), "k-",
            label=rf"analytic $A\,e^{{-\nu k^2 t}}$ ($\nu k^2={nu * k ** 2:.2f}$)")
    for (label, _nc, _deg), marker in zip(runs, markers):
        amp = next(r["mode_amplitude"] for r in results["runs"]
                   if r["label"] == label)
        ax.plot([final_time], [amp], marker, label=f"DG {label} mode amplitude")
    ax.set_xlabel("time")
    ax.set_ylabel("shear-mode amplitude")
    ax.set_title("viscous decay of the shear mode")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "shear_wave_decay.png", dpi=150)
    plt.close(fig)
    print("figure ->", FIG_DIR / "shear_wave_decay.png", flush=True)


if __name__ == "__main__":
    main()
