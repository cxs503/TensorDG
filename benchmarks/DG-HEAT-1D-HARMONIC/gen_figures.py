#!/usr/bin/env python3
"""Generate report figures for benchmark DG-HEAT-1D-HARMONIC (m31621).

Figures (written next to this file):
  fig1_field.png      DG vs exact temperature field (P2, 32 cells, omega=1)
  fig2_convergence.png L2 error vs mesh refinement per degree (omega=1 and 80)
  fig3_flux.png       Fourier face-flux consistency (P2, 32 cells, omega=1)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensordg import solve_harmonic_heat_1d

K, C = 2.3, 1.7
WALLS = (0.8 + 0.3j, -0.4 + 0.6j)
SOURCE = 0.7 - 1.1j


def exact(omega: float):
    import cmath

    wave = cmath.sqrt(1j * omega * C / K)
    p = SOURCE / (1j * omega * C)
    A = (WALLS[0] - p) / cmath.sinh(wave)
    B = (WALLS[1] - p) / cmath.sinh(wave)

    def U(x):
        return p + A * cmath.sinh(wave * (1.0 - x)) + B * cmath.sinh(wave * x)

    def q(x):
        return K * wave * (A * cmath.cosh(wave * (1.0 - x)) - B * cmath.cosh(wave * x))

    return U, q


def dg_field(centers, coeff, npts=401):
    """Evaluate the DG polynomial field on a uniform fine grid."""
    degree = coeff.shape[1] - 1
    h = 1.0 / centers.numel()
    x = torch.linspace(0.0, 1.0, npts)
    cell = torch.clamp((x / h).floor(), 0, centers.numel() - 1).long()
    xi = (x - (cell + 0.5) * h) / (0.5 * h)
    vals = torch.zeros(npts, dtype=torch.complex128)
    for k in range(degree + 1):
        c = np.zeros(k + 1)
        c[-1] = 1.0
        pk = np.polynomial.legendre.legval(xi.numpy(), c)
        vals = vals + coeff[cell, k] * torch.as_tensor(pk, dtype=torch.float64)
    return x, vals


def main():
    results = json.loads((HERE / "results.json").read_text())
    omega = 1.0
    ncells, degree = 32, 2
    centers, coeff, flux = solve_harmonic_heat_1d(
        omega, ncells=ncells, degree=degree, conductivity=K, capacity=C,
        wall_values=WALLS, source=SOURCE,
    )
    U, q = exact(omega)
    xf = np.linspace(0.0, 1.0, 401)
    Ue = np.array([U(x) for x in xf])
    qe = np.array([q(x) for x in xf])
    xdg, udg = dg_field(centers, coeff)
    xdg = xdg.numpy()
    udg = udg.numpy()

    # ---- fig 1: field comparison -------------------------------------------
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    ax[0, 0].plot(xf, Ue.real, "k-", lw=2, label="exact Re U")
    ax[0, 0].plot(xdg, udg.real, "r--", lw=1.2, label="DG P2/32 Re U")
    ax[0, 0].set_title("Real part of U (omega=1)")
    ax[0, 0].legend()
    ax[0, 1].plot(xf, Ue.imag, "k-", lw=2, label="exact Im U")
    ax[0, 1].plot(xdg, udg.imag, "r--", lw=1.2, label="DG P2/32 Im U")
    ax[0, 1].set_title("Imaginary part of U (omega=1)")
    ax[0, 1].legend()
    ax[1, 0].plot(xf, np.abs(Ue), "k-", lw=2, label="exact |U|")
    ax[1, 0].plot(xdg, np.abs(udg), "r--", lw=1.2, label="DG |U|")
    ax[1, 0].set_title("Magnitude |U|")
    ax[1, 0].legend()
    ax[1, 1].plot(xf, np.angle(Ue), "k-", lw=2, label="exact phase")
    ax[1, 1].plot(xdg, np.angle(udg), "r--", lw=1.2, label="DG phase")
    ax[1, 1].set_title("Phase of U (rad)")
    ax[1, 1].legend()
    for a in ax.ravel():
        a.grid(alpha=0.3)
    fig.suptitle("DG-HEAT-1D-HARMONIC: complex thermal wave, P2, 32 cells, omega=1")
    fig.tight_layout()
    fig.savefig(HERE / "fig1_field.png", dpi=80)
    plt.close(fig)

    # ---- fig 2: convergence -------------------------------------------------
    runs = results["runs"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for col, om in enumerate((1.0, 80.0)):
        for degree, style in ((1, "o-"), (2, "s-"), (3, "^-")):
            pts = [r for r in runs if r["omega"] == om and r["degree"] == degree]
            ax[col].loglog([r["cells"] for r in pts], [r["temperature_l2"] for r in pts],
                           style, ms=6, label=f"P{degree}")
        base = next(r for r in runs if r["omega"] == om and r["degree"] == 2 and r["cells"] == 8)
        ax[col].loglog([8, 32], [base["temperature_l2"], base["temperature_l2"] / 8**3],
                       "k:", lw=1, label="slope 3 (P2 optimal)")
        ax[col].set_title(f"omega={om:g}")
        ax[col].set_xlabel("ncells")
        ax[col].grid(alpha=0.3, which="both")
        ax[col].legend(fontsize=8)
    ax[0].set_ylabel("temperature L2 error")
    fig.suptitle("Convergence: SIPG harmonic heat, L2 error vs mesh (all orders optimal p+1)")
    fig.tight_layout()
    fig.savefig(HERE / "fig2_convergence.png", dpi=80)
    plt.close(fig)

    # ---- fig 3: face-flux consistency ---------------------------------------
    faces = np.linspace(0.0, 1.0, ncells + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].plot(xf, qe.real, "k-", lw=2, label="exact Re q")
    ax[0].plot(xf, qe.imag, "k:", lw=2, label="exact Im q")
    ax[0].plot(faces, flux.real.numpy(), "ro", ms=5, label="DG face flux Re")
    ax[0].plot(faces, flux.imag.numpy(), "b^", ms=5, label="DG face flux Im")
    ax[0].set_title("Fourier face flux q(x) = -k U'(x), P2/32, omega=1")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    err = np.abs(flux.numpy() - np.array([q(x) for x in faces]))
    ax[1].semilogy(faces, err, "r-o", ms=4)
    ax[1].set_title(f"face-flux error (max {err.max():.2e})")
    ax[1].set_xlabel("face x")
    ax[1].set_ylabel("|q_DG - q_exact|")
    ax[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(HERE / "fig3_flux.png", dpi=80)
    plt.close(fig)

    print("figures written:", sorted(p.name for p in HERE.glob("fig*.png")))


if __name__ == "__main__":
    main()
