#!/usr/bin/env python3
"""Generate report figures for DG-ACOUSTIC-1D-REFLECT (m35141)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from tensordg.acoustics_1d import AcousticMedium1D, solve_acoustic_1d

BASE = Path(__file__).resolve().parent
R_EXACT, T_EXACT = 1.0 / 3.0, 4.0 / 3.0
LENGTH, CENTER, SIGMA, A = 2.0, 0.25, 0.05, 1.0
FINAL_TIME = 1.5


def run(ncells=400, degree=1, cfl=0.5):
    m1 = AcousticMedium1D(rho=1.0, c=1.0)
    m2 = AcousticMedium1D(rho=2.0, c=1.0)
    media = [m1] * (ncells // 2) + [m2] * (ncells // 2)
    z1 = m1.impedance

    def ic(x):
        g = torch.exp(-((x - CENTER) ** 2) / SIGMA ** 2)
        return torch.stack([A * g, (A / z1) * g], dim=-1)

    res = solve_acoustic_1d(ncells=ncells, degree=degree, final_time=FINAL_TIME,
                            length=LENGTH, medium=media, cfl=cfl,
                            bc_left="dirichlet", bc_right="dirichlet", initial=ic)
    h = LENGTH / ncells
    x = (torch.arange(ncells) + 0.5) * h
    p = res.pressure().max(dim=1).values  # per-cell peak |p|
    return x, p, res


def fig_field():
    x, p, res = run()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, p, "b-", lw=1.5, label="DG solution $|p|$ (cell peak)")
    ax.axvline(1.0, color="k", ls="--", lw=1, label="interface $x_i=1$")
    ax.axhline(R_EXACT, color="r", ls=":", lw=1.2, label=f"exact $R={R_EXACT:.3f}$")
    ax.axhline(T_EXACT, color="g", ls=":", lw=1.2, label=f"exact $T={T_EXACT:.3f}$")
    ax.set_xlabel("x")
    ax.set_ylabel("pressure amplitude")
    ax.set_title("1D acoustic pulse at impedance interface, $t=1.5$\n"
                 "(reflected in medium 1, transmitted in medium 2)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(BASE / "fig_field.png", dpi=130)
    plt.close(fig)


def fig_convergence():
    # convergence of the reflected / transmitted peaks vs ncells
    ns = [100, 200, 400, 800]
    refs, transs = [], []
    for n in ns:
        m1 = AcousticMedium1D(rho=1.0, c=1.0)
        m2 = AcousticMedium1D(rho=2.0, c=1.0)
        media = [m1] * (n // 2) + [m2] * (n // 2)
        z1 = m1.impedance

        def ic(x):
            g = torch.exp(-((x - CENTER) ** 2) / SIGMA ** 2)
            return torch.stack([A * g, (A / z1) * g], dim=-1)

        res = solve_acoustic_1d(ncells=n, degree=1, final_time=FINAL_TIME,
                                length=LENGTH, medium=media, cfl=0.5,
                                bc_left="dirichlet", bc_right="dirichlet", initial=ic)
        pc = res.pressure().max(dim=1).values.abs()
        refs.append(pc[: n // 2].max().item())
        transs.append(pc[n // 2:].max().item())
    refs = np.array(refs); transs = np.array(transs)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogy(ns, np.abs(refs - R_EXACT) / R_EXACT, "o-", label="reflected $|R_h-R|/R$")
    ax.semilogy(ns, np.abs(transs - T_EXACT) / T_EXACT, "s-", label="transmitted $|T_h-T|/T$")
    ax.axhline(0.02, color="k", ls="--", lw=1, label="2% tolerance")
    ax.set_xlabel("ncells")
    ax.set_ylabel("relative error of peak amplitude")
    ax.set_title("Convergence of reflected / transmitted peaks to exact Riemann coefficients")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(BASE / "fig_convergence.png", dpi=130)
    plt.close(fig)
    print("refs:", np.round(refs, 5).tolist())
    print("transs:", np.round(transs, 5).tolist())


if __name__ == "__main__":
    fig_field()
    print("fig_field done")
    fig_convergence()
    print("fig_convergence done")
