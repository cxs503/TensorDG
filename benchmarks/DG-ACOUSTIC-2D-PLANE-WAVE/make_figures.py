#!/usr/bin/env python3
"""Generate report figures for DG-ACOUSTIC-2D-PLANE-WAVE (m33426 R1).

Figures (all numbers injected from results.json / live solver runs -- no
hand-copied values):

  figs/field_t0_t1.png   pressure field at t=0 and t=T (P2, nx=16): the
                         periodic plane wave returns to its initial state
                         after one period (self-anchoring).
  figs/convergence.png   relative L2 error of the pressure at t=T vs cells
                         per wavelength for P1/P2/P3, with the design-order
                         p+1 reference lines.
  figs/profiles_t1.png   numerical vs exact pressure profile at t=T for
                         P2/P3 (nx=16) and the error field.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from tensordg.acoustics import AcousticMedium, solve_acoustic_2d

C = 1.0
RHO = 1.0
K = 2.0 * math.pi


def run(nx, degree):
    medium = AcousticMedium(rho=RHO, c=C)

    def init(x, y):
        p = torch.sin(K * x)
        u = p / (RHO * C)
        v = torch.zeros_like(p)
        return torch.stack([p, u, v], dim=-1)

    res = solve_acoustic_2d(
        init, nx=nx, ny=2, degree=degree, final_time=1.0,
        length_x=1.0, length_y=1.0, medium=medium, cfl=0.2,
        snapshot_times=[0.0, 1.0], dtype=torch.float64)
    x, y = res.quadrature_grid()
    return res, x, y


def main() -> None:
    results = json.load(open(os.path.join(HERE, "results.json")))
    figdir = os.path.join(HERE, "figs")
    os.makedirs(figdir, exist_ok=True)

    # ---- figure 1: field at t=0 and t=T (P2 nx=16) ------------------------
    res, x, y = run(16, 2)
    p0 = res.pressure(res.snapshots[0.0])
    pT = res.pressure(res.snapshots[1.0])
    # collapse the y direction (field is y-invariant): average over ny, p+1
    # field is y-invariant: take the first y-slice (any slice is identical)
    p0_1d = p0[:, 0, :, 0].numpy()
    pT_1d = pT[:, 0, :, 0].numpy()
    x1d = x[:, 0, :, 0].numpy()

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.plot(x1d, p0_1d, "b-", lw=2, label="exact p(x, 0) = sin(2$\\pi x$)")
    ax.plot(x1d, pT_1d, "r--", lw=2, label="DG P2, nx=16 at t=T=1")
    ax.set_xlabel("x")
    ax.set_ylabel("p")
    ax.set_title("Periodic plane wave after one period (self-anchored)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "field_t0_t1.png"), dpi=100)
    plt.close(fig)

    # ---- figure 2: convergence ---------------------------------------------
    degs = [1, 2, 3]
    nxs = [8, 16]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for d in degs:
        errs = [results["runs"][f"P{d}_nx{n}"]["rel_l2_pressure_tT"] for n in nxs]
        cpw = [n * (d + 1) for n in nxs]  # quadrature points per wavelength
        ax.loglog(cpw, errs, "o-", label=f"P{d} (design order {d + 1})")
        # design-order reference line through the fine point
        slope = d + 1
        ax.loglog([cpw[-1] / 2, cpw[-1]],
                 [errs[-1] * (0.5) ** slope, errs[-1]],
                 ":", color=ax.lines[-1].get_color())
    ax.set_xlabel("quadrature points per wavelength")
    ax.set_ylabel("relative L2 error of p at t=T")
    ax.set_title("Design-order convergence (nx 8 $\\to$ 16, ny=2)")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "convergence.png"), dpi=100)
    plt.close(fig)

    # ---- figure 3: profiles at t=T ------------------------------------------
    res2, x2, y2 = run(16, 2)
    res3, x3, y3 = run(16, 3)
    pT2 = res2.pressure(res2.snapshots[1.0])[:, 0, :, 0].numpy()
    pT3 = res3.pressure(res3.snapshots[1.0])[:, 0, :, 0].numpy()
    x1d2 = x2[:, 0, :, 0].numpy()
    x1d3 = x3[:, 0, :, 0].numpy()
    pe2 = np.sin(K * (x1d2 - C * 1.0))
    pe3 = np.sin(K * (x1d3 - C * 1.0))

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 6.0), sharex=True)
    a1.plot(x1d2, pe2, "k-", lw=2, label="exact at t=T")
    a1.plot(x1d2, pT2, "b--", lw=1.5, label="DG P2 nx=16")
    a1.plot(x1d3, pT3, "r:", lw=1.5, label="DG P3 nx=16")
    a1.set_ylabel("p")
    a1.set_title("Pressure profile after one period (nx=16)")
    a1.legend()
    a1.grid(alpha=0.3)
    a2.plot(x1d2, pT2 - pe2, "b-", lw=1.5, label="P2 error")
    a2.plot(x1d3, pT3 - pe3, "r-", lw=1.5, label="P3 error")
    a2.set_xlabel("x")
    a2.set_ylabel("p_num - p_exact")
    a2.legend()
    a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "profiles_t1.png"), dpi=100)
    plt.close(fig)

    print("figures written to", figdir)


if __name__ == "__main__":
    main()
