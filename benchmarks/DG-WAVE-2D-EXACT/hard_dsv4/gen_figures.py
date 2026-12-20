#!/usr/bin/env python3
"""Generate the result figures for the DG-WAVE-2D-EXACT hard_dsv4 report.

Figure 1: the numerical pressure field at t=1/sqrt(2) (32 cells, P2, on the
[0,2]^2 periodic domain) vs the exact standing wave, along the line y=0.5.
Figure 2: the relative L2 error at the first minimum across the resolution
ladder (16/32 cells, log-log).
"""
from __future__ import annotations

import json
import math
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

from fix_wave import run_dirichlet_wave_via_periodic
from tensordg.acoustics import acoustic_sine_wave_exact

T_MIN = 1.0 / math.sqrt(2.0)


def main():
    # ---- figure 1: pressure profile along y=0.5 at t=1/sqrt(2) ------------
    nx = 32
    res, medium = run_dirichlet_wave_via_periodic(
        nx=nx, degree=2, final_time=1.0, c=1.0, cfl=0.2,
        snapshot_times=[T_MIN],
    )
    x, y = res.quadrature_grid()
    exact = acoustic_sine_wave_exact(x, y, T_MIN, medium=medium)
    p_num = res.pressure(coeff=res.snapshots[T_MIN])   # (nx, nx, nq, nq)
    p_ex = exact[..., 0]
    # line y=0.5: pick the cell row whose center is closest, middle quadrature col
    yc = (torch.arange(nx, dtype=torch.float64) + 0.5) * (2.0 / nx)
    j = int(torch.argmin(torch.abs(yc - 1.0)).item())   # y=1.0 is the center of [0,2]^2
    # the [0,1]^2 sub-domain is the first nx/2 cells; y=0.5 is at cell j=nx/4
    j = int(torch.argmin(torch.abs(yc - 0.5)).item())
    x_line = x[j, :, :, 1].numpy().ravel()
    p_num_line = p_num[j, :, :, 1].numpy().ravel()
    p_ex_line = p_ex[j, :, :, 1].numpy().ravel()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x_line, p_num_line, "o-", ms=4, label="DG numerical (P2, 32 cells)")
    ax.plot(x_line, p_ex_line, "-", lw=1.5, label="exact standing wave")
    ax.set_xlabel("x (y = 0.5)")
    ax.set_ylabel("p(x, 0.5, t=1/sqrt(2))")
    ax.set_title("DG-WAVE-2D-EXACT: numerical vs exact (first minimum)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(ROOT, "artifacts", "agentbench", "DG-WAVE-2D-EXACT",
                       "dsv4", "wave_profile.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)

    # ---- figure 2: convergence ladder --------------------------------------
    with open(os.path.join(HERE, "results.json")) as fh:
        resj = json.load(fh)
    rows = resj["rows"]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot([r["nx"] for r in rows], [r["rel_l2_at_first_min"] for r in rows],
            "o-")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("ncells")
    ax.set_ylabel("rel L2 @ t=1/sqrt(2)")
    ax.set_title("Convergence of the periodic-on-[0,2]^2 wave solver")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    out2 = os.path.join(ROOT, "artifacts", "agentbench", "DG-WAVE-2D-EXACT",
                        "dsv4", "wave_convergence.png")
    fig.savefig(out2, dpi=150)
    plt.close(fig)
    print("figures written:", out, out2)


if __name__ == "__main__":
    main()
