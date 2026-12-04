#!/usr/bin/env python3
"""Generate audit figure for the independent re-verification (m29979).

Shows: (1) h-convergence of the independent dense-quadrature L2 error vs the
exact exponential layer (all Pe, all p), with the design-order slope p+1;
(2) the DG P2 profile vs the exact layer at Pe=10 and Pe=100;
(3) face-flux deviation vs h (converges to 0).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from tensordg.advection_diffusion_1d import (
    face_fluxes,
    sample_solution,
    solve_advection_diffusion_1d,
)

audit = json.loads((HERE / "audit.json").read_text())
results = json.loads((HERE / "results.json").read_text())
convergence = results["convergence"]

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
for ax, pe in zip(axes, (1.0, 10.0, 100.0)):
    for deg in (1, 2, 3):
        rows = convergence[f"pe{pe:g}_p{deg}"]
        ax.loglog([r["h"] for r in rows], [r["absolute_l2"] for r in rows],
                  "o-", label=f"DG p={deg}")
    # design-order reference slopes (anchored at the finest point)
    for deg, slope in ((1, 2), (2, 3), (3, 4)):
        rows = convergence[f"pe{pe:g}_p{deg}"]
        h0, e0 = rows[-1]["h"], rows[-1]["absolute_l2"]
        hs = np.array([h0, h0 * 4])
        ax.plot(hs, e0 * (hs / h0) ** slope, "k--", lw=0.8, alpha=0.5)
    ax.set_xlabel("h")
    ax.set_ylabel(r"$\|u_h-u_{\rm exact}\|_{L^2}$")
    ax.set_title(f"Pe = {pe:g}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
fig.suptitle("Independent re-verification (m29979): h-convergence vs exact exponential layer")
fig.tight_layout()
fig.savefig(HERE / "fig_audit_convergence.png", dpi=100)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
for ax, pe, ns in zip(axes, (10.0, 100.0), ((16, 64), (32, 128))):
    xs = np.linspace(0.0, 1.0, 400)
    ex = np.array([(math.expm1(pe * x)) / math.expm1(pe) for x in xs])
    ax.plot(xs, ex, "k-", lw=2, label="exact (independent)")
    for n in ns:
        c, cf, _ = solve_advection_diffusion_1d(ncells=n, degree=2, peclet=pe)
        xq, vals = sample_solution(c, cf)
        ax.plot(xq.numpy(), vals.numpy(), ".-", label=f"DG P2, n={n}")
    ax.set_xlabel("x")
    ax.set_ylabel("u")
    ax.set_title(f"Pe = {pe:g}: layer resolution")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "fig_audit_profiles.png", dpi=100)
plt.close(fig)

# flux deviation vs h
fig, ax = plt.subplots(figsize=(6.5, 4.2))
flux_conv = results["flux_convergence"]
ns = [int(k[1:]) for k in flux_conv]
devs = [flux_conv[f"n{n}"] for n in ns]
ax.loglog(ns, devs, "o-", label="max |a u - D u' - J| (Pe=10, p=2)")
ax.set_xlabel("ncells")
ax.set_ylabel("face-flux deviation")
ax.set_title("Flux consistency: deviation -> 0 with h")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "fig_audit_flux.png", dpi=100)
plt.close(fig)

print("figures written:", [f.name for f in HERE.glob("fig_audit_*.png")])
