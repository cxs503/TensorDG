#!/usr/bin/env python3
"""Generate audit report figure: numerical vs exact profiles at t=0.02."""
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "/root/tp-agent/work/m33435"
sys.path.insert(0, BASE)

GAMMA = 1.4
LEFT = (1.0, 0.0, 0.01)
RIGHT = (1.0, 0.0, 100.0)
T = 0.02
X0 = 0.5
NCELLS = 200

from tensordg.euler_dg_1d import solve_euler_dg_1d
from benchmarks.riemann_exact import cell_averages

x, coeff, meta = solve_euler_dg_1d(
    left_state=LEFT, right_state=RIGHT,
    ncells=NCELLS, degree=1, final_time=T,
    diaphragm=X0, domain=(0.0, 1.0),
    cfl=0.2, device="cpu", dtype=torch.float64,
    limiter="tvb", tvb_constant=1.0, limiter_stage="every",
)
cons = coeff[:, 0, :].detach().cpu().numpy()
x_np = x.detach().cpu().numpy()
rho = cons[:, 0]
u = cons[:, 1] / rho
p = (GAMMA - 1.0) * (cons[:, 2] - 0.5 * cons[:, 1] ** 2 / rho)

_, exact = cell_averages(NCELLS, T, LEFT, RIGHT, diaphragm=X0,
                         domain=(0.0, 1.0), quadrature_order=8, gamma=GAMMA)

fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True, layout="constrained")
panels = [
    ("density $\\rho$", rho, exact["density"], "left shock (compression 5.99)"),
    ("velocity $u$", u, exact["velocity"], "star flow $u^*=-6.196$"),
    ("pressure $p$", p, exact["pressure"], "star plateau $p^*=46.095$"),
]
for ax, (name, num, ex, note) in zip(axes, panels):
    ax.plot(x_np, ex, "k-", lw=1.5, label="exact (8-pt Gauss cell avg)")
    ax.plot(x_np, num, "r--", lw=1.2, label="DG P1 HLLC TVB (N=200)")
    ax.set_ylabel(name)
    ax.grid(alpha=0.3)
    ax.annotate(note, xy=(0.02, 0.9), xycoords="axes fraction", fontsize=9)
axes[0].legend(loc="lower right", fontsize=9)
axes[2].set_xlabel("x")
axes[2].axvline(0.35125, color="b", ls=":", lw=1)
axes[2].annotate("exact shock x=0.35125\nnumerical 0.3425 (2.5%)",
                 xy=(0.35125, 0.05), xycoords="data", fontsize=8, color="b")
fig.suptitle("Toro (2009) Table 4.1 test 4: pL=0.01, pR=100, t=0.02\n"
             "audit m33435 independent rerun (bit-identical to m33425)", fontsize=11)
out = BASE + "/benchmarks/DG-EULER-1D-TORO-TEST4/audit_fig_toro_test4.png"
fig.savefig(out, dpi=130)
print("saved", out)
