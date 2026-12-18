#!/usr/bin/env python3
"""Generate figures for the DG-ADVECT-2D-CONE benchmark report.

Reads the stored fields.npz (100x100 declared run) and the three
results.json (n25 / n50 / n100) and produces:
  * fig1_cone_field.png   -- initial / final / exact nodal fields (2D heatmap)
                             + radial profile comparison (numerical vs exact)
  * fig2_cone_convergence.png -- relative L2 / L1 error vs mesh size (log-log)
                             + projection-error separation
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

REPO = Path(__file__).resolve().parents[2]
BENCH = REPO / "benchmarks" / "DG-ADVECT-2D-CONE"
sys.path.insert(0, str(REPO))

# ---------------------------------------------------------------------------
# 1. Field plot from the declared 100x100 run
# ---------------------------------------------------------------------------
f = np.load(BENCH / "runs" / "n100" / "fields.npz")
# xq/yq are (nx, nq) / (ny, nq) quadrature-node coordinates; take cell centres
xc = f["xq"].mean(axis=1)          # (nx,)
yc = f["yq"].mean(axis=1)          # (ny,)
u0, u1, uex = f["u0"], f["u1"], f["uex"]   # (nx, ny, nq, nq) nodal fields

# collapse to cell-centre values (average over quadrature nodes)
u0c = u0.mean(axis=(2, 3))
u1c = u1.mean(axis=(2, 3))
uexc = uex.mean(axis=(2, 3))

nx, ny = u0c.shape
hx = xc[1] - xc[0] if nx > 1 else 1.0
hy = yc[1] - yc[0] if ny > 1 else 1.0
extent = (xc[0] - 0.5 * hx, xc[-1] + 0.5 * hx, yc[0] - 0.5 * hy, yc[-1] + 0.5 * hy)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, (uu, tt) in zip(axes, [(u0c, "initial u(0)"), (u1c, "final u(T=1)"),
                               (uexc, "exact u(T=1)")]):
    im = ax.imshow(uu.T, origin="lower", extent=extent, cmap="viridis",
                   vmin=0.0, vmax=1.0, aspect="equal")
    ax.set_title(tt)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(im, ax=ax, shrink=0.85)
fig.suptitle("DG-ADVECT-2D-CONE: LeVeque C0 cone, 100x100 P2, CFL 0.5, "
             "one full revolution (cell-centre nodal values)")
fig.tight_layout()
fig.savefig(BENCH / "fig1_cone_field.png", dpi=150)
plt.close(fig)

# radial profile comparison (numerical vs exact), binned by r
cx, cy = 0.5, 0.5
r_all = np.sqrt((xc[:, None] - cx) ** 2 + (yc[None, :] - cy) ** 2).ravel()
u1_all = u1c.ravel()
uex_all = uexc.ravel()
bins = np.linspace(0.0, 0.25, 51)
r_mid = 0.5 * (bins[:-1] + bins[1:])
u1_bin = np.array([u1_all[(r_all >= a) & (r_all < b)].mean()
                   for a, b in zip(bins[:-1], bins[1:])])
uex_bin = np.array([uex_all[(r_all >= a) & (r_all < b)].mean()
                    for a, b in zip(bins[:-1], bins[1:])])

fig, ax = plt.subplots(figsize=(7, 4.6))
ax.plot(r_mid, uex_bin, "k-", lw=2, label="exact (cone)")
ax.plot(r_mid, u1_bin, "r--", lw=1.5, label="DG P2 (100x100)")
ax.axvline(0.15, color="gray", ls=":", label="support radius r=0.15")
ax.set_xlabel("r = |x - (0.5,0.5)|")
ax.set_ylabel("u (radially binned cell-centre value)")
ax.set_title("Radial profile after one revolution (numerical vs exact)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(BENCH / "fig1b_cone_radial.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 2. Convergence plot from n25 / n50 / n100
# ---------------------------------------------------------------------------
rows = []
for n in (25, 50, 100):
    rec = json.loads((BENCH / "runs" / f"n{n}" / "results.json").read_text())
    rows.append((n, rec["metrics"]["relative_l2_global"],
                 rec["metrics"]["relative_l1_global"],
                 rec["metrics"]["projection_relative_l2_global"],
                 rec["metrics"]["mass_drift_rel"]))
rows.sort()

fig, ax = plt.subplots(figsize=(7, 4.6))
ns = [r[0] for r in rows]
l2 = [r[1] for r in rows]
l1 = [r[2] for r in rows]
proj = [r[3] for r in rows]
ax.loglog(ns, l2, "o-", label="relative L2 (total)")
ax.loglog(ns, l1, "s--", label="relative L1 (total)")
ax.loglog(ns, proj, "^-", label="relative L2 (projection)")
# reference O(h^1.5) and O(h^2) slopes
h = np.array(ns) / 100.0
ax.loglog(ns, 4e-3 * h ** 1.5, ":", color="gray", label="O(h^1.5) ref")
ax.loglog(ns, 4e-3 * h ** 2.0, ":", color="darkgray", label="O(h^2) ref")
ax.axhline(2e-2, color="red", ls="--", lw=1.2, label="tolerance 2%")
ax.set_xlabel("cells per side (N)")
ax.set_ylabel("relative error")
ax.set_title("DG-ADVECT-2D-CONE: error vs mesh size (P2, CFL 0.5, T=1)")
ax.legend()
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(BENCH / "fig2_cone_convergence.png", dpi=150)
plt.close(fig)

# print the numbers for the report (zero-hand-copy)
print("=== convergence table ===")
for n, l2v, l1v, pv, md in rows:
    print(f"  N={n:3d}  rel_L2={l2v:.6e}  rel_L1={l1v:.6e}  proj_L2={pv:.6e}  mass_drift={md:.3e}")
print("  orders: 25->50 L2 =", math.log2(rows[0][1] / rows[1][1]),
      " 50->100 L2 =", math.log2(rows[1][1] / rows[2][1]))
print("  figures written to", BENCH)
