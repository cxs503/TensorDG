#!/usr/bin/env python3
"""Generate independent-audit figures for the DG-ADVECT-2D-CONE R1 review (m32939).

Reads the independent re-run artifacts (runs/rerun_n100_fields_m32939.npz,
runs/rerun_n100_m32939.json) plus the m32901 n25/n50 results (read-only
reference) and produces:
  * audit_fig1_cone_field.png   -- initial / final / exact nodal fields (2D heatmap)
                                  + radial profile comparison (numerical vs exact)
  * audit_fig2_cone_convergence.png -- relative L2 / L1 error vs mesh size (log-log)
                                  + projection-error separation + tolerance line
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
RUNS = REPO / "runs"
sys.path.insert(0, str(REPO))

# ---------------------------------------------------------------------------
# 1. Field plot from the independent 100x100 re-run
# ---------------------------------------------------------------------------
f = np.load(RUNS / "rerun_n100_fields_m32939.npz")
xc = f["xq"].mean(axis=1)          # (nx,)
yc = f["yq"].mean(axis=1)          # (ny,)
u0, u1, uex = f["u0"], f["u1"], f["uex"]   # (nx, ny, nq, nq) nodal fields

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
fig.suptitle("DG-ADVECT-2D-CONE (independent R1 re-run): LeVeque C0 cone, "
             "100x100 P2, CFL 0.5, one full revolution")
fig.tight_layout()
fig.savefig(BENCH / "audit_fig1_cone_field.png", dpi=150)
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
ax.plot(r_mid, u1_bin, "r--", lw=1.5, label="DG P2 (100x100, re-run)")
ax.axvline(0.15, color="gray", ls=":", label="support radius r=0.15")
ax.set_xlabel("r = |x - (0.5,0.5)|")
ax.set_ylabel("u (radially binned cell-centre value)")
ax.set_title("Radial profile after one revolution (independent re-run vs exact)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(BENCH / "audit_fig1b_cone_radial.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 2. Convergence plot: independent n100 + m32901 n25/n50 (read-only reference)
# ---------------------------------------------------------------------------
rows = []
# independent n100 (this review)
rec = json.loads((RUNS / "rerun_n100_m32939.json").read_text())
rows.append((100, rec["metrics"]["relative_l2_global"],
             rec["metrics"]["relative_l1_global"],
             rec["metrics"]["projection_relative_l2_global"],
             rec["metrics"]["mass_drift_rel"]))
# m32901 n25 / n50 (read-only reference worktree, verified consistent with
# this review's independent local n25 = 2.375393e-02)
for n in (25, 50):
    p = Path("/root/tp-agent/work/m32901/benchmarks/DG-ADVECT-2D-CONE/runs") / f"n{n}" / "results.json"
    r = json.loads(p.read_text())
    rows.append((n, r["metrics"]["relative_l2_global"],
                 r["metrics"]["relative_l1_global"],
                 r["metrics"]["projection_relative_l2_global"],
                 r["metrics"]["mass_drift_rel"]))
rows.sort()

fig, ax = plt.subplots(figsize=(7, 4.6))
ns = [r[0] for r in rows]
l2 = [r[1] for r in rows]
l1 = [r[2] for r in rows]
proj = [r[3] for r in rows]
ax.loglog(ns, l2, "o-", label="relative L2 (total)")
ax.loglog(ns, l1, "s--", label="relative L1 (total)")
ax.loglog(ns, proj, "^-", label="relative L2 (projection)")
h = np.array(ns) / 100.0
ax.loglog(ns, 4e-3 * h ** 1.5, ":", color="gray", label="O(h^1.5) ref")
ax.loglog(ns, 4e-3 * h ** 2.0, ":", color="darkgray", label="O(h^2) ref")
ax.axhline(2e-2, color="red", ls="--", lw=1.2, label="tolerance 2%")
ax.set_xlabel("cells per side (N)")
ax.set_ylabel("relative error")
ax.set_title("DG-ADVECT-2D-CONE (R1 audit): error vs mesh size (P2, CFL 0.5, T=1)")
ax.legend()
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(BENCH / "audit_fig2_cone_convergence.png", dpi=150)
plt.close(fig)

print("=== convergence table (audit) ===")
for n, l2v, l1v, pv, md in rows:
    print(f"  N={n:3d}  rel_L2={l2v:.6e}  rel_L1={l1v:.6e}  proj_L2={pv:.6e}  mass_drift={md:.3e}")
print("  orders: 25->50 L2 =", math.log2(rows[0][1] / rows[1][1]),
      " 50->100 L2 =", math.log2(rows[1][1] / rows[2][1]))
print("  figures written to", BENCH)
