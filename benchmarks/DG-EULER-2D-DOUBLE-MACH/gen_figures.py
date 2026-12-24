#!/usr/bin/env python3
"""Generate report figures for the R3 independent review (m34912).

Figure 1: density contour of the committed 256x64 field at t=0.2, with the
three-shock-theory triple-point trajectory and the measured vs theory triple
points marked.
Figure 2: convergence ladder (position error in cells vs grid) + FRONT_LEVEL
sensitivity of the local-max detector.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
NPZ = (ROOT / "validation" / "dmr" / "triple_point" / "p1_256x64_t020"
       / "density_p1_256x64_t0.200.npz")
ir = json.loads((HERE / "independent_review.json").read_text())
rp = json.loads((HERE / "robustness_probe.json").read_text())

X_HINGE = 1.0 / 6.0
CHI = math.radians(7.734945255733087)
Q = 12.6446163
T = 0.2
X_TH = X_HINGE + Q * math.cos(CHI) * T
Y_TH = Q * math.sin(CHI) * T
CELL = math.hypot(4.0 / 256, 1.0 / 64)
TOL_CELLS = 0.05 * Q * T / CELL

z = np.load(NPZ)
rho = z["density"]
xc = np.asarray(z["x"], dtype=float).ravel()
yc = np.asarray(z["y"], dtype=float).ravel()
X, Y = np.meshgrid(xc, yc, indexing="ij")

mA = ir["measurement_independent"]["detector_A_local_max"]
X_M, Y_M = mA[0], mA[1]

# ---------------- Figure 1: density + trajectory ----------------
fig, ax = plt.subplots(figsize=(7.2, 4.6))
cs = ax.contourf(X, Y, rho, levels=18, cmap="viridis")
fig.colorbar(cs, ax=ax, label="density")
# theory trajectory from the hinge
tt = np.linspace(0, 0.22, 50)
ax.plot(X_HINGE + Q * math.cos(CHI) * tt, Q * math.sin(CHI) * tt,
        "r--", lw=1.8, label="three-shock theory trajectory")
ax.plot([X_TH], [Y_TH], "r*", ms=16, label=f"theory T(0.2)=({X_TH:.3f},{Y_TH:.3f})")
ax.plot([X_M], [Y_M], "wo", mfc="none", mec="orange", ms=13, mew=2.2,
        label=f"measured ({X_M:.3f},{Y_M:.3f})")
# tolerance circle (in x-units)
ax.add_patch(plt.Circle((X_TH, Y_TH), TOL_CELLS * CELL, fill=False,
                        ec="orange", ls=":", lw=1.6,
                        label=f"tolerance {TOL_CELLS:.2f} cells"))
ax.set_xlim(0, 4)
ax.set_ylim(0, 1)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("2D double Mach reflection (M=10, 60 deg), P1 256x64, t=0.2\n"
             "independent R3 review (m34912)")
ax.legend(loc="upper left", fontsize=7.5)
fig.tight_layout()
fig.savefig(HERE / "fig1_density_trajectory.png", dpi=150)
plt.close(fig)

# ---------------- Figure 2: ladder + level sensitivity ----------------
res = json.loads((HERE / "results.json").read_text())
lad = res.get("convergence_ladder", [])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 4.0))

# left: convergence ladder
grids, errs = [], []
for row in lad:
    if "distance_cells" in row and row["grid"]:
        ncells = row["grid"][0] * row["grid"][1]
        grids.append(ncells)
        errs.append(row["distance_cells"])
grids.append(256 * 64)
errs.append(ir["judged"]["per_detector"]["A_local_max"]["dist_cells"])
order = np.argsort(grids)
a1.semilogx([grids[i] for i in order], [errs[i] for i in order], "o-",
            color="tab:blue", label="position error (cells)")
a1.axhline(TOL_CELLS, color="orange", ls="--", lw=1.6,
           label=f"tolerance {TOL_CELLS:.2f} cells")
a1.set_xlabel("number of cells")
a1.set_ylabel("triple-point position error [cells]")
a1.set_title("convergence ladder (t=0.2)")
a1.grid(alpha=0.3, which="both")
a1.legend(fontsize=8)

# right: level sensitivity
lv = [2.0, 3.0, 4.0, 4.7, 5.5, 6.0, 7.0]
sens = rp["level_sensitivity_local_max"]
de = [sens[f"level_{v}"]["dist_cells"] for v in lv]
cols = ["tab:green" if sens[f"level_{v}"]["pass"] else "tab:red" for v in lv]
a2.plot(lv, de, "o-", color="tab:gray", lw=1.2)
a2.scatter(lv, de, c=cols, s=42, zorder=3)
a2.axhline(TOL_CELLS, color="orange", ls="--", lw=1.6,
           label=f"tolerance {TOL_CELLS:.2f} cells")
a2.axvline(4.7, color="tab:blue", ls=":", lw=1.4, label="committed level 4.7")
a2.set_xlabel("FRONT_LEVEL (density)")
a2.set_ylabel("position error [cells]")
a2.set_title("local-max detector level sensitivity")
a2.grid(alpha=0.3)
a2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "fig2_ladder_level.png", dpi=150)
plt.close(fig)

print("wrote fig1_density_trajectory.png, fig2_ladder_level.png")
print("ladder rows:", [(r.get("grid"), r.get("distance_cells")) for r in lad])
