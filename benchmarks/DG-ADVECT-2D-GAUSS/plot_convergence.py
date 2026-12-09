#!/usr/bin/env python3
"""Plot runs/convergence.json -> runs/convergence.png for DG-ADVECT-2D-GAUSS."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CASE_DIR = Path(__file__).resolve().parent
runs_dir = CASE_DIR / "runs"
data = json.loads((runs_dir / "convergence.json").read_text(encoding="utf-8"))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
if "mesh_P2" in data:
    rows = data["mesh_P2"]
    ns = [row["ncells"] for row in rows]
    e = [row["relative_l2"] for row in rows]
    axes[0].loglog(ns, e, "o-", label="P2 measured")
    axes[0].loglog(ns, [e[1] * (32.0 / n) ** 3 for n in ns], "k:",
                   label=r"$O(h^3)$ guide")
    eoc = data.get("eoc_mesh", [])
    axes[0].set_title("mesh convergence (EOC "
                      + " / ".join(f"{v:.2f}" for v in eoc) + ")")
axes[0].set_xlabel("cells per side")
axes[0].set_ylabel("relative L2 error")
axes[0].grid(True, which="both", alpha=0.3)
axes[0].legend()
if "degree_n32" in data:
    rows = data["degree_n32"]
    ds = [row["degree"] for row in rows]
    e = [row["relative_l2"] for row in rows]
    axes[1].loglog(ds, e, "s-", label="32x32 cells")
    axes[1].set_title("degree convergence (EOC "
                      f"{data.get('eoc_degree', float('nan')):.2f})")
axes[1].set_xlabel("polynomial degree")
axes[1].set_ylabel("relative L2 error")
axes[1].grid(True, which="both", alpha=0.3)
axes[1].legend()
fig.savefig(runs_dir / "convergence.png", dpi=160)
plt.close(fig)
print(f"wrote {runs_dir / 'convergence.png'}")
