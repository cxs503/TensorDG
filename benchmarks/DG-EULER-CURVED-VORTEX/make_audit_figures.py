#!/usr/bin/env python3
"""Generate report figures for the DG-EULER-CURVED-VORTEX audit (m32294).

Figures:
1. convergence.png -- observed L2 error vs mesh size (p=1, p=2, warped+straight)
   with design-order reference lines.
2. field_errors.png -- per-field relative L2 error (rho, u, v, p) for p=1, p=2.
3. exact_rho_t05.png -- exact density field at t=0.5 (Gaussian isentropic vortex).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from tensordg.euler_2d import vortex_primitive
import torch

RESULTS = ROOT / "runs" / "m32294_rerun" / "cj11792" / "repo" / "benchmarks" / "DG-EULER-CURVED-VORTEX" / "results.json"
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)

r = json.loads(RESULTS.read_text())

# ---- Figure 1: convergence ------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 5))
for deg, label, color in [(1, "p=1", "tab:blue"), (2, "p=2", "tab:red")]:
    d = r["t05"][str(deg)]
    for family, marker in [("warped", "o"), ("straight", "s")]:
        runs = d[family]["runs"]
        cells = sorted(int(c) for c in runs.keys())
        errs = [runs[str(c)]["error"]["worst"] for c in cells]
        ax.loglog(cells, errs, marker=marker, label=f"{label} {family}", color=color)
    # design-order reference: slope = deg + 0.5
    c0, e0 = cells[0], errs[0]
    cs = np.array([c0, 16])
    es = e0 * (cs / c0) ** (-(deg + 0.5))
    ax.loglog(cs, es, "--", color=color, alpha=0.4, label=f"{label} design (p+1/2)" if family == "warped" else "")
ax.axhline(0.05, color="gray", ls=":", label="5% cap")
ax.set_xlabel("mesh cells per direction")
ax.set_ylabel("worst-field relative L2 error")
ax.set_title("DG-EULER-CURVED-VORTEX: convergence on warped mesh (t=0.5)")
ax.legend(fontsize=8)
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "convergence.png", dpi=120)
plt.close(fig)
print("wrote convergence.png")

# ---- Figure 2: per-field errors -------------------------------------------
fig, ax = plt.subplots(figsize=(7, 5))
fields = ["rho", "u", "v", "p"]
x = np.arange(len(fields))
w = 0.2
for i, (deg, label, color) in enumerate([(1, "p=1", "tab:blue"), (2, "p=2", "tab:red")]):
    d = r["t05"][str(deg)]["warped"]["runs"]["16"]["error"]
    errs = [d[f] for f in fields]
    ax.bar(x + (i - 0.5) * w, errs, w, label=f"{label} warped 16x16", color=color)
ax.axhline(0.05, color="gray", ls=":", label="5% cap")
ax.set_xticks(x)
ax.set_xticklabels(fields)
ax.set_ylabel("relative L2 error")
ax.set_title("Per-field relative L2 error (warped 16x16, t=0.5)")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(OUT / "field_errors.png", dpi=120)
plt.close(fig)
print("wrote field_errors.png")

# ---- Figure 3: exact density field at t=0.5 --------------------------------
GAMMA, BETA, BOX, T = 1.4, 5.0, 10.0, 0.5
xc = (1.0 * T) % BOX
xc = xc if xc <= BOX / 2 else xc - BOX
N = 200
xx = np.linspace(-5, 5, N)
XX, YY = np.meshgrid(xx, xx)
rho, _, _, _ = vortex_primitive(
    torch.as_tensor(XX, dtype=torch.float64),
    torch.as_tensor(YY, dtype=torch.float64),
    time=T, strength=BETA, background_velocity=(1.0, 1.0), period=BOX)
fig, ax = plt.subplots(figsize=(6, 6))
cf = ax.contourf(XX, YY, rho, levels=30, cmap="viridis")
ax.plot([xc], [xc], "r+", ms=15, mew=2, label=f"vortex centre ({xc:.1f},{xc:.1f})")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title(f"Exact density field at t={T} (Gaussian isentropic vortex, beta={BETA})")
ax.legend()
fig.colorbar(cf, ax=ax, label="rho")
fig.tight_layout()
fig.savefig(OUT / "exact_rho_t05.png", dpi=120)
plt.close(fig)
print("wrote exact_rho_t05.png")
print("done")
