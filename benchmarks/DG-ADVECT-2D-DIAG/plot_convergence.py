#!/usr/bin/env python3
"""Plot the convergence/sensitivity study for the report."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CASE_DIR = Path(__file__).resolve().parent
conv = json.loads((CASE_DIR / "runs" / "convergence.json").read_text())
arms = conv["arms"]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)

# h-refinement (P2): n=20 -> n=40
h_arms = [a for a in arms if a["degree"] == 2]
axes[0].semilogy([a["ncells"] for a in h_arms],
                 [a["relative_l2"] for a in h_arms], "o-", color="tab:red",
                 label="P2 (observed order %.2f)" % conv["observed_order_h_P2_n20_to_n40"])
# reference slope p+1=3
n0 = h_arms[0]["ncells"]
e0 = h_arms[0]["relative_l2"]
ns = [n0, n0 * 2]
axes[0].plot(ns, [e0, e0 / 8.0], "k:", label="theory slope 3 (p+1)")
axes[0].set_xlabel("cells per side (n)")
axes[0].set_ylabel("relative L2 error at T=1")
axes[0].set_title("h-refinement (P2)")
axes[0].grid(True, alpha=0.3, which="both")
axes[0].legend()

# p-sensitivity at n=40: P1 vs P2
p_arms = [a for a in arms if a["ncells"] == 40]
axes[1].bar([a["label"] for a in p_arms],
            [a["relative_l2"] for a in p_arms], color=["tab:blue", "tab:red"])
axes[1].set_yscale("log")
axes[1].set_ylabel("relative L2 error at T=1")
axes[1].set_title("p-sensitivity (n=40)")
for i, a in enumerate(p_arms):
    axes[1].text(i, a["relative_l2"] * 1.15, f"{a['relative_l2']:.2e}",
                 ha="center", fontsize=9)
axes[1].grid(True, alpha=0.3, axis="y")

fig.suptitle("DG-ADVECT-2D-DIAG convergence / sensitivity (v=(1,1), T=1, cfl=0.08)")
out = CASE_DIR / "runs" / "convergence.png"
fig.savefig(out, dpi=160)
print("wrote", out)
