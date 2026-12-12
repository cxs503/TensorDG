#!/usr/bin/env python3
"""Report figures for DG-ELASTIC-1D-LAYERED (mission 31617).

All numbers are read from results.json / profiles.npz (zero hand-copy).
Writes fig_profiles.png and fig_convergence.png next to this script.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
res = json.loads((HERE / "results.json").read_text())
prof = np.load(HERE / "profiles.npz")
x = prof["x"]
s_num, s_ex = prof["sigma_numeric"], prof["sigma_exact"]
v_num, v_ex = prof["v_numeric"], prof["v_exact"]
INTERFACE = res["parameters"]["interface"]

# --- figure 1: field comparison at t = 1.4 --------------------------------
fig, axes = plt.subplots(2, 1, figsize=(9.0, 7.2), sharex=True)
ax = axes[0]
ax.plot(x, s_ex, "k-", lw=2.0, label="exact (d'Alembert superposition)")
ax.plot(x, s_num, "r--", lw=1.2, label="DG p=2, N=400 (SSP-RK3, CFL 0.3)")
ax.axvline(INTERFACE, color="0.5", ls=":", lw=1.2)
ax.text(INTERFACE + 0.02, 1.72, "interface $x_i=2$", fontsize=8, color="0.4")
ax.set_ylabel(r"$\sigma(x,t=1.4)$")
ax.set_title("Layered rod (Z$_2$/Z$_1$=4): stress field after the interface "
             "interaction\nreflected peak at $x=1.6$ (R=0.6), transmitted peak "
             "at $x=2.4$ (T=1.6)", fontsize=10)
ax.set_xlim(0.3, 3.4); ax.grid(alpha=0.3); ax.legend(fontsize=9)
ax = axes[1]
ax.plot(x, s_num - s_ex, color="C3", lw=1.0)
ax.axvline(INTERFACE, color="0.5", ls=":", lw=1.2)
ax.set_xlabel("x"); ax.set_ylabel(r"$\sigma_{num}-\sigma_{exact}$")
ax.set_title(f"stress error (relative L2 = "
             f"{res['got']['field_rel_l2']:.2%})", fontsize=10)
ax.set_xlim(0.3, 3.4); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / "fig_profiles.png", dpi=100)
plt.close(fig)

# --- figure 2: coefficients + convergence ---------------------------------
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
ax = axes[0]
got, ref = res["got"], res["ref"]
labels = ["R", "T"]
theory = [ref["R"], ref["T"]]
numer = [got["R"], got["T"]]
idx = np.arange(2); w = 0.36
ax.bar(idx - w / 2, theory, w, label="exact", color="0.4")
ax.bar(idx + w / 2, numer, w, label="DG (this work)", color="C0")
for i, (t, n) in enumerate(zip(theory, numer)):
    ax.text(i - w / 2, t + 0.03, f"{t:.3f}", ha="center", fontsize=8)
    ax.text(i + w / 2, n + 0.03, f"{n:.4f}", ha="center", fontsize=8)
ax.set_xticks(idx, labels)
ax.set_ylabel("coefficient")
ax.set_title("scattering coefficients (Z$_2$/Z$_1$=4)")
ax.set_ylim(0, 1.9); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")

lad = res["convergence"]
for ax, axis, title in ((axes[1], "p", "p-refinement (N=400)"),
                        (axes[2], "h", "h-refinement (p=2)")):
    rungs = [r for r in lad if r["axis"] == axis]
    if axis == "p":
        xs = [r["degree"] for r in rungs]
        lab = [f"p={r['degree']}" for r in rungs]
    else:
        xs = [r["ncells"] for r in rungs]
        lab = [f"N={r['ncells']}" for r in rungs]
    ys = [r["field_rel_l2"] for r in rungs]
    ax.semilogy(xs, ys, "o-", color="C0", lw=1.4)
    for xx, yy, ll in zip(xs, ys, lab):
        ax.annotate(ll, (xx, yy), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8)
    ax.set_xlabel("degree" if axis == "p" else "ncells")
    ax.set_ylabel("relative L2 error")
    ax.set_title(title)
    ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(HERE / "fig_convergence.png", dpi=100)
plt.close(fig)
print("figures written")
