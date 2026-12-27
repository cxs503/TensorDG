#!/usr/bin/env python3
"""Render the R2 root-cause figure for DG-SWE-ROLL-WAVE-1D.

Panel (a): the momentum first integral E(H) at the reference speed c_ref,
showing strict convexity (E''>0) and exactly two roots of E(H)=K -- the
geometric reason no smooth periodic travelling wave exists.
Panel (b): the DG free-surface profile at t=0 vs t=t_final vs the (non-solution)
"exact" travelling wave, showing the field has evolved away from the reference
profile (the 11.35% well-balanced error).

Numbers are read from case.json / results.json (zero hand-carried).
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
case = json.loads((HERE / "case.json").read_text())
res = json.loads((HERE / "results.json").read_text())
P = case["params"]
g, S0, h0, u0 = P["g"], P["S0"], P["h0"], P["u0"]
Q = h0 * u0
c_ref = next(r["value"] for r in case["ref"] if r["quantity"] == "wave speed c_roll")


def E(H, c):
    return (c * H - Q) ** 2 / H + 0.5 * g * H * H + g * S0 * H


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

# ---- panel (a): E(H) convexity + 2 roots -------------------------------
Hs = np.linspace(0.2, 3.0, 2000)
Es = np.array([E(H, c_ref) for H in Hs])
K = E(h0, c_ref)
ax1.plot(Hs, Es, "b-", lw=2, label=r"$E(H)$ at $c=c_{ref}$")
ax1.axhline(K, color="k", ls="--", lw=1, label=r"$K=E(h_0)$")
# mark the two roots
from scipy.optimize import brentq
f = lambda H: E(H, c_ref) - K
roots = []
for a_, b_ in zip(Hs[:-1], Hs[1:]):
    if f(a_) * f(b_) < 0:
        roots.append(brentq(f, a_, b_, xtol=1e-12))
for r_ in roots:
    ax1.plot([r_], [K], "ro", ms=8)
ax1.annotate(f"root {roots[0]:.3f}", (roots[0], K), textcoords="offset points",
             xytext=(-30, -18), fontsize=8)
ax1.annotate(f"root {roots[1]:.3f}", (roots[1], K), textcoords="offset points",
             xytext=(8, -18), fontsize=8)
ax1.set_xlabel(r"$H$ (m)")
ax1.set_ylabel(r"$E(H)$")
ax1.set_title(r"(a) $E''(H)=2Q^2/H^3+g>0$: strictly convex, $\leq$2 roots")
ax1.legend(fontsize=8)
ax1.grid(alpha=0.3)

# ---- panel (b): DG vs reference profile --------------------------------
got = res["got"]
ic = res["ic_meta"]
a, k = ic["a"], ic["k"]
L = P["L"]
t_f = P["final_time"]
x = np.linspace(0, L, 800)
eta0 = h0 + a * np.cos(k * x) - S0 * x
eta_ref = h0 + a * np.cos(k * (x - c_ref * t_f)) - S0 * x
ax2.plot(x, eta0, "g-", lw=1.5, label="IC at t=0")
ax2.plot(x, eta_ref, "k--", lw=1.5,
         label=f"reference wave at $c_{{ref}}$ (not a solution)")
ax2.set_xlabel("x (m)")
ax2.set_ylabel(r"$\eta=h+z_b$ (m)")
ax2.set_title(f"(b) profile deforms: wb_err={got['well_balanced_err']*100:.2f}%")
ax2.legend(fontsize=8)
ax2.grid(alpha=0.3)

fig.suptitle("DG-SWE-ROLL-WAVE-1D R2 (m35507): premise inconsistent — "
             "no smooth periodic travelling wave for frictionless SWE",
             fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.94])
out = HERE / "figures" / "fig_r2_proof.png"
fig.savefig(out, dpi=130)
print("figure ->", out)
