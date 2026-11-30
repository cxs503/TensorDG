"""Render the two comparison figures for the RK-DG (CKS1998) report.

Reads ``benchmarks/cks1998/comparison.json`` (the single source of truth) and
writes ``docs/figures/cks1998_error_decay.png`` and
``docs/figures/cks1998_conservation.png``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT_JSON = Path(__file__).resolve().parent / "comparison.json"
FIG_DIR = REPO / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

d = json.loads(OUT_JSON.read_text())

# --- figure 1: L2 error vs h with the h^2 reference slope ---
conv = d["convergence"]
hs = [r["h"] for r in conv["rows"]]
errs = [r["l2_error"] for r in conv["rows"]]
order = conv["observed_order"]

fig, ax = plt.subplots(figsize=(6, 4.5))
ax.loglog(hs, errs, "o-", color="#1f77b4", label=f"DG(P1) SSP-RK3 (measured)")
# reference slope h^2 anchored at the finest point
h_ref = np.array(hs, dtype=float)
e_ref = errs[-1] * (h_ref / h_ref[-1]) ** 2
ax.loglog(h_ref, e_ref, "--", color="#d62728", label=r"$O(h^2)$ reference")
ax.set_xlabel(r"mesh size $h$")
ax.set_ylabel(r"$L_2$ error vs exact sine")
ax.set_title(f"RK-DG (CKS1998) convergence -- observed order {order:.3f}")
ax.legend()
ax.grid(True, which="both", ls=":", alpha=0.5)
fig.tight_layout()
fig.savefig(FIG_DIR / "cks1998_error_decay.png", dpi=150)
plt.close(fig)

# --- figure 2: relative mass drift vs h (smooth + limited) ---
cons = d["conservation"]
smooth = [r for r in cons["rows"] if r["case"] == "G2_smooth_shifted"]
limited = [r for r in cons["rows"] if r["case"] == "G2_square_limited"]

fig, ax = plt.subplots(figsize=(6, 4.5))
ax.semilogy([r["h"] for r in smooth], [r["rel_drift"] for r in smooth],
            "o-", color="#1f77b4", label="smooth (unlimited)")
ax.semilogy([r["h"] for r in limited], [r["rel_drift"] for r in limited],
            "s-", color="#2ca02c", label="square wave (TVB-limited)")
ax.axhline(1e-2, color="#d62728", ls="--", label="1 % gate")
ax.set_xlabel(r"mesh size $h$")
ax.set_ylabel("relative cell-average mass drift")
ax.set_title("RK-DG (CKS1998) conservation -- mass drift")
ax.legend()
ax.grid(True, which="both", ls=":", alpha=0.5)
fig.tight_layout()
fig.savefig(FIG_DIR / "cks1998_conservation.png", dpi=150)
plt.close(fig)

print("wrote", FIG_DIR / "cks1998_error_decay.png")
print("wrote", FIG_DIR / "cks1998_conservation.png")
