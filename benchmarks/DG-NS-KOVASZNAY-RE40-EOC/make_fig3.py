#!/usr/bin/env python3
"""fig3: time evolution of the P1 16x16 march (calibration job cj15226).

Shows that at t_max=1.0 the solution is NOT at steady state: the chunk
change is ~1e-4 (criterion 1e-10 not met), the steady residual is ~1e-3,
and the velocity L2 error is still growing.  Data parsed from the job log
(cluster/jobs/cj15226.log) -- zero hand-copy.
"""
from __future__ import annotations

import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
JDATA = os.path.join(HERE, "calibration_cj15226.json")
LOG = "/root/tp-agent/cluster/jobs/cj15226.log"

if os.path.exists(JDATA):
    d = json.load(open(JDATA))
    changes = [tuple(c) for c in d["chunk_changes"]]
    hist = [(h["t"], h["residual"], h["vel_l2"]) for h in d["history"]]
else:
    raw = open(LOG).read()
    d = json.loads(raw)
    tail = d.get("output_tail", "")
    changes = [(float(m.group(1)), float(m.group(2))) for m in
               re.finditer(r"chunk end t=([\d.]+)\s+chunk_change=([\d.eE+-]+)", tail)]
    hist = [(float(m.group(1)), float(m.group(2)), float(m.group(3))) for m in
            re.finditer(r"t=([\d.]+) steps=\d+ residual=([\d.eE+-]+) vel_l2=([\d.eE+-]+)", tail)]

tc = [c[0] for c in changes]
cc = [c[1] for c in changes]
th = [h[0] for h in hist]
res = [h[1] for h in hist]
l2 = [h[2] for h in hist]

fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), dpi=150)

axes[0].semilogy(tc, cc, "o-", color="tab:blue", ms=4)
axes[0].axhline(1e-10, color="red", ls="--", lw=1, label="criterion 1e-10")
axes[0].set_xlabel("t")
axes[0].set_ylabel("chunk change (rel max-norm)")
axes[0].set_title("P1 16x16: chunk change vs t")
axes[0].legend(fontsize=8)
axes[0].grid(True, alpha=0.3)

axes[1].semilogy(th, res, "s-", color="tab:green", ms=4)
axes[1].set_xlabel("t")
axes[1].set_ylabel("steady residual (rel modal 2-norm)")
axes[1].set_title("P1 16x16: steady residual vs t")
axes[1].grid(True, alpha=0.3)

axes[2].plot(th, l2, "o-", color="tab:red", ms=4)
axes[2].set_xlabel("t")
axes[2].set_ylabel("velocity L2 error (rel)")
axes[2].set_title("P1 16x16: L2 error vs t (growing)")
axes[2].grid(True, alpha=0.3)

fig.suptitle(
    "Kovasznay Re=40, P1 16x16, t_max=1.0: NOT at steady state "
    "(chunk change ~1e-4 >> 1e-10, residual ~1e-3, error still growing)"
)
fig.tight_layout(rect=(0, 0, 1, 0.94))
out = os.path.join(HERE, "figures", "fig3_time_evolution.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out)
plt.close(fig)
print("fig3:", out)
print(f"  parsed {len(changes)} chunk changes, {len(hist)} history entries")
print(f"  final chunk change = {cc[-1]:.2e}, final residual = {res[-1]:.2e}, final L2 = {l2[-1]:.2e}")
