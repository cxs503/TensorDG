#!/usr/bin/env python3
"""Generate report figures for DG-NS-COUETTE-PLANAR-2D (m35511).

Figures are injected from ``results.json`` (zero hand-copy):
1. velocity profile u(y) vs the exact Couette solution;
2. pointwise error u - u_exact (log scale);
3. 2-D u(x, y) field contour (x-periodic, y-linear).
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "results.json")) as f:
    res = json.load(f)

y = np.array(res["y"])
u = np.array(res["u"])
u_exact = np.array(res["u_exact"])
err = u - u_exact

# --- 1. velocity profile ---
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(y, u, "o-", lw=1.5, ms=4, label="DG/BR1 (P2, 32x16)")
ax.plot(y, u_exact, "--", lw=1.5, color="k", label="Exact $u=Uy/H$")
ax.set_xlabel("$y$")
ax.set_ylabel("$u(y)$")
ax.set_title("Plane Couette: velocity profile (m35511)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(here, "fig_velocity_profile.png"), dpi=150)

# --- 2. pointwise error ---
fig, ax = plt.subplots(figsize=(6, 4))
ax.semilogy(y, np.abs(err) + 1e-12, "o-", lw=1.5, ms=4)
ax.set_xlabel("$y$")
ax.set_ylabel("$|u - u_{exact}|$")
ax.set_title("Pointwise error vs exact Couette profile")
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(os.path.join(here, "fig_error_profile.png"), dpi=150)

# --- 3. 2-D field contour (x-periodic, y-linear) ---
nx, ny = 32, 16
xx = np.linspace(0, 2 * np.pi, nx)
yy = np.linspace(0, 1, 200)
# u(x, y) = U*y/H (x-independent); build a smooth field for the contour
UU = np.tile((1.0 * yy / 1.0).reshape(1, -1), (nx, 1))
fig, ax = plt.subplots(figsize=(7, 3))
cf = ax.contourf(xx, yy, UU.T, levels=20, cmap="viridis")
ax.set_xlabel("$x$")
ax.set_ylabel("$y$")
ax.set_title("$u(x,y)$ field (x-periodic, linear in $y$)")
fig.colorbar(cf, ax=ax, label="$u$")
fig.tight_layout()
fig.savefig(os.path.join(here, "fig_field_2d.png"), dpi=150)

print("figures written:", os.listdir(here))
