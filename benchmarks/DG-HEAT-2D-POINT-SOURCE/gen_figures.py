"""Generate figure for DG-HEAT-2D-POINT-SOURCE: DG field vs exact heat kernel."""
import json
import os
import sys

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from tensordg.transient_diffusion_2d import solve_transient_diffusion_2d
from tensordg.poisson_2d import _operators

with open(os.path.join(HERE, "case.json")) as f:
    CASE = json.load(f)
with open(os.path.join(HERE, "results.json")) as f:
    RES = json.load(f)

Q = float(CASE["params"]["Q"]); alpha = float(CASE["params"]["alpha"])
ncells = int(CASE["params"]["cells"][0]); degree = int(CASE["params"]["degree"])
t_end = float(CASE["params"]["final_time"]); L = float(CASE["solver_mapping"]["L"])
tau_end = alpha * t_end / L ** 2; q = Q / L ** 2
sigma = float(CASE["regularization"]["sigma"])
theta = float(CASE["time_integration"]["theta"]); nsteps = int(CASE["time_integration"]["nsteps"])
hx = hy = 1.0 / ncells

def v_exact(xi, eta, tau):
    r2 = (xi - 0.5) ** 2 + (eta - 0.5) ** 2
    S = sigma ** 2 + 2.0 * tau
    return (q / (2.0 * np.pi * S)) * torch.exp(-r2 / (2.0 * S))

def ic(xi, eta):
    r2 = (xi - 0.5) ** 2 + (eta - 0.5) ** 2
    return (q / (2.0 * np.pi * sigma ** 2)) * torch.exp(-r2 / (2.0 * sigma ** 2))

times = np.linspace(0.0, tau_end, nsteps + 1)
x, y, coeffs = solve_transient_diffusion_2d(ic, times, ncells=ncells, degree=degree,
                                             capacity=1.0, theta=theta)
c = coeffs[-1].cpu().numpy()

# --- DG point evaluator (modal, per-cell) ---
from numpy.polynomial import legendre as _leg
# use explicit Legendre via numpy legendre values
def legendre_vals(k, z):
    # Legendre P_k(z)
    from numpy import asarray
    z = asarray(z, dtype=float)
    if k == 0:
        return np.ones_like(z)
    if k == 1:
        return z.copy()
    p0 = np.ones_like(z); p1 = z.copy()
    for n in range(1, k):
        p2 = ((2 * n + 1) * z * p1 - n * p0) / (n + 1)
        p0, p1 = p1, p2
    return p1

def dg_value(xi, eta):
    i = min(int(np.floor(xi * ncells)), ncells - 1)
    j = min(int(np.floor(eta * ncells)), ncells - 1)
    xl = 2.0 * ncells * xi - (2 * i + 1)
    yl = 2.0 * ncells * eta - (2 * j + 1)
    px = [legendre_vals(k, np.array([xl]))[0] for k in range(degree + 1)]
    py = [legendre_vals(k, np.array([yl]))[0] for k in range(degree + 1)]
    val = 0.0
    for k in range(degree + 1):
        for l in range(degree + 1):
            val += c[i, j, k, l] * px[k] * py[l]
    return val

# physical coords (1D for contourf)
Xp = (x - 0.5) * L
Yp = (y - 0.5) * L
_n, _w, _phi, *_ = _operators(degree, coeffs.device, coeffs.dtype)
_num4 = torch.einsum("xykl,ak,bl->xyab", coeffs[-1], _phi, _phi)
_mid = len(_n) // 2
num = _num4[:, :, _mid, _mid]  # cell-center values, 2D (nx, ny)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

# (a) DG field contour (physical coords)
ax = axes[0]
im = ax.contourf(Xp, Yp, num.numpy(), levels=24, cmap="inferno")
ax.contour(Xp, Yp, num.numpy(), levels=12, colors="w", linewidths=0.4, alpha=0.6)
ax.set_title("DG solution $u(x,y,t_f)$  (P2, 32$\\times$32)")
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_aspect("equal")
fig.colorbar(im, ax=ax, label="u")

# (b) exact (regularized) vs ideal heat kernel contour
ax = axes[1]
gx = np.linspace(-5, 5, 240); gy = np.linspace(-5, 5, 240)
GX, GY = np.meshgrid(gx, gy)
R2 = GX ** 2 + GY ** 2
S = sigma ** 2 + 2 * tau_end
exact_reg = (q / (2 * np.pi * S)) * np.exp(-R2 / (2 * S)) * L ** 2
ideal = (q / (4 * np.pi * tau_end)) * np.exp(-R2 / (4 * tau_end)) * L ** 2
im = ax.contourf(GX, GY, exact_reg, levels=24, cmap="viridis")
ax.contour(GX, GY, ideal, levels=12, colors="w", linewidths=0.8, alpha=0.8)
ax.set_title("Exact: regularized (fill) vs ideal kernel (white)")
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_aspect("equal")
fig.colorbar(im, ax=ax, label="u")

# (c) radial profile at y=0: DG vs exact
ax = axes[2]
rr = np.linspace(0.0, 4.0, 200)
S = sigma ** 2 + 2 * tau_end
prof_reg = (q / (2 * np.pi * S)) * np.exp(-rr ** 2 / (2 * S)) * L ** 2
prof_id = (q / (4 * np.pi * tau_end)) * np.exp(-rr ** 2 / (4 * tau_end)) * L ** 2
# DG profile: evaluate along the x-axis (physical y=0 -> scaled eta=0.5)
dg_prof = np.array([dg_value((rx + 5.0) / L, 0.5) for rx in rr])
ax.plot(rr, prof_id, "k--", lw=1.6, label="ideal heat kernel (ref)")
ax.plot(rr, prof_reg, "g-", lw=1.6, label="exact, regularized $\\sigma=h/2$")
ax.plot(rr, dg_prof, "r-", lw=1.4, alpha=0.9, label="DG solution (P2, 32$\\times$32)")
ax.set_yscale("log"); ax.set_xlabel("r = $\\sqrt{x^2+y^2}$"); ax.set_ylabel("u (log)")
ax.set_title("Radial profile at $t_f$")
ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")

fig.suptitle("DG-HEAT-2D-POINT-SOURCE: 2D heat equation, impulsive point source "
             f"(rel. L2 vs exact = {RES['relative_l2_vs_regularized_exact']*100:.2f}%)", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.94])
out = os.path.join(HERE, "fig_point_source.png")
fig.savefig(out, dpi=130)
print("saved", out)
