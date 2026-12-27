#!/usr/bin/env python3
"""Generate figures for DG-ADVECT-2D-HELIX benchmark report."""
import math, sys, json, base64
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, '.')
from tensordg.advection_helix_2d import solve_advection_helix_2d, cosine_bell, exact_helix

CASE_DIR = Path(__file__).resolve().parent

# ---- Convergence study data ----
convergence_data = {
    32: {"l2": 0.351605, "l1": 0.366501, "peak": 0.755740, "steps": 1927, "dt": 0.003261},
    64: {"l2": 0.209549, "l1": 0.174109, "peak": 0.933369, "steps": 3854, "dt": 0.001630},
    128: {"l2": 0.129928, "l1": 0.096832, "peak": 0.982712, "steps": 7708, "dt": 0.000815},
}

# ---- Figure 1: Convergence ----
fig, ax = plt.subplots(1, 1, figsize=(8, 5))
ncells_list = list(convergence_data.keys())
l2_errors = [convergence_data[n]["l2"] for n in ncells_list]
l1_errors = [convergence_data[n]["l1"] for n in ncells_list]
peak_ret = [convergence_data[n]["peak"] for n in ncells_list]

ax.loglog(ncells_list, l2_errors, 'o-', label='L2 error', markersize=8, linewidth=2)
ax.loglog(ncells_list, l1_errors, 's-', label='L1 error', markersize=8, linewidth=2)
ax.axhline(y=0.05, color='r', linestyle='--', label='Tolerance (5%)')
ax.set_xlabel('Number of cells per dimension')
ax.set_ylabel('Relative error')
ax.set_title('DG-ADVECT-2D-HELIX: Convergence (one full rotation, P2)')
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(str(CASE_DIR / 'fig_convergence.png'), dpi=150)
print("Figure 1 saved: fig_convergence.png")

# ---- Figure 2: Pulse comparison at t=2*pi ----
result = solve_advection_helix_2d(
    ncells=64, degree=2, final_time=2.0*math.pi,
    omega=1.0, cfl=0.5, pulse_center=(0.5, 0.0), pulse_radius=0.15,
    device='cpu', dtype=torch.float64
)

coeff = result['coeff']
nx, ny = coeff.shape[:2]
hx, hy = 2.0/nx, 2.0/ny
x_centers = torch.arange(nx, dtype=torch.float64) * hx - 1.0 + 0.5*hx
y_centers = torch.arange(ny, dtype=torch.float64) * hy - 1.0 + 0.5*hy
X, Y = torch.meshgrid(x_centers, y_centers, indexing='ij')
u_numerical = coeff[:, :, 0, 0].numpy()

# Exact solution
exact = exact_helix(lambda x, y, t=0: cosine_bell(x, y, center=(0.5, 0.0), radius=0.15),
                    omega=1.0, t=2.0*math.pi)
u_exact = exact(X, Y, 2.0*math.pi).numpy()

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Numerical
im1 = axes[0].contourf(X.numpy(), Y.numpy(), u_numerical, levels=20, cmap='viridis')
axes[0].set_title('Numerical (P2, 64x64)')
axes[0].set_xlabel('x')
axes[0].set_ylabel('y')
axes[0].set_aspect('equal')
plt.colorbar(im1, ax=axes[0])

# Exact
im2 = axes[1].contourf(X.numpy(), Y.numpy(), u_exact, levels=20, cmap='viridis')
axes[1].set_title('Exact (rotated by 2*pi)')
axes[1].set_xlabel('x')
axes[1].set_ylabel('y')
axes[1].set_aspect('equal')
plt.colorbar(im2, ax=axes[1])

# Error
error = np.abs(u_numerical - u_exact)
im3 = axes[2].contourf(X.numpy(), Y.numpy(), error, levels=20, cmap='hot')
axes[2].set_title('Absolute Error')
axes[2].set_xlabel('x')
axes[2].set_ylabel('y')
axes[2].set_aspect('equal')
plt.colorbar(im3, ax=axes[2])

fig.suptitle('DG-ADVECT-2D-HELIX: Pulse comparison after one full rotation (t=2*pi)', fontsize=12)
fig.tight_layout()
fig.savefig(str(CASE_DIR / 'fig_pulse_comparison.png'), dpi=150)
print("Figure 2 saved: fig_pulse_comparison.png")

# ---- Figure 3: Peak retention vs resolution ----
fig, ax = plt.subplots(1, 1, figsize=(8, 5))
ax.plot(ncells_list, peak_ret, 'o-', markersize=10, linewidth=2, label='Peak retention')
ax.axhline(y=1.0, color='g', linestyle='--', label='Exact (1.0)')
ax.axhline(y=0.95, color='r', linestyle='--', label='5% loss threshold')
ax.set_xlabel('Number of cells per dimension')
ax.set_ylabel('Peak value / Initial peak')
ax.set_title('DG-ADVECT-2D-HELIX: Peak retention vs resolution')
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(str(CASE_DIR / 'fig_peak_retention.png'), dpi=150)
print("Figure 3 saved: fig_peak_retention.png")

# ---- Encode figures as base64 ----
figures = []
for fname in ['fig_convergence.png', 'fig_pulse_comparison.png', 'fig_peak_retention.png']:
    fpath = str(CASE_DIR / fname)
    with open(fpath, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode('ascii')
    figures.append({"name": fname, "caption": fname, "png_base64": b64})

# Save figures metadata
with open(str(CASE_DIR / 'figures.json'), 'w') as f:
    json.dump(figures, f, indent=2)
print(f"Figures metadata saved: {len(figures)} figures")
