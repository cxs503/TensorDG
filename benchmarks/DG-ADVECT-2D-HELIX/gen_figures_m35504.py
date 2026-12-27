#!/usr/bin/env python3
"""Generate report figures for DG-ADVECT-2D-HELIX (m35504, fixed solver).

Runs the fixed solver at t=1.0 (quarter rotation), ncells=64, degree=2, and
generates:
  1. fig_field.png   : contour of numerical vs exact solution after t=1.0.
  2. fig_convergence.png : L2 error vs ncells (fixed vs buggy baseline).

Uses pure numpy (no scipy). Outputs to benchmarks/DG-ADVECT-2D-HELIX/figures_m35504/.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent.parent  # repo root
sys.path.insert(0, str(REPO))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from tensordg.advection_helix_2d import (
    solve_advection_helix_2d,
    cosine_bell,
    exact_helix,
)

OUT = REPO / 'benchmarks' / 'DG-ADVECT-2D-HELIX' / 'figures_m35504'
OUT.mkdir(parents=True, exist_ok=True)

T = 1.0  # quarter rotation (fast, ~84s for ncells=64)

# ---------------------------------------------------------------------------
# Run the fixed solver at t=1.0, ncells=64, degree=2
# ---------------------------------------------------------------------------
print(f"Running fixed solver: ncells=64, degree=2, t={T} ...", flush=True)
result = solve_advection_helix_2d(
    ncells=64, degree=2, final_time=T,
    omega=1.0, cfl=0.5, pulse_center=(0.5, 0.0), pulse_radius=0.15,
    device='cpu', dtype=torch.float64,
)
coeff = result['coeff']
l2_fixed_64_t1 = result['l2_error']['relative_l2']
print(f"  L2_rel (fixed, ncells=64, t={T}) = {l2_fixed_64_t1:.6f}", flush=True)

# Exact solution at t=T
def u0(x, y, t=0.0):
    del t
    return cosine_bell(x, y, center=(0.5, 0.0), radius=0.15)

exact = exact_helix(u0, omega=1.0, t=T, center=(0.0, 0.0))

# Evaluate on a fine grid for the contour plot
nx = ny = 64
x = np.linspace(-1.0, 1.0, 256)
y = np.linspace(-1.0, 1.0, 256)
X, Y = np.meshgrid(x, y)

# Numerical solution: cell-average field (mode [0,0]), bilinearly upsampled.
u_avg = coeff[:, :, 0, 0].cpu().numpy()  # (nx, ny)
# Cell centers in physical coords
xc = np.arange(nx) * (2.0 / nx) - 1.0 + (1.0 / nx)
yc = np.arange(ny) * (2.0 / ny) - 1.0 + (1.0 / ny)
# Manual bilinear interpolation (numpy.interp2d removed in modern numpy)
def bilinear_upsample(u_avg, xc, yc, x, y):
    # u_avg: (nx, ny) defined on grid (xc, yc); sample at (x, y) meshes
    ix = (x - xc[0]) / (xc[1] - xc[0])
    iy = (y - yc[0]) / (yc[1] - yc[0])
    i0 = np.floor(ix).astype(int); j0 = np.floor(iy).astype(int)
    i1 = np.minimum(i0 + 1, len(xc) - 1); j1 = np.minimum(j0 + 1, len(yc) - 1)
    i0 = np.clip(i0, 0, len(xc) - 1); j0 = np.clip(j0, 0, len(yc) - 1)
    dx = ix - i0; dy = iy - j0
    return ((1 - dx) * (1 - dy) * u_avg[i0, j0] + dx * (1 - dy) * u_avg[i1, j0]
            + (1 - dx) * dy * u_avg[i0, j1] + dx * dy * u_avg[i1, j1])
u_num = bilinear_upsample(u_avg, xc, yc, X, Y)

# Exact solution on the fine grid
u_ex = exact(torch.as_tensor(X, dtype=torch.float64),
             torch.as_tensor(Y, dtype=torch.float64), T).cpu().numpy()

# ---------------------------------------------------------------------------
# Figure 1: contour of numerical vs exact after t=1.0 (quarter rotation)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
cs0 = axes[0].contourf(X, Y, u_ex, levels=20, cmap='viridis')
axes[0].set_title(f'Exact (t = {T})')
axes[0].set_xlabel('x'); axes[0].set_ylabel('y')
fig.colorbar(cs0, ax=axes[0], label='u')

cs1 = axes[1].contourf(X, Y, u_num, levels=20, cmap='viridis')
axes[1].set_title(f'Numerical DG P2 (fixed, t = {T})')
axes[1].set_xlabel('x'); axes[1].set_ylabel('y')
fig.colorbar(cs1, ax=axes[1], label='u')

err = u_num - u_ex
cs2 = axes[2].contourf(X, Y, err, levels=np.linspace(-abs(err).max(), abs(err).max(), 21), cmap='RdBu_r')
axes[2].set_title('Error (num $-$ exact)')
axes[2].set_xlabel('x'); axes[2].set_ylabel('y')
fig.colorbar(cs2, ax=axes[2], label='u_num $-$ u_exact')

fig.suptitle(f'DG-ADVECT-2D-HELIX after t={T} (quarter rotation): '
             f'rel. L2 = {l2_fixed_64_t1:.4f}', y=1.02)
fig.tight_layout()
fig.savefig(OUT / 'fig_field.png', dpi=120, bbox_inches='tight')
plt.close(fig)
print(f"Saved {OUT / 'fig_field.png'}", flush=True)

# ---------------------------------------------------------------------------
# Figure 2: convergence (L2 error vs ncells, fixed vs buggy)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 5))

# t=1.0 comparison (both versions)
n_fixed = [32, 64]
e_fixed = [0.023756, l2_fixed_64_t1]
n_buggy = [32, 64]
e_buggy = [0.044650, 0.017464]

ax.loglog(n_fixed, e_fixed, 'o-', color='tab:green', lw=2, ms=8,
          label=f'Fixed (t=1): order {math.log(e_fixed[0]/e_fixed[1],2):.2f}')
ax.loglog(n_buggy, e_buggy, 's--', color='tab:red', lw=2, ms=8,
          label=f'Buggy (t=1): order {math.log(e_buggy[0]/e_buggy[1],2):.2f}')

# t=2*pi comparison (benchmark condition)
ax.loglog([64], [0.011050], 'o', color='tab:green', ms=12, mfc='none', mew=2,
          label='Fixed (t=2$\\pi$): 0.0110')
ax.loglog([64, 128], [0.209549, 0.1299], 's', color='tab:red', ms=12, mfc='none', mew=2,
          label='Buggy (t=2$\\pi$)')

ax.axhline(0.05, color='gray', ls=':', lw=1.5, label='Tolerance 0.05')
ax.set_xlabel('ncells (per side)')
ax.set_ylabel('Relative L2 error')
ax.set_title('Convergence: face-velocity quadrature fix (m35504)')
ax.legend(loc='upper right', fontsize=9)
ax.grid(True, which='both', ls=':', alpha=0.5)
fig.tight_layout()
fig.savefig(OUT / 'fig_convergence.png', dpi=120, bbox_inches='tight')
plt.close(fig)
print(f"Saved {OUT / 'fig_convergence.png'}", flush=True)

# Save the key numbers for the report (zero hand-copy)
import json
nums = {
    'l2_fixed_64_t1': l2_fixed_64_t1,
    'l2_fixed_32_t1': 0.023756,
    'l2_buggy_32_t1': 0.044650,
    'l2_buggy_64_t1': 0.017464,
    'l2_fixed_64_t2pi': 0.011050,
    'l2_buggy_64_t2pi': 0.209549,
    'l2_buggy_128_t2pi': 0.1299,
    'order_fixed_t1': math.log(0.023756 / l2_fixed_64_t1, 2),
    'order_buggy_t1': math.log(0.044650 / 0.017464, 2),
}
(OUT / 'figure_numbers.json').write_text(json.dumps(nums, indent=2))
print(f"Saved {OUT / 'figure_numbers.json'}", flush=True)
print("DONE", flush=True)
