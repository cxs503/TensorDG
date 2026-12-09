"""Generate figures for DG-HEAT-2D-GAUSS benchmark."""
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import sys

# Add the TensorDG repo to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from tensordg.transient_diffusion_2d import solve_transient_diffusion_2d
from tensordg.poisson_2d import _operators

# Parameters
ncells = 32
degree = 2
sigma0 = 0.1
center = [0.5, 0.5]
final_time = 0.1
theta = 0.5

# Exact solution
def exact_solution(x, y, t):
    r2 = (x - center[0])**2 + (y - center[1])**2
    sigma2 = sigma0**2 + 2*t
    return (sigma0**2 / sigma2) * torch.exp(-r2 / (2*sigma2))

# Initial condition
def initial_temp(x, y):
    return exact_solution(x, y, 0.0)

# Times
times = np.array([0.0, final_time])

# Run solver
bc = {"left": "neumann", "right": "neumann", "bottom": "neumann", "top": "neumann"}
neumann_flux = {"left": 0.0, "right": 0.0, "bottom": 0.0, "top": 0.0}

x, y, coeffs = solve_transient_diffusion_2d(
    initial_temperature=initial_temp,
    times=times,
    ncells=ncells,
    degree=degree,
    capacity=1.0,
    theta=theta,
    bc=bc,
    neumann_flux=neumann_flux,
    return_history_heat=False,
)

# Get solution at t=final_time
coeff_final = coeffs[-1]

# Reconstruct field at cell centers
hx = 1.0 / ncells
hy = 1.0 / ncells
xc = x
yc = y

numerical = torch.einsum("xykl,ak,bl->xyab", coeff_final, *(_operators(degree, x.device, x.dtype)[2:4]))
numerical_center = numerical[:, :, 0, 0]  # Cell mean

# Exact solution at cell centers
# Create 2D grids
X, Y = torch.meshgrid(xc, yc, indexing='ij')
exact_center = exact_solution(X, Y, final_time)

# Error
error = numerical_center - exact_center

# Plot
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Numerical solution
im1 = axes[0].pcolormesh(xc.numpy(), yc.numpy(), numerical_center.numpy(), shading='auto', cmap='viridis')
axes[0].set_title('Numerical Solution (t=0.1)')
axes[0].set_xlabel('x')
axes[0].set_ylabel('y')
plt.colorbar(im1, ax=axes[0])

# Exact solution
im2 = axes[1].pcolormesh(xc.numpy(), yc.numpy(), exact_center.numpy(), shading='auto', cmap='viridis')
axes[1].set_title('Exact Solution (t=0.1)')
axes[1].set_xlabel('x')
axes[1].set_ylabel('y')
plt.colorbar(im2, ax=axes[1])

# Error
im3 = axes[2].pcolormesh(xc.numpy(), yc.numpy(), error.numpy(), shading='auto', cmap='RdBu_r')
axes[2].set_title('Error (Numerical - Exact)')
axes[2].set_xlabel('x')
axes[2].set_ylabel('y')
plt.colorbar(im3, ax=axes[2])

plt.tight_layout()
plt.savefig('figures/solution_comparison.png', dpi=150)
plt.close()

print("Figure saved to figures/solution_comparison.png")
