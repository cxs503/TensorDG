#!/usr/bin/env python3
"""Generate comparison figures for DG-COSBELL-ROT-HALF-P2 audit (ncells=50 for speed)."""
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tensordg.cosine_bell_rotation import solve_cosine_bell_rotation, cosine_bell_exact

CASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIGURE_DIR = os.path.join(CASE_DIR, "figures")
os.makedirs(FIGURE_DIR, exist_ok=True)

# Use ncells=50 for faster computation
ncells = 50
degree = 2
final_time = 0.5
omega = 2.0 * math.pi
cfl = 0.5
xc, yc, R = 0.5, 0.75, 0.15

print(f"Running ncells={ncells}, degree={degree}...")
x, y, coeff, meta = solve_cosine_bell_rotation(
    ncells=ncells,
    degree=degree,
    final_time=final_time,
    omega=omega,
    cfl=cfl,
    xc=xc,
    yc=yc,
    R=R,
    device="cpu",
    dtype=torch.float64,
)
print(f"Done in {meta['steps']} steps, dt={meta['dt']:.6e}")

# Reconstruct numerical solution at quadrature points
degree = coeff.shape[-1] - 1
nx, ny = coeff.shape[:2]
hx, hy = 1.0 / nx, 1.0 / ny
dev = coeff.device
dtype = coeff.dtype

nq = max(2 * degree + 4, 6)
nodes_np, weights_np = np.polynomial.legendre.leggauss(nq)
nodes = torch.as_tensor(nodes_np, device=dev, dtype=dtype)
weights = torch.as_tensor(weights_np, device=dev, dtype=dtype)
basis = []
for k in range(degree + 1):
    polynomial = np.zeros(k + 1)
    polynomial[-1] = 1.0
    basis.append(torch.as_tensor(
        np.polynomial.legendre.legval(nodes_np, polynomial),
        device=dev, dtype=dtype,
    ))
phi = torch.stack(basis, dim=1)

numerical = torch.einsum("xykl,qk,rl->xyqr", coeff, phi, phi)

# Exact solution
xq = x[:, None, None, None] + 0.5 * hx * nodes[None, None, :, None]
yq = y[None, :, None, None] + 0.5 * hy * nodes[None, None, None, :]
exact = cosine_bell_exact(xq, yq, xc, yc, R, omega, final_time)

# Error
error = torch.abs(numerical - exact)

# Save field data for plotting
np.save(os.path.join(FIGURE_DIR, "numerical.npy"), numerical.cpu().numpy())
np.save(os.path.join(FIGURE_DIR, "exact.npy"), exact.cpu().numpy())
np.save(os.path.join(FIGURE_DIR, "error.npy"), error.cpu().numpy())
np.save(os.path.join(FIGURE_DIR, "xq.npy"), xq.cpu().numpy())
np.save(os.path.join(FIGURE_DIR, "yq.npy"), yq.cpu().numpy())

print("Field data saved to figures/")
print(f"  numerical shape: {numerical.shape}")
print(f"  exact shape: {exact.shape}")
print(f"  error shape: {error.shape}")
