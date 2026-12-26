#!/usr/bin/env python3
"""Generate comparison figures for DG-COSBELL-ROT-HALF-P2 audit."""
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tensordg.cosine_bell_rotation import solve_cosine_bell_rotation, cosine_bell_exact

CASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_JSON = os.path.join(CASE_DIR, "results.json")
FIGURE_DIR = os.path.join(CASE_DIR, "figures")
os.makedirs(FIGURE_DIR, exist_ok=True)

# Load results
with open(RESULTS_JSON) as f:
    results = json.load(f)

errors = results["errors"]
metadata = results["metadata"]

# Re-run simulation to get field data
x, y, coeff, meta = solve_cosine_bell_rotation(
    ncells=metadata["ncells"][0],
    degree=metadata["degree"],
    final_time=metadata["final_time"],
    omega=metadata["omega"],
    cfl=metadata["cfl"],
    xc=metadata["xc"],
    yc=metadata["yc"],
    R=metadata["R"],
    device="cpu",
    dtype=torch.float64,
)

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
xc, yc, R, omega, final_time = metadata["xc"], metadata["yc"], metadata["R"], metadata["omega"], metadata["final_time"]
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
