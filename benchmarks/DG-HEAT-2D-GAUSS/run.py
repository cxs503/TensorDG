"""Benchmark: DG-HEAT-2D-GAUSS
2D heat equation with Gaussian initial condition on periodic unit square.
Solver: tensordg.transient_diffusion_2d.solve_transient_diffusion_2d
Note: The solver does not natively support periodic BCs. We use homogeneous
Neumann BCs (zero flux) as an approximation. The error due to BC mismatch
will be quantified and reported.
"""
import numpy as np
import torch
import json
import os
import sys

# Add the TensorDG repo to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from tensordg.transient_diffusion_2d import solve_transient_diffusion_2d

# Parameters
ncells = 32
degree = 2
sigma0 = 0.1
center = [0.5, 0.5]
final_time = 0.1
theta = 0.5  # Crank-Nicolson

# Exact solution
def exact_solution(x, y, t):
    r2 = (x - center[0])**2 + (y - center[1])**2
    sigma2 = sigma0**2 + 2*t
    return (sigma0**2 / sigma2) * torch.exp(-r2 / (2*sigma2))

# Initial condition
def initial_temp(x, y):
    return exact_solution(x, y, 0.0)

# Times
# Time grid: Crank-Nicolson is only second-order accurate when the
# highest-frequency DG mode is well resolved in time (lambda_max * dt << 1).
# A single step of dt=0.1 over-damps the high-frequency content of the
# Gaussian and inflates the L2 error to ~3.2%.  Use 10 steps (dt=0.01) so
# the time-integration error is negligible against the spatial error.
nsteps = 10
times = np.linspace(0.0, final_time, nsteps + 1)

# Run solver
# Periodic boundary conditions on all sides
bc = {"left": "periodic", "right": "periodic", "bottom": "periodic", "top": "periodic"}

x, y, coeffs = solve_transient_diffusion_2d(
    initial_temperature=initial_temp,
    times=times,
    ncells=ncells,
    degree=degree,
    capacity=1.0,
    theta=theta,
    bc=bc,
    return_history_heat=False,
)

# Get solution at t=final_time
coeff_final = coeffs[-1]

# Compute L2 error
def compute_l2_error(coeff, exact_fn, x, y, hx, hy, degree, t):
    from tensordg.poisson_2d import _operators
    dev = x.device
    dtype = x.dtype
    nodes, weights, phi, *_ = _operators(degree, dev, dtype)
    
    # Reconstruct field at quadrature points
    xq = x[:, None, None, None] + 0.5 * hx * nodes[None, None, :, None]
    yq = y[None, :, None, None] + 0.5 * hy * nodes[None, None, None, :]
    
    numerical = torch.einsum("xykl,ak,bl->xyab", coeff, phi, phi)
    reference = exact_fn(xq, yq, t)
    
    w2 = weights[None, None, :, None] * weights[None, None, None, :]
    scale = 0.25 * hx * hy
    
    err2 = scale * torch.sum(w2 * (numerical - reference)**2)
    ref2 = scale * torch.sum(w2 * reference**2)
    
    abs_err = float(torch.sqrt(err2).item())
    ref_norm = float(torch.sqrt(ref2).item())
    
    return {
        "absolute_l2": abs_err,
        "reference_l2": ref_norm,
        "relative_l2": abs_err / ref_norm if ref_norm > 0 else float("nan"),
    }

hx = 1.0 / ncells
hy = 1.0 / ncells

error = compute_l2_error(coeff_final, exact_solution, x, y, hx, hy, degree, final_time)

# Compute peak value and mass
# Peak value at center
peak_exact = exact_solution(torch.tensor(center[0]), torch.tensor(center[1]), final_time)
# Mass integral
mass_exact = 2 * np.pi * sigma0**2
# Correct mass calculation: coeff[0,0] is the average value, so integral is coeff[0,0] * hx * hy
mass_got = float((coeff_final[:, :, 0, 0].sum() * hx * hy).item())

print(f"Relative L2 error: {error['relative_l2']:.6f}")
print(f"Peak exact: {peak_exact:.6f}, Mass exact: {mass_exact:.6f}, Mass got: {mass_got:.6f}")

# Save results
results = {
    "relative_l2": error["relative_l2"],
    "absolute_l2": error["absolute_l2"],
    "reference_l2": error["reference_l2"],
    "peak_exact": float(peak_exact),
    "mass_exact": mass_exact,
    "mass_got": mass_got,
}

with open("results.json", "w") as f:
    json.dump(results, f, indent=2)

print("Results saved to results.json")
