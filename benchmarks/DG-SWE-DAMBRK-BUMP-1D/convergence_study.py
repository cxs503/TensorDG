#!/usr/bin/env python3
"""Convergence study for DG-SWE-DAMBRK-BUMP-1D benchmark."""
import json
import os
import torch
import numpy as np
import tensordg.swe_1d as SWE

CASE_DIR = os.path.dirname(os.path.abspath(__file__))
MASS_REF = 0.505

def bump_bed(x):
    half_w = 0.05
    dx = x - 0.75
    return torch.where(torch.abs(dx) < half_w, 0.3 * (1.0 - (dx/half_w)**2), torch.zeros_like(dx))

def initial_h(x):
    return torch.where(x < 0.45, torch.full_like(x, 1.0), torch.full_like(x, 0.1))

def initial_u(x):
    return torch.zeros_like(x)

def compute_mass(x, h):
    return float(np.trapezoid(h.cpu().numpy(), x.cpu().numpy()))

ncells_list = [50, 100, 200, 400]
results = []

for ncells in ncells_list:
    print(f"Running ncells={ncells}...", flush=True)
    x, coeff, zb_faces, meta = SWE.solve_swe_1d(
        initial_h, initial_u, bump_bed,
        ncells=ncells, degree=2, final_time=0.1,
        domain=(0.0, 1.0), cfl=0.12, flux_kind="hll",
        limiter="tvb", well_balanced=True,
    )
    fields = SWE.reconstruct_fields(coeff, zb_faces)
    h = fields[0]
    mass = compute_mass(x, h)
    mass_err = abs(mass - MASS_REF) / MASS_REF
    results.append({
        "ncells": ncells,
        "dx": 1.0 / ncells,
        "mass": mass,
        "mass_err_rel": mass_err,
        "steps": meta["steps"],
        "dt_last": meta["dt"],
    })
    print(f"  mass={mass:.6f}, err={mass_err:.6e}, steps={meta['steps']}")

# Compute convergence order
orders = []
for i in range(len(results) - 1):
    dx_ratio = results[i]["dx"] / results[i+1]["dx"]
    err_ratio = results[i]["mass_err_rel"] / results[i+1]["mass_err_rel"]
    if err_ratio > 0 and dx_ratio > 0:
        order = np.log(err_ratio) / np.log(dx_ratio)
        orders.append(order)
    else:
        orders.append(None)

for i, r in enumerate(results):
    r["convergence_order"] = orders[i] if i < len(orders) else None

output_path = os.path.join(CASE_DIR, "convergence.json")
with open(output_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nConvergence study saved to {output_path}")
print(f"\nConvergence orders: {[f'{o:.2f}' if o else 'N/A' for o in orders]}")
