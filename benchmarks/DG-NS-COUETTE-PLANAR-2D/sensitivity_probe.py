#!/usr/bin/env python3
"""Sensitivity / convergence probe for the fixed Couette benchmark (m35511).

Checks that the exact linear profile is preserved at round-off level across
mesh size, polynomial degree and final time (the steady state must not drift).
"""
import json
import numpy as np
import torch

from tensordg.navier_stokes_2d import solve_couette_flow

H, U, MU = 1.0, 1.0, 0.01


def rel_l2(y, u):
    ue = U * y / H
    return float(np.sqrt(np.mean((u - ue) ** 2)) / np.sqrt(np.mean(ue ** 2)))


rows = []
# 1) mesh refinement at P1
for ny in (8, 16, 32):
    y, u = solve_couette_flow(ncells_x=2, ncells_y=ny, degree=1,
                              final_time=0.1, mu=MU, rho=1.0)
    rows.append({"var": "ny", "ny": ny, "degree": 1, "final_time": 0.1,
                 "rel_l2": rel_l2(y, u)})

# 2) degree sensitivity at 16 cells
for deg in (1, 2, 3):
    y, u = solve_couette_flow(ncells_x=2, ncells_y=16, degree=deg,
                              final_time=0.1, mu=MU, rho=1.0)
    rows.append({"var": "degree", "ny": 16, "degree": deg, "final_time": 0.1,
                 "rel_l2": rel_l2(y, u)})

# 3) final-time drift at P2/16
for ft in (0.1, 0.5, 1.0):
    y, u = solve_couette_flow(ncells_x=2, ncells_y=16, degree=2,
                              final_time=ft, mu=MU, rho=1.0)
    rows.append({"var": "final_time", "ny": 16, "degree": 2, "final_time": ft,
                 "rel_l2": rel_l2(y, u)})

print(json.dumps(rows, indent=2))
with open("benchmarks/DG-NS-COUETTE-PLANAR-2D/sensitivity.json", "w") as f:
    json.dump(rows, f, indent=2)
