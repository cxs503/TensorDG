#!/usr/bin/env python3
import math, sys
from pathlib import Path
import torch
REPO = Path("/root/tp-agent/work/m30763")
sys.path.insert(0, str(REPO))
from tensordg.advection_2d_var import (
    DGAdvection2D, gaussian_bump, rotated_profile, solid_body_rotation)

OMEGA = 2.0 * math.pi
CENTER = (0.5, 0.5)
T = 0.25

def square_profile(x, y, t=0.0):
    x0, y0 = 0.5, 0.75
    half = 0.15
    return torch.where(
        (torch.abs(x - x0) <= half) & (torch.abs(y - y0) <= half),
        torch.ones_like(x), torch.zeros_like(x))

def run(profile, name, ncells=50, degree=2):
    solver = DGAdvection2D(degree=degree, ncells=ncells, dtype=torch.float64)
    coeff0 = solver.project(profile)
    vel = solid_body_rotation(OMEGA, CENTER)
    exact = rotated_profile(profile, OMEGA, CENTER)
    out = solver.solve(coeff0, vel, final_time=T, cfl=0.5)
    e = solver.l2_error(out["coeff"], exact, T, radius=0.45, center=CENTER)
    print(f"{name:20s} n={ncells} p={degree} t={T}: "
          f"relL2_disk={e['relative_l2']:.6e}  mass_drift={out['meta']['mass_drift_rel']:.2e}  "
          f"steps={out['meta']['steps']}")
    return e["relative_l2"]

for n in (25, 50):
    run(gaussian_bump, "gaussian(smooth)", ncells=n, degree=2)
    run(square_profile, "square(disc)", ncells=n, degree=2)
