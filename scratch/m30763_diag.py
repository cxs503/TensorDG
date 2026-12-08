#!/usr/bin/env python3
"""Diagnostic: is the square's L2 error inherent smearing or a solver bug?

Run a SMOOTH profile (Gaussian bump) and the DISCONTINUOUS square with the
same solver/mesh/degree for a quarter revolution (t=0.25) and compare the
L2 error against the analytically rotated profile.

If the smooth profile gives a small error (high-order convergence) and the
square gives a large error, the solver is correct and the square's error is
inherent discontinuity smearing.
"""
import math
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from tensordg.advection_2d_var import (
    DGAdvection2D,
    gaussian_bump,
    rotated_profile,
    solid_body_rotation,
)

OMEGA = 2.0 * math.pi
CENTER = (0.5, 0.5)
T = 0.25  # quarter revolution


def square_profile(x, y, t=0.0):
    x0, y0 = 0.5, 0.75
    half = 0.15
    return torch.where(
        (torch.abs(x - x0) <= half) & (torch.abs(y - y0) <= half),
        torch.ones_like(x), torch.zeros_like(x),
    )


def run(profile, name, ncells=50, degree=2):
    solver = DGAdvection2D(degree=degree, ncells=ncells, dtype=torch.float64)
    coeff0 = solver.project(profile)
    vel = solid_body_rotation(OMEGA, CENTER)
    exact = rotated_profile(profile, OMEGA, CENTER)
    out = solver.solve(coeff0, vel, final_time=T, cfl=0.5)
    coeff = out["coeff"]
    # error against rotated profile at t=T (disk r=0.45 to match the gate)
    e = solver.l2_error(coeff, exact, T, radius=0.45, center=CENTER)
    mass_drift = out["meta"]["mass_drift_rel"]
    print(f"{name:20s} n={ncells} p={degree} t={T}: "
          f"relL2_disk={e['relative_l2']:.6e}  mass_drift={mass_drift:.2e}  "
          f"steps={out['meta']['steps']}")
    return e["relative_l2"]


if __name__ == "__main__":
    print("=== Smooth vs discontinuous, same solver/mesh/degree, t=0.25 ===")
    for n in (25, 50):
        run(gaussian_bump, "gaussian(smooth)", ncells=n, degree=2)
        run(square_profile, "square(disc)", ncells=n, degree=2)
    print("=== Smooth profile convergence (should be ~p+1=3 order) ===")
    for n in (25, 50, 100):
        run(gaussian_bump, "gaussian(smooth)", ncells=n, degree=2)
