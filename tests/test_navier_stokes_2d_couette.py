"""Regression test: 2-D plane Couette flow must preserve the exact profile.

The benchmark ``DG-NS-COUETTE-PLANAR-2D`` (m35470 FAIL -> m35511) exposed a
broken hand-rolled ``navier_stokes_2d`` implementation: its wrong 1-D
diffusion operator and boundary-flux scaling drove the velocity field to
~0, giving a relative L2 error of 0.818 against the exact Couette profile
``u(y) = U*y/H`` (tolerance 3 %).

This test pins the *fixed* implementation: ``solve_couette_flow`` is a thin
wrapper over the verified DG/BR1 ``solve_navier_stokes_dg_2d``, started from
the exact steady profile.  A linear profile is exactly representable in the
P1+ modal space, so a correct no-slip/SIPG discretisation must keep the
relative L2 error below 3 % (measured ~1e-6 at P2/32x16; this test uses a
small mesh so it stays fast while still catching the old 0.818 regression).
"""
import numpy as np
import torch

from tensordg.navier_stokes_2d import solve_couette_flow

H = 1.0
U = 1.0
MU = 0.01


def _interp_u(y, u, y_target):
    """Linear interpolation of the cell-centre profile (exact for linear u)."""
    i = int(np.searchsorted(y, y_target)) - 1
    i = max(0, min(i, len(y) - 2))
    return u[i] + (u[i + 1] - u[i]) * (y_target - y[i]) / (y[i + 1] - y[i])


def test_couette_profile_preserved_small_mesh():
    """The exact linear profile must survive the DG/BR1 advance (rel L2 < 3%)."""
    y, u = solve_couette_flow(
        ncells_x=2, ncells_y=8, degree=1, final_time=0.1,
        mu=MU, rho=1.0, device="cpu", dtype=torch.float64,
    )
    u_exact = U * y / H
    rel_l2 = float(np.sqrt(np.mean((u - u_exact) ** 2)) /
                   np.sqrt(np.mean(u_exact ** 2)))
    # Old broken solver: 0.818.  Fixed solver: ~1e-6.  Gate: 3 %.
    assert rel_l2 < 0.03, f"relative L2 error {rel_l2:.6e} >= 3%"


def test_couette_wall_shear_and_midplane():
    """tau_w = mu*U/H and u(y=0.5) = 0.5 must match the exact values."""
    y, u = solve_couette_flow(
        ncells_x=2, ncells_y=8, degree=1, final_time=0.1,
        mu=MU, rho=1.0, device="cpu", dtype=torch.float64,
    )
    dy = H / 8
    tau_w = MU * (u[1] - u[0]) / dy
    assert abs(tau_w - MU * U / H) < 1e-6, f"tau_w={tau_w:.6e}"

    u_half = _interp_u(y, u, 0.5)
    assert abs(u_half - 0.5) < 1e-6, f"u(y=0.5)={u_half:.6e}"
