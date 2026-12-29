"""Regression test for Kovasznay steady flow at Re=100.

Verifies that the DG-NS solver converges to the exact Kovasznay solution
within the prescribed tolerance when using the corrected boundary conditions
(constant temperature at inflow/outlet).
"""
import os
import sys
import math

import numpy as np
import pytest
import torch

# Ensure the repo root is on the path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tensordg.kovasznay import (
    solve_kovasznay_dg_2d,
    kovasznay_exact,
    kovasznay_thermodynamic_state,
    default_domain,
    decay_rate,
    velocity_l2_error,
)


@pytest.fixture(scope="module")
def kovasznay_params():
    """Standard Kovasznay parameters for Re=100."""
    return {
        "reynolds": 100.0,
        "wavenumber": 2.0 * math.pi,
        "sound_speed": 60.0,
        "prandtl": 0.71,
        "gamma": 1.4,
        "domain": default_domain(),
        "degree": 1,
        "ncells": 16,
        "t_max": 2.0,
        "cfl": 0.5,
        "cfl_viscous": 0.5,
        "outlet": "prescribed",
        "initial_mode": "exact",
    }


def test_kovasznay_re100_convergence(kovasznay_params):
    """Run Kovasznay Re=100 and check steady-state velocity L2 error."""
    p = kovasznay_params
    ncells = (p["ncells"], p["ncells"])

    def monitor(t, coeff, meta):
        return {}

    x, y, coeff, meta = solve_kovasznay_dg_2d(
        ncells=ncells,
        degree=p["degree"],
        reynolds=p["reynolds"],
        wavenumber=p["wavenumber"],
        sound_speed=p["sound_speed"],
        final_time=p["t_max"],
        chunks=20,
        cfl=p["cfl"],
        cfl_viscous=p["cfl_viscous"],
        prandtl=p["prandtl"],
        outlet=p["outlet"],
        initial_mode=p["initial_mode"],
        domain=p["domain"],
        monitor=monitor,
    )

    # Compute velocity L2 error against exact solution
    err = velocity_l2_error(
        coeff,
        ncells=p["ncells"],
        degree=p["degree"],
        domain=p["domain"],
        reynolds=p["reynolds"],
        wavenumber=p["wavenumber"],
        pressure_offset=meta["kovasznay"]["pressure_offset"],
    )

    # The benchmark tolerance is 0.05 (5%) for velocity L2 error.
    # With the corrected boundary conditions, we expect < 1e-3 for P1/16x16.
    assert err["velocity"] < 1e-3, (
        f"Velocity L2 error {err['velocity']:.6e} exceeds tolerance 1e-3. "
        f"Steady residual: {meta['steady_residual']:.6e}"
    )

    # Check that the solution is actually steady (residual is small)
    assert meta["steady_residual"] < 1e-4, (
        f"Steady residual {meta['steady_residual']:.6e} is not small enough."
    )


def test_kovasznay_decay_rate(kovasznay_params):
    """Verify the decay rate lambda matches the analytical formula."""
    lam_ref = decay_rate(kovasznay_params["reynolds"], kovasznay_params["wavenumber"])
    lam_expected = -0.3932378162
    assert abs(lam_ref - lam_expected) < 1e-6, (
        f"Decay rate {lam_ref} does not match expected {lam_expected}"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
