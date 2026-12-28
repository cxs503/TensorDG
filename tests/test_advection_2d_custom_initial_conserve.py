"""Regression tests for the optional initial-profile hook of solve_advection_2d.

Benchmark DG-ADVECT-2D-CONSERVE prescribes the zero-mean profile
u0 = sin(2*pi*x)*sin(2*pi*y); the solver default is 1+sin*sin.  Before the
`initial` keyword existed the prescribed benchmark could not be run at all
(TypeError), so these tests fail on the pre-fix solver and pass afterwards.
"""
import math

import torch

from tensordg import solve_advection_2d

L1_SCALE_SIN = (2.0 / math.pi) ** 2


def _sin_profile(x, y):
    return torch.sin(2.0 * math.pi * x) * torch.sin(2.0 * math.pi * y)


def _mean_one_profile(x, y):
    return 1.0 + _sin_profile(x, y)


def _total_mass(coeff):
    nx, ny = coeff.shape[:2]
    return float(coeff[:, :, 0, 0].sum().item()) / (nx * ny)


def test_custom_zero_mean_initial_is_conserved_over_one_period():
    _, _, c0, _ = solve_advection_2d(
        ncells=16, degree=2, final_time=0.0, velocity=(1.0, 1.0),
        cfl=0.5, dtype=torch.float64, initial=_sin_profile,
    )
    _, _, cT, meta = solve_advection_2d(
        ncells=16, degree=2, final_time=1.0, velocity=(1.0, 1.0),
        cfl=0.5, dtype=torch.float64, initial=_sin_profile,
    )
    m0, mT = _total_mass(c0), _total_mass(cT)
    assert meta["steps"] > 0
    assert torch.isfinite(cT).all()
    # zero-mean profile: absolute drift must stay at round-off level
    assert abs(mT - m0) / L1_SCALE_SIN <= 1e-10, (m0, mT)


def test_custom_initial_zero_field_stays_zero():
    _, _, coeff, _ = solve_advection_2d(
        ncells=8, degree=2, final_time=0.3, velocity=(1.0, 1.0),
        cfl=0.5, dtype=torch.float64,
        initial=lambda x, y: torch.zeros_like(x + y),
    )
    assert float(torch.max(torch.abs(coeff)).item()) == 0.0


def test_custom_initial_mean_one_matches_documented_default():
    _, _, default_coeff, _ = solve_advection_2d(
        ncells=8, degree=2, final_time=0.2, velocity=(1.0, 1.0),
        cfl=0.5, dtype=torch.float64,
    )
    _, _, custom_coeff, _ = solve_advection_2d(
        ncells=8, degree=2, final_time=0.2, velocity=(1.0, 1.0),
        cfl=0.5, dtype=torch.float64, initial=_mean_one_profile,
    )
    assert float(torch.max(torch.abs(default_coeff - custom_coeff)).item()) <= 1e-14


def test_custom_initial_linear_projection_conserves_mean():
    # zero-mean profile must project to a (numerically) zero total mass
    _, _, c0, _ = solve_advection_2d(
        ncells=16, degree=2, final_time=0.0, velocity=(1.0, 1.0),
        cfl=0.5, dtype=torch.float64, initial=_sin_profile,
    )
    assert abs(_total_mass(c0)) <= 1e-12
