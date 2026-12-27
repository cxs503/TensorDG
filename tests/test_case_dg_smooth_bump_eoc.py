"""Regression tests for the DG-SMOOTH-BUMP-ROT-EOC regularity diagnosis.

Mission 35585 (round 3 of benchmark DG-SMOOTH-BUMP-ROT-EOC).

The benchmark measures the disk-relative L1 error of a 2-D rigid-body
rotation (omega = 2*pi, T = 1) on a P1/P2/P3 x 16/32/64 ladder and compares
the observed EOC against the DG design order p+1 (Cockburn & Shu 1998,
J. Comput. Phys. 141, 199-224).  Its declared initial profile is the C^1
compact bump ``u = (1-(r/R)^2)^2``.

What these tests pin down
-------------------------
1. ``test_smooth_bump_is_c1_not_c2``: the declared profile has a jump in its
   second derivative at r = R (|jump| = 8/R^2); it is *not* C^2.
2. ``test_solver_reaches_design_order_on_smooth_data``: the same solver
   (``DGAdvection2D``), the same rigid rotation and the same disk-relative
   L1 norm reach the design order p+1 on a smooth periodic profile.  This
   guards the solver side of the benchmark: a solver regression that broke
   design order would fail here.
3. ``test_c1_bump_l1_eoc_ceiling``: on the declared C^1 bump the observed
   L1 EOC stays far below the design order for P2/P3 (regularity ceiling
   u in H^{5/2-eps}).  This locks the diagnosis of the honest FAIL: if a
   future change silently swapped in a smoother profile (or a different
   norm) the ceiling would disappear and this test would fail loudly.

The 2-D legs run at T = 0.25 (quarter revolution) and n = 8, 16 so the whole
file runs in well under two minutes on one CPU core; the observed EOC on the
C^1 bump is the same at T = 0.25 and T = 1 (2.39 vs 2.41 for P2, 2.35 vs
2.37 for P3) and the solver's design order does not depend on T either.
"""
from __future__ import annotations

import math

import pytest
import torch

from tensordg.advection_2d_var import (
    DGAdvection2D,
    rotated_profile,
    smooth_bump,
    solid_body_rotation,
    trig_profile,
)

ROT_CENTER = (0.5, 0.5)
BUMP_CENTER = (0.5, 0.35)
BUMP_RADIUS = 0.15
DISK_RADIUS = 0.28
OMEGA = 2.0 * math.pi


def _l1_after_rotation(profile, degree: int, ncells: int, final_time: float) -> float:
    solver = DGAdvection2D(degree=degree, ncells=ncells, device="cpu",
                           dtype=torch.float64)
    coeff0 = solver.project(profile)
    velocity = solid_body_rotation(omega=OMEGA, center=ROT_CENTER)
    result = solver.solve(coeff0, velocity, final_time=final_time, cfl=0.5)
    exact = rotated_profile(profile, OMEGA, center=ROT_CENTER)
    return solver.l1_error(result["coeff"], exact, t=final_time,
                           radius=DISK_RADIUS, center=ROT_CENTER)["relative_l1"]


def _eoc(e_coarse: float, e_fine: float, ratio: float = 2.0) -> float:
    return math.log(e_coarse / e_fine) / math.log(ratio)


def test_smooth_bump_is_c1_not_c2():
    """Second derivative of (1-(r/R)^2)^2 jumps by 8/R^2 at r = R."""
    R = BUMP_RADIUS
    peak = 1.0

    def u(r: float) -> float:
        ratio = r / R
        return peak * (1.0 - ratio ** 2) ** 2 if ratio <= 1.0 else 0.0

    # Exact radial derivatives: u_rr = (-4/R^2 + 12 r^2/R^4) inside, 0 outside.
    expected_jump = 8.0 * peak / R ** 2
    # Central second differences straddling r = R.
    h = 1e-5 * R
    r_in = R - 1e-3 * R
    r_out = R + 1e-3 * R
    d2_in = (u(r_in + h) - 2.0 * u(r_in) + u(r_in - h)) / h ** 2
    d2_out = (u(r_out + h) - 2.0 * u(r_out) + u(r_out - h)) / h ** 2
    jump = d2_in - d2_out
    assert jump == pytest.approx(expected_jump, rel=1e-2), (
        f"C1 bump second-derivative jump {jump:.3f} != 8/R^2={expected_jump:.3f}")
    # The function itself and its first derivative are continuous.
    h1 = 1e-6 * R
    slope_in = (u(R) - u(R - h1)) / h1
    slope_out = (u(R + h1) - u(R)) / h1
    assert abs(slope_in) < 1e-4 and abs(slope_out) < 1e-4


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_solver_reaches_design_order_on_smooth_data(degree):
    """DGAdvection2D attains design order p+1 on a smooth periodic profile."""
    e8 = _l1_after_rotation(trig_profile, degree, 8, 0.25)
    e16 = _l1_after_rotation(trig_profile, degree, 16, 0.25)
    order = _eoc(e8, e16)
    design = degree + 1
    assert order >= design - 0.35, (
        f"P{degree}: observed EOC {order:.2f} below design order {design} "
        f"(l1 n8={e8:.3e}, n16={e16:.3e})")


@pytest.mark.parametrize("degree", [2, 3])
def test_c1_bump_l1_eoc_ceiling(degree):
    """The declared C^1 bump keeps the L1 EOC far below design order p+1."""
    profile = lambda x, y, t=0.0: smooth_bump(  # noqa: E731
        x, y, t, center=BUMP_CENTER, radius=BUMP_RADIUS, peak=1.0)
    e8 = _l1_after_rotation(profile, degree, 8, 0.25)
    e16 = _l1_after_rotation(profile, degree, 16, 0.25)
    order = _eoc(e8, e16)
    design = degree + 1
    ceiling = 2.8  # measured: ~2.39 (P2), ~2.35 (P3) at T=0.25
    assert order < ceiling, (
        f"P{degree}: C1 bump EOC {order:.2f} unexpectedly reached the ceiling "
        f"{ceiling} (design order {design}); the declared profile or the norm "
        f"has probably been changed")
    assert order < design - 0.25, (
        f"P{degree}: C1 bump EOC {order:.2f} is within tolerance of design "
        f"order {design}, contradicting the regularity diagnosis")
