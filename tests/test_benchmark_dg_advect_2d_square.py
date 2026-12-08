"""Regression tests for the DG-ADVECT-2D-SQUARE benchmark (mission 30763).

Root-cause finding (m30763, round 3)
------------------------------------
The benchmark gate (disk-restricted relative L2 error after one full
revolution <= 5 %) is **not attainable** for the declared configuration
(n=100, P2, discontinuous square profile) with the limiter-free upwind DG
solver.  The error is dominated by the O(h)-wide smearing band that any
finite-difference / finite-volume / DG scheme produces along a
discontinuity; its L2 mass scales as O(sqrt(h)) (perimeter O(1), band width
O(h), error O(1) inside the band).

These tests pin down the *correct* behaviour of the solver so that a future
regression (a bug that adds extra error) is caught:

1. **Smooth-profile design order** -- a smooth (Gaussian) profile advected by
   solid-body rotation must converge at the design order (p+1) in the disk
   norm.  This is the discriminating evidence that the solver is correct:
   the smooth profile converges at 3rd order (P2) while the discontinuous
   square does not, which is the *expected* behaviour, not a bug.

2. **Discontinuous-profile smearing scaling** -- the square's disk L2 error
   must scale as O(sqrt(h)) (observed order in [0.3, 0.7] over the 25->50
   ladder).  A bug that adds extra error would push the observed order well
   outside this band (or make the error much larger than the smearing
   estimate).

3. **Mass conservation** -- the square profile must conserve mass to
   round-off (the velocity is divergence-free and the mesh is periodic).

4. **Mesh-aligned projection** -- at n=100 the square edges lie exactly on
   cell boundaries, so the L2 projection must be exact (rel L2 ~ 0).

Reference: LeVeque 2002, *Finite Volume Methods for Hyperbolic Problems*,
Ch. 19 (DOI 10.1017/cbo9780511791253).
"""
from __future__ import annotations

import math

import pytest
import torch

from tensordg.advection_2d_var import (
    DGAdvection2D,
    gaussian_bump,
    rotated_profile,
    solid_body_rotation,
)

OMEGA = 2.0 * math.pi
CENTER = (0.5, 0.5)
DISK_RADIUS = 0.45  # contains the whole square trajectory (max corner radius 0.4272)


def _square_profile(x, y, t=0.0):
    """Axis-aligned square indicator: 1 inside, 0 outside (discontinuous)."""
    del t
    x0, y0 = 0.5, 0.75
    half = 0.15
    return torch.where(
        (torch.abs(x - x0) <= half) & (torch.abs(y - y0) <= half),
        torch.ones_like(x), torch.zeros_like(x),
    )


def _disk_rel_l2(solver, coeff, exact, t):
    return solver.l2_error(coeff, exact, t, radius=DISK_RADIUS,
                           center=CENTER)["relative_l2"]


def _observed_order(meshes, errors):
    """Least-squares slope of log(err) vs log(n)."""
    xs = [math.log(float(n)) for n in meshes]
    ys = [math.log(float(e)) for e in errors]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return -num / den


# --------------------------------------------------------------------------- #
# 1. Smooth-profile design order (discriminating evidence the solver is right)
# --------------------------------------------------------------------------- #
def test_smooth_profile_design_order_p2():
    """A smooth Gaussian bump must converge at ~3rd order (P2) in the disk norm.

    This is the key discriminating test: if the solver had a bug, the smooth
    profile would NOT converge at the design order.  The discontinuous square
    does not converge at high order (it is limited to O(sqrt(h)) by the
    discontinuity), but the smooth profile must.
    """
    velocity = solid_body_rotation(omega=OMEGA, center=CENTER)
    exact = rotated_profile(gaussian_bump, OMEGA, CENTER)
    meshes = (16, 32)
    errors = []
    for n in meshes:
        solver = DGAdvection2D(degree=2, ncells=n, dtype=torch.float64)
        coeff = solver.project(gaussian_bump)
        out = solver.solve(coeff, velocity, final_time=0.25, cfl=0.5)
        errors.append(_disk_rel_l2(solver, out["coeff"], exact, 0.25))
    order = _observed_order(meshes, errors)
    # Design order for P2 is 3; allow a generous band [2.5, 3.5].
    assert 2.5 <= order <= 3.5, f"smooth profile order {order:.3f} not ~3"
    # And the fine-mesh error must be small (the solver is accurate for smooth data).
    assert errors[-1] < 1e-3, f"smooth profile fine-mesh error {errors[-1]:.3e} too large"


# --------------------------------------------------------------------------- #
# 2. Discontinuous-profile smearing scaling (O(sqrt(h)))
# --------------------------------------------------------------------------- #
def test_square_smearing_scales_as_sqrt_h():
    """The square's disk L2 error must scale as O(sqrt(h)) (order in [0.3, 0.7]).

    A bug that adds extra error (e.g. a wrong flux, a broken periodic BC, or a
    time-integration defect) would push the observed order well outside this
    band, or make the error much larger than the smearing estimate.
    """
    velocity = solid_body_rotation(omega=OMEGA, center=CENTER)
    exact = rotated_profile(_square_profile, OMEGA, CENTER)
    meshes = (25, 50)
    errors = []
    for n in meshes:
        solver = DGAdvection2D(degree=2, ncells=n, dtype=torch.float64)
        coeff = solver.project(_square_profile)
        out = solver.solve(coeff, velocity, final_time=0.25, cfl=0.5)
        errors.append(_disk_rel_l2(solver, out["coeff"], exact, 0.25))
    order = _observed_order(meshes, errors)
    # O(sqrt(h)) => order ~0.5; allow a generous band [0.3, 0.7].
    assert 0.3 <= order <= 0.7, f"square smearing order {order:.3f} not ~0.5"
    # The error must be in the expected range for a smeared discontinuity
    # (not vanishingly small, not O(1)).
    assert 0.05 < errors[-1] < 0.5, f"square fine-mesh error {errors[-1]:.3f} out of range"


# --------------------------------------------------------------------------- #
# 3. Mass conservation
# --------------------------------------------------------------------------- #
def test_square_conserves_mass():
    """The square profile must conserve mass to round-off."""
    solver = DGAdvection2D(degree=2, ncells=32, dtype=torch.float64)
    coeff = solver.project(_square_profile)
    velocity = solid_body_rotation(omega=OMEGA, center=CENTER)
    out = solver.solve(coeff, velocity, final_time=0.25, cfl=0.5)
    drift = out["meta"]["mass_drift_rel"]
    assert drift < 1e-12, f"mass drift {drift:.3e} not round-off"


# --------------------------------------------------------------------------- #
# 4. Mesh-aligned projection is exact at n=100
# --------------------------------------------------------------------------- #
def test_square_projection_exact_at_n100():
    """At n=100 the square edges lie on cell boundaries => exact projection.

    The square (side 0.3, center (0.5, 0.75)) has edges at x=0.35/0.65 and
    y=0.60/0.90.  At n=100 (h=0.01) these are at cell indices 35/65 and
    60/90, i.e. exactly on cell boundaries.  So the L2 projection of the
    indicator onto the P2 space is exact (the indicator is a polynomial on
    each cell).
    """
    solver = DGAdvection2D(degree=2, ncells=100, dtype=torch.float64)
    coeff = solver.project(_square_profile)
    exact = rotated_profile(_square_profile, OMEGA, CENTER)
    proj_err = _disk_rel_l2(solver, coeff, exact, 0.0)
    assert proj_err < 1e-12, f"projection error {proj_err:.3e} not exact"
    # And the projected field must have the correct mass (L1 = 0.09) and peak (1.0).
    l1 = solver.l1_error(coeff, lambda x, y, t=0.0: torch.zeros_like(x),
                         0.0, radius=None, center=CENTER)["absolute_l1"]
    assert abs(l1 - 0.09) < 1e-12, f"projected L1 {l1:.6f} != 0.09"


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
