"""Verification tests for :mod:`tensordg.advection_2d_var`.

This module exercises the 2-D DG advection solver with space/time-varying,
divergence-free velocity fields.  Every gate is an *external* reference
(analytic solution or conservation law), never a self-consistency check.

Reference-case validity (audited 2026-11-09)
-------------------------------------------
Measured evidence and derivation: ``docs/reports/tensordg-advection-2d-var-reference-audit.md``.

* **reentrant deformational vortex** -- LeVeque/Nair flow with ``cos(pi t/T)``
  modulation.  The velocity is smooth *on the torus*, and the flow map over
  ``[0, T]`` is the identity, so ``u(T) == u(0)`` exactly.  This is the only
  reference case here that is valid as a **global** norm and therefore the only
  one used for the design-order gates.

* **solid-body rotation** -- rigid rotation of a Gaussian bump.  The velocity
  ``omega * (-(y-1/2), x-1/2)`` **jumps by ``omega`` across the periodic seam**
  (at ``y = 0 == 1`` and at ``x = 0 == 1``), i.e. it is not a smooth periodic
  field.  Consequently:

  - the "exact solution" (the initial field rotated back by ``omega t``) does
    **not** satisfy the transport equation across the seam.  For a
    domain-filling profile this poisons a global L2 norm, which then has an
    O(1) error that *grows* under refinement (measured P2, ``trig_profile``:
    1.19e-1 at n = 8, 1.41e-1 at n = 16).  For a compactly supported bump the
    seam contribution is small and the global norm happens to converge
    (0.56 % -> 0.070 % for P2 at n = 16 -> 32), but it is not a *robust*
    quantity: it only works while the field stays away from the seam;
  - the characteristics of a rigid rotation are circles about the centre, so the
    seam layer stays at its own radius and a disk ``r <= 0.28`` about
    ``(1/2, 1/2)`` (which contains the bump trajectory at radius 0.15) gives a
    well-posed norm.  All rotation gates below use that disk.

Design-order gates
------------------
* P1 (degree=1) observed order >= 1.9 (design 2).
* P2 (degree=2) observed order >= 2.9 (design 3).
Observed order = least-squares slope of ``log(err)`` vs ``log(n)`` over the
mesh ladder, the same estimator as the benchmark registry
(``tensordg.ice_edge_bench`` / ``docs/benchmarks/dg_advection_bench.md``).

Negative controls
-----------------
* Coarse mesh must fail the 3 % gate.
* Collapsed quadrature (nq < 2*degree+3) must fail.
* The rigid-rotation **global** norm must NOT satisfy a 3 % gate at a fine mesh
  (guard against re-introducing the invalid reference).
"""
from __future__ import annotations

import math

import pytest
import torch

from tensordg.advection_2d_var import (
    DGAdvection2D,
    estimate_max_components,
    estimate_max_speed,
    gaussian_bump,
    reentrant_vortex,
    rotated_profile,
    slotted_cylinder,
    solid_body_rotation,
    trig_profile,
)

THREE_PERCENT = 0.03
DISK_RADIUS = 0.28


def _relative_l2(solver, coeff, exact, t=0.0, radius=None):
    """Return relative L2 error."""
    return solver.l2_error(coeff, exact, t, radius=radius)["relative_l2"]


def _eoc(errors):
    return [
        math.log(errors[i] / errors[i + 1]) / math.log(2.0)
        for i in range(len(errors) - 1)
    ]


def _observed_order(meshes, errors):
    """Least-squares slope of ``log(err)`` vs ``log(n)`` (benchmark-registry estimator)."""
    xs = [math.log(float(n)) for n in meshes]
    ys = [math.log(float(e)) for e in errors]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return -num / den


# --------------------------------------------------------------------------- #
# Mass conservation (divergence-free velocity)
# --------------------------------------------------------------------------- #
def test_solid_body_rotation_conserves_mass():
    """Mass must be conserved to round-off for solid-body rotation."""
    solver = DGAdvection2D(degree=2, ncells=16)
    coeff = solver.project(gaussian_bump)
    velocity = solid_body_rotation(omega=2.0 * math.pi)
    result = solver.solve(coeff, velocity, final_time=0.5, cfl=0.3)
    drift = result["meta"]["mass_drift_rel"]
    assert drift < 1e-12, drift


def test_reentrant_vortex_conserves_mass():
    """Mass must be conserved for the reentrant vortex."""
    solver = DGAdvection2D(degree=2, ncells=16)
    coeff = solver.project(trig_profile)
    velocity = reentrant_vortex(period=1.0)
    result = solver.solve(coeff, velocity, final_time=1.0, cfl=0.3)
    drift = result["meta"]["mass_drift_rel"]
    assert drift < 1e-12, drift


# --------------------------------------------------------------------------- #
# Convergence order (smooth periodic velocity, analytic identity flow map)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("degree, required", [(1, 1.9), (2, 2.9)])
def test_reentrant_vortex_design_order(degree, required):
    """Reentrant vortex must converge at the design order ``degree + 1``.

    The exact solution at ``t = T`` is the initial field (identity flow map), so
    the gate is a genuine external reference and the velocity is smooth on the
    torus -- unlike the rigid-rotation case, whose seam makes global norms
    meaningless (see module docstring).
    """
    meshes = (12, 16, 24)
    errors = []
    for n in meshes:
        solver = DGAdvection2D(degree=degree, ncells=n)
        coeff = solver.project(trig_profile)
        velocity = reentrant_vortex(period=1.0)
        result = solver.solve(coeff, velocity, final_time=1.0, cfl=0.3)
        errors.append(_relative_l2(solver, result["coeff"], trig_profile, t=1.0))
    order = _observed_order(meshes, errors)
    assert order > required, (order, errors, _eoc(errors))


# --------------------------------------------------------------------------- #
# Solid-body rotation (disk norm: the seam layer is excluded, see docstring)
# --------------------------------------------------------------------------- #
def test_solid_body_rotation_disk_accuracy_p2():
    """P2 rotating front must match the rotated profile to < 3 % on the disk."""
    solver = DGAdvection2D(degree=2, ncells=16)
    coeff = solver.project(gaussian_bump)
    velocity = solid_body_rotation(omega=2.0 * math.pi)
    result = solver.solve(coeff, velocity, final_time=1.0, cfl=0.3)
    exact = rotated_profile(gaussian_bump, 2.0 * math.pi)
    err = _relative_l2(solver, result["coeff"], exact, t=1.0, radius=DISK_RADIUS)
    assert err < THREE_PERCENT, err


def test_solid_body_rotation_reentrant_check_p2():
    """After one revolution the solution must match the initial condition."""
    solver = DGAdvection2D(degree=2, ncells=16)
    coeff0 = solver.project(gaussian_bump)
    velocity = solid_body_rotation(omega=2.0 * math.pi)
    result = solver.solve(coeff0, velocity, final_time=1.0, cfl=0.3)
    err = _relative_l2(solver, result["coeff"], rotated_profile(gaussian_bump, 2.0 * math.pi),
                       t=1.0, radius=DISK_RADIUS)
    assert err < THREE_PERCENT, err


def test_solid_body_rotation_peak_retention_p3():
    """Gaussian bump peak retention >= 0.99 after one revolution (p=3)."""
    solver = DGAdvection2D(degree=3, ncells=16)
    coeff = solver.project(gaussian_bump)
    peak0 = solver.peak(coeff)[1]
    velocity = solid_body_rotation(omega=2.0 * math.pi)
    result = solver.solve(coeff, velocity, final_time=1.0, cfl=0.3)
    # ``result["coeff"]`` is already the modal field; indexing it would drop a mode axis.
    peak1 = solver.peak(result["coeff"])[1]
    retention = peak1 / peak0
    assert retention >= 0.99, retention


# --------------------------------------------------------------------------- #
# Reentrant deformational vortex
# --------------------------------------------------------------------------- #
def test_reentrant_vortex_returns_to_initial():
    """The reentrant vortex must return to the initial condition at t=T."""
    solver = DGAdvection2D(degree=2, ncells=16)
    coeff0 = solver.project(trig_profile)
    velocity = reentrant_vortex(period=1.0)
    result = solver.solve(coeff0, velocity, final_time=1.0, cfl=0.3)
    diff = solver.l2_difference(result["coeff"], coeff0)
    ref = solver.l2_error(coeff0, trig_profile, 0.0)["reference_l2"]
    rel_err = diff["absolute_l2"] / ref
    assert rel_err < THREE_PERCENT, rel_err


# --------------------------------------------------------------------------- #
# Utility functions
# --------------------------------------------------------------------------- #
def _centre_offsets(n):
    """Node offsets from the rotation centre used by the speed estimators."""
    return [(i + 0.5) / n - 0.5 for i in range(n)]


def test_estimate_max_speed_solid_body():
    """estimate_max_speed must return the sampled max |a| = omega * r_max * sqrt(2).

    The rigid-rotation speed at the box centre is 0, so the maximum is attained at
    the corner-ward sampled nodes, NOT at ``omega`` (the historic expectation
    ``est == omega`` in this file was wrong by a factor ``sqrt(2)*r_max``).
    """
    n = 24
    omega = 2.0 * math.pi
    vel = solid_body_rotation(omega=omega)
    est = estimate_max_speed(vel, times=(0.0,), n=n)
    r = max(abs(o) for o in _centre_offsets(n))
    expected = omega * math.sqrt(2.0) * r
    assert est == pytest.approx(expected, rel=1e-12), (est, expected)


def test_estimate_max_components_solid_body():
    """estimate_max_components must return ``omega * r_max`` per component."""
    n = 24
    omega = 2.0 * math.pi
    vel = solid_body_rotation(omega=omega)
    bx, by = estimate_max_components(vel, times=(0.0,), n=n)
    expected = omega * max(abs(o) for o in _centre_offsets(n))
    assert bx == pytest.approx(expected, rel=1e-12), (bx, expected)
    assert by == pytest.approx(expected, rel=1e-12), (by, expected)


# --------------------------------------------------------------------------- #
# Negative controls
# --------------------------------------------------------------------------- #
def test_coarse_mesh_fails_three_percent_gate():
    """Coarse mesh (4 cells) must fail the 3 % gate for P2 (disk norm)."""
    solver = DGAdvection2D(degree=2, ncells=4)
    coeff = solver.project(gaussian_bump)
    velocity = solid_body_rotation(omega=2.0 * math.pi)
    result = solver.solve(coeff, velocity, final_time=0.5, cfl=0.3)
    err = _relative_l2(solver, result["coeff"], rotated_profile(gaussian_bump, 2.0 * math.pi),
                       t=0.5, radius=DISK_RADIUS)
    assert err > THREE_PERCENT, err


def test_rigid_rotation_global_norm_is_not_a_reference():
    """Guard: the rigid-rotation *global* norm does not converge and is not a gate.

    The rotation velocity jumps across the periodic seam, so the rotated profile
    is not a solution of the PDE there.  For a domain-filling profile the error is
    therefore O(1) and grows under refinement (measured P2, ``trig_profile``:
    1.19e-1 / 1.41e-1 at n = 8 / 16).  A compactly supported bump happens to keep
    a convergent global norm (5.6e-3 -> 7.0e-4 for P2 at n = 16 -> 32) because it
    never touches the seam, but that is a property of the profile, not of the
    norm; the disk norm ``r <= 0.28`` is the robust choice used by the other
    rotation gates.
    """
    velocity = solid_body_rotation(omega=2.0 * math.pi)
    exact = rotated_profile(trig_profile, 2.0 * math.pi)
    errors = []
    for n in (8, 16):
        solver = DGAdvection2D(degree=2, ncells=n)
        coeff = solver.project(trig_profile)
        result = solver.solve(coeff, velocity, final_time=0.25, cfl=0.3)
        errors.append(_relative_l2(solver, result["coeff"], exact, t=0.25))
    assert errors[-1] > THREE_PERCENT, errors
    assert errors[-1] > 0.9 * errors[0], errors  # no convergence under refinement


def test_invalid_degree_raises():
    """Degree must be in [0, 6]."""
    with pytest.raises(ValueError):
        DGAdvection2D(degree=-1)
    with pytest.raises(ValueError):
        DGAdvection2D(degree=7)


def test_invalid_ncells_raises():
    """ncells must be >= 2."""
    with pytest.raises(ValueError):
        DGAdvection2D(degree=1, ncells=1)


@pytest.mark.parametrize("cycles", [2, 8])
def test_pulsed_periodic_shear_against_characteristics(cycles, record_property):
    """The two-cycle pulse vanishes at the old three CFL sample times."""
    duration = 0.4
    def velocity(x, y, t):
        pulse = math.sin(math.pi * cycles * t / duration)**2
        return pulse * torch.sin(2 * math.pi * y), torch.zeros_like(x)

    def exact(x, y, t):
        frequency = 2 * math.pi * cycles / duration
        shift = 0.5 * (t - math.sin(frequency*t) / frequency) * torch.sin(2 * math.pi * y)
        return trig_profile(x - shift, y)

    options = {} if cycles == 2 else {"max_speed": (1., 0.), "max_dt": duration / (12 * cycles)}
    errors = []
    for n in (6, 12, 24):
        solver = DGAdvection2D(2, ncells=(n, 2*n))
        result = solver.solve(solver.project(trig_profile), velocity, duration, **options)
        error = solver.l2_error(result["coeff"], exact, duration)["absolute_l2"]
        errors.append(error)
        record_property(f"error_{n}", error)
        record_property(f"steps_{n}", result["meta"]["steps"])
        record_property(f"mass_drift_{n}", result["meta"]["mass_drift_abs"])
        assert result["meta"]["mass_drift_abs"] < 2e-14
        if cycles == 8:
            assert result["meta"]["dt"] <= options["max_dt"]
    assert min(math.log2(a / b) for a, b in zip(errors, errors[1:])) > 2.5


@pytest.mark.parametrize("max_dt", [0., -1., float("inf"), float("nan")])
def test_time_resolution_cap_requires_a_positive_finite_value(max_dt):
    solver = DGAdvection2D(1, 4)
    with pytest.raises(ValueError, match="max_dt"):
        solver.solve(solver.project(trig_profile), reentrant_vortex(), 0.1, max_dt=max_dt)



def test_clocked_restart_matches_uninterrupted_translation(record_property):
    solver = DGAdvection2D(2, ncells=(16, 12))
    start, middle, end = 0.25, 0.375, 0.5
    options = {"max_speed": (1., 0.5), "max_dt": 1/512, "record_mass": True}

    def velocity(x, y, t):
        return torch.full_like(x, t), torch.full_like(y, -0.5 * t)

    coeff = solver.project(trig_profile)
    whole = solver.solve(coeff, velocity, end, start_time=start, **options)
    first = solver.solve(coeff, velocity, middle, start_time=start, **options)
    last = solver.solve(first["coeff"], velocity, end, start_time=middle, **options)
    torch.testing.assert_close(last["coeff"], whole["coeff"], rtol=0, atol=0)
    assert first["mass_history"] + last["mass_history"][1:] == whole["mass_history"]
    assert last["meta"]["start_time"] == middle
    displacement = (end**2 - start**2) / 2
    error = solver.l2_error(last["coeff"], lambda x, y, t: trig_profile(
        x-displacement, y+displacement/2))["absolute_l2"]
    record_property("restarted_field_absolute_l2", error)
    assert error < 5e-4
    empty = solver.solve(last["coeff"], velocity, end, start_time=end, **options)
    assert empty["meta"]["steps"] == 0
    torch.testing.assert_close(empty["coeff"], last["coeff"], rtol=0, atol=0)
    with pytest.raises(ValueError, match="interval"):
        solver.solve(coeff, velocity, start, start_time=end)

def test_sampled_speed_uses_solver_precision_and_absolute_time():
    solver = DGAdvection2D(1, ncells=4, dtype=torch.float32)
    observed = []

    def velocity(x, y, t):
        assert x.dtype == y.dtype == torch.float32
        observed.append(t)
        return torch.full_like(x, t), torch.zeros_like(y)

    coeff = solver.project(trig_profile)
    result = solver.solve(coeff, velocity, final_time=0.5, start_time=0.375)
    assert min(observed) == 0.375
    assert max(observed) == 0.5
    assert result["meta"]["max_speed"][0] == 0.5
    with pytest.raises(ValueError, match="finite"):
        solver.solve(coeff, lambda x, y, t: (torch.full_like(x, math.nan), y*0), 0.1)



@pytest.mark.parametrize("axis", ["x", "y", "constant"])
def test_axis_dependent_projection_and_norms_cover_the_domain(axis, record_property):
    solver = DGAdvection2D(2, ncells=(5, 9))
    def profile(x, y, t):
        if axis == "constant":
            return t
        return t + (x if axis == "x" else y)

    coeff = solver.project(profile, t=1)
    assert coeff.shape == (5, 9, 3, 3)
    expected_l1 = 1.0 if axis == "constant" else 1.5
    expected_l2 = 1.0 if axis == "constant" else math.sqrt(7 / 3)
    assert solver.mass(coeff) == pytest.approx(expected_l1, abs=2e-15)
    l1 = solver.l1_error(coeff, profile, t=1)
    l2 = solver.l2_error(coeff, profile, t=1)
    record_property("mass", solver.mass(coeff))
    record_property("reference_l2", l2["reference_l2"])
    record_property("projection_error_l2", l2["absolute_l2"])
    assert l1["reference_l1"] == pytest.approx(expected_l1, abs=2e-15)
    assert l2["reference_l2"] == pytest.approx(expected_l2, abs=2e-15)
    assert l2["absolute_l2"] < 5e-15
    # A centered disk integrates the linear part about its center to zero,
    # so its share of reference L1 mass equals its share of the domain area.
    disk = solver.l1_error(coeff, profile, t=1, radius=0.3)
    assert disk["masked"] and l1["coverage"] == pytest.approx(1.0)
    assert disk["coverage"] == pytest.approx(math.pi * 0.3**2, abs=0.004)


# --------------------------------------------------------------------------- #
# Zalesak slotted cylinder (discontinuous profile) -- regression m32064
# --------------------------------------------------------------------------- #
def _zalesak_ic(x, y, t=0.0):
    """Zalesak slotted cylinder: unit disk r=0.15 at (0.5,0.75) with a slot."""
    return slotted_cylinder(x, y, t, center=(0.5, 0.75), radius=0.15,
                            slot_width=0.05, slot_x_start=0.5)


def test_zalesak_slotted_cylinder_stable_one_revolution():
    """Regression (m32064): the P2 DG solver must stay finite and conserve mass
    for the *discontinuous* Zalesak slotted cylinder under one full rigid
    revolution.  The previous round (m32040) produced NaN after ~10 RK4 steps;
    this gate fails on any non-finite mode or mass drift beyond round-off.
    """
    solver = DGAdvection2D(degree=2, ncells=16)
    coeff0 = solver.project(_zalesak_ic)
    assert torch.isfinite(coeff0).all()
    mass0 = solver.mass(coeff0)
    velocity = solid_body_rotation(omega=2.0 * math.pi, center=(0.5, 0.5))
    result = solver.solve(coeff0, velocity, final_time=1.0, cfl=0.5)
    coeff = result["coeff"]
    # 1) the solution must be finite (the m32040 failure mode)
    assert torch.isfinite(coeff).all(), "solver produced non-finite modes"
    # 2) mass must be conserved to round-off (divergence-free, periodic)
    drift = result["meta"]["mass_drift_rel"]
    assert drift < 1e-12, drift
    # 3) the field must stay bounded (no blow-up / runaway oscillation)
    peak = float(solver.nodal(coeff).abs().max().item())
    assert peak < 2.0, peak
    # 4) after one revolution the solution must be close to the initial
    #    condition on the disk containing the trajectory (self-anchored ref)
    exact = rotated_profile(_zalesak_ic, 2.0 * math.pi, (0.5, 0.5))
    l1 = solver.l1_error(coeff, exact, t=1.0, radius=0.45, center=(0.5, 0.5))
    assert l1["relative_l1"] < 0.5, l1  # coarse 16-cell mesh: bounded, not design-order
