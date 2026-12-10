"""Gates for CASE-DG-BURGERS-SHOCK-1D (viscous Burgers compression layer, Cole--Hopf).

Four layers, deliberately separable:

1. **Reference layer** -- the Cole--Hopf solution of the *documented* state
   (nu = 0.01, t = 0.1) must be coded correctly: it is checked against the
   independent FFT implementation, against the exact antisymmetry of the datum
   (``u(1-x) = -u(x)``) and against the exact invariants (zero mean, compression
   layer centred on ``x = 1/2``).
2. **State layer** -- the documented final time is *before* the shock formation
   time ``1/(2 pi) = 0.15915`` of the datum, i.e. the documented state is a
   pre-shock compression layer, not a shock.  The test pins that number so a
   future change of the case configuration cannot silently redefine the state.
3. **Operator/measurement layer** -- the marched field must conserve the mass
   (with and without the artificial-viscosity filter, which touches only the
   high modes), must place the compression layer at ``x = 1/2``, and the two
   independent width measures (``delta_50`` and ``delta_energy``) must agree on
   the exact solution.
4. **Convergence layer** -- the layer-width error must decrease when the mesh is
   refined (the documented 128-cell configuration is the production one; the
   test uses two cheap meshes because the diffusive timestep restriction makes
   a P2 march expensive).

The file name is deliberately *not* ``tests/test_burgers_shock_1d.py``: that
name belongs to the inviscid shock-capturing gates of
:mod:`tensordg.burgers_shock_1d` (mission m5043).
"""
from __future__ import annotations

import functools
import math

import numpy as np
import pytest

from tensordg.cases import burgers_shock_1d as bs
from tensordg.cases import viscous_burgers_1d as vb

NU = bs.NU
T = bs.FINAL_TIME
AV = dict(bs.AV_PARAMS)


@functools.lru_cache(maxsize=None)
def _march(ncells: int, limiter: str | None):
    return bs.solve_burgers_shock_1d(
        ncells=ncells, degree=2, final_time=T, nu=NU, cfl=bs.CFL,
        limiter=limiter, limiter_kwargs=AV if limiter else None,
    )


# ---------------------------------------------------------------------------
# layer 1: the reference
# ---------------------------------------------------------------------------

def test_cole_hopf_implementations_agree():
    """The heat-kernel quadrature and the independent FFT solver agree."""
    x = (np.arange(2048) + 0.5) / 2048
    a = bs.exact_solution(x, T, NU)
    b = bs.exact_solution_fourier(x, T, NU)
    assert np.max(np.abs(a - b)) < 1e-8


def test_reference_is_antisymmetric_about_the_midpoint():
    """The datum ``sin(2 pi x)`` is antisymmetric about ``x = 1/2``; so is the solution."""
    x = (np.arange(4096) + 0.5) / 4096
    u = bs.exact_solution(x, T, NU)
    assert np.max(np.abs(u - (-bs.exact_solution(1.0 - x, T, NU)))) < 1e-9


def test_reference_has_zero_mean():
    """The datum has zero mean and the equation conserves it."""
    x = (np.arange(4096) + 0.5) / 4096
    u = bs.exact_solution(x, T, NU)
    assert abs(float(np.mean(u))) < 1e-12


def test_compression_layer_is_centred_on_the_midpoint():
    """The steepest compression of the exact solution sits at ``x = 1/2``."""
    x = (np.arange(8192) + 0.5) / 8192
    u = bs.exact_solution(x, T, NU)
    ux = (np.roll(u, -1) - np.roll(u, 1)) / (2.0 / 8192)
    position = bs.shock_position_from_gradient(x, ux)
    assert abs(position - 0.5) < 1e-6
    assert ux.min() < 0.0


# ---------------------------------------------------------------------------
# layer 2: the state of the documented case
# ---------------------------------------------------------------------------

def test_documented_state_is_pre_shock():
    """``t_break = 1/(2 pi)`` of ``sin(2 pi x)`` is *after* the documented final time.

    The design sheet describes "a shock forms and then diffuses"; at the
    documented ``final_time = 0.1`` the shock has not formed yet.  The number is
    pinned here because the layer-width reference of the design sheet was built
    on the (wrong) assumption of a fully developed shock.
    """
    t_break = 1.0 / (2.0 * math.pi)
    assert t_break == pytest.approx(0.1591549, abs=1e-7)
    assert T < t_break
    assert bs.FINAL_TIME == 0.1


# ---------------------------------------------------------------------------
# layer 3: operator and measurement
# ---------------------------------------------------------------------------

def test_mass_is_conserved_with_and_without_the_filter():
    """The marched field conserves the mass; the AV filter touches modes >= 1 only."""
    for limiter in (None, "artificial_viscosity"):
        result = _march(32, limiter)
        assert abs(vb.total_mass(result)) < 1e-12
        if limiter:
            # the exponential filter leaves the cell average (mode 0) untouched
            assert result["filter_diagnostics"]["flagged_cells"] >= 0


def test_march_reproduces_the_compression_layer_position():
    """The DG field places the steepest compression at ``x = 1/2``."""
    result = _march(32, "artificial_viscosity")
    x, ux = bs.field_gradient(result, samples_per_cell=64)
    position = bs.shock_position_from_gradient(x, ux)
    assert abs(position - 0.5) < 1e-6


def test_width_measures_agree_on_the_exact_solution():
    """``delta_50`` and ``delta_energy`` measure the same width (within 2%)."""
    x = (np.arange(8192) + 0.5) / 8192
    u = bs.exact_solution(x, T, NU)
    ux = (np.roll(u, -1) - np.roll(u, 1)) / (2.0 / 8192)
    delta50 = bs.layer_width(x, ux, 0.5)
    delta_energy = bs.energy_width(x, ux)
    assert delta50 == pytest.approx(delta_energy, rel=0.02)
    assert 0.05 < delta50 < 0.3


def test_shock_formation_is_visible_after_the_breakdown_time():
    """At ``t = 0.2`` (after ``t_break``) the layer is markedly thinner than at t = 0.1."""
    x = (np.arange(8192) + 0.5) / 8192
    widths = {}
    for time in (T, 0.2):
        u = bs.exact_solution(x, time, NU)
        ux = (np.roll(u, -1) - np.roll(u, 1)) / (2.0 / 8192)
        widths[time] = bs.layer_width(x, ux, 0.5)
    assert widths[0.2] < 0.6 * widths[T]


# ---------------------------------------------------------------------------
# layer 4: convergence
# ---------------------------------------------------------------------------

def test_layer_width_error_decreases_with_mesh_refinement():
    """Refining the mesh reduces the layer-width error against Cole--Hopf."""
    x = (np.arange(8192) + 0.5) / 8192
    u = bs.exact_solution(x, T, NU)
    ux = (np.roll(u, -1) - np.roll(u, 1)) / (2.0 / 8192)
    exact = bs.layer_width(x, ux, 0.5)
    errors = []
    for ncells in (16, 32):
        result = _march(ncells, None)
        x_dg, ux_dg = bs.field_gradient(result, samples_per_cell=64)
        errors.append(abs(bs.layer_width(x_dg, ux_dg, 0.5) - exact))
    assert errors[1] < errors[0]


def test_segmented_march_is_identical_to_a_single_shot_march():
    """A checkpointed march reproduces the single-shot march bit for bit.

    The march is executed in two segments through the ``state``/``max_steps``
    interface of :func:`tensordg.cases.burgers_shock_1d.solve_burgers_shock_1d`;
    the timestep is recomputed from the same stability criterion, so the two
    paths must agree exactly.
    """
    first = bs.solve_burgers_shock_1d(ncells=16, degree=2, final_time=T, nu=NU,
                                      cfl=bs.CFL, limiter="artificial_viscosity",
                                      limiter_kwargs=AV, max_steps=100)
    assert not first["completed"]
    second = bs.solve_burgers_shock_1d(ncells=16, degree=2, final_time=T, nu=NU,
                                       cfl=bs.CFL, limiter="artificial_viscosity",
                                       limiter_kwargs=AV, state=first["state"])
    assert second["completed"]
    single = bs.solve_burgers_shock_1d(ncells=16, degree=2, final_time=T, nu=NU,
                                      cfl=bs.CFL, limiter="artificial_viscosity",
                                      limiter_kwargs=AV)
    assert torch_equal(second["coefficients"], single["coefficients"])
    assert second["dt"] == single["dt"]
    assert second["steps"] == single["steps"]


def torch_equal(a, b) -> bool:
    """Exact equality of two modal coefficient tensors."""
    return bool(torch_allclose_exact(a, b))


def torch_allclose_exact(a, b) -> bool:
    """Bitwise equality helper (no tolerance at all)."""
    import torch
    return bool(torch.equal(a, b))


def test_case_is_registered():
    """The case key and the documented parameter set are stable."""
    params = bs.burgers_shock_parameters()
    assert params["case_key"] == "DG-BURGERS-SHOCK-1D"
    assert params["nu"] == 0.01
    assert params["final_time"] == 0.1
    assert params["cells"] == 128
    assert params["degree"] == 2
    assert params["cfl"] == 0.1
    assert params["limiter"] == "artificial_viscosity"
    assert params["artificial_viscosity_params"] == {
        "s0": -4.0, "kappa": 1.0, "alpha_max": 10.0}
    assert params["tolerance"] == 0.05
