"""Regression tests for the DG-SWE-DAMBRK-BUMP-1D benchmark (mission 31190).

Round 1 of this benchmark reported ``PASS`` with a mass error of 0.69 % at
N = 200.  The audit showed that this number was **not** a property of the
scheme: it was the sum of two case-level defects, both of which are
regression-tested here.

1. *Initial-condition aliasing* (solver side, new ``ic_projection`` /
   ``ic_breakpoints`` options of :func:`tensordg.swe_1d.solve_swe_1d`).
   The DG state used to be built from the nodal (Gauss-Lobatto-Legendre)
   interpolant of the initial depth.  For the step function of a dam break
   that interpolant aliases the jump, so the modal mean -- the cell average,
   i.e. the quantity the scheme conserves -- is *not* the cell average of
   ``h(x, 0)``.  The deficit was 0.149 % of the total mass at N = 200 and
   1.19 % at N = 50, and it was the whole mass error of the run (the scheme
   itself conserves the modal mean to round-off).
   With the exact L2 projection (cells split at the diaphragm) every cell
   mean is the exact cell average of ``h(x, 0)``.

2. *Mass post-processing* (case side).  The mass used to be read with a
   trapezoid rule over the cell centres, which has an O(dx) bias (0.55 % of
   the mass at N = 200).  The mass is now read from the conserved modal
   mean ``sum_i c0^h_i dx``.

Both defects are O(dx) and *decrease* with refinement, so a resolution
ladder alone cannot separate them from a genuine (also O(dx)) conservation
error -- which is exactly why round 1 could not be audited.  The tests below
are therefore stated against the *exact* discrete values, not against a
loose tolerance.

The well-balanced quantity of the case (Audusse et al. 2004, Sec. 2) is
checked here as well: a lake at rest over the *case bed* must not move.
"""
from __future__ import annotations

import importlib.util
import os

import numpy as np
import pytest
import torch

from tensordg.swe_1d import solve_swe_1d

_CASE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "benchmarks", "DG-SWE-DAMBRK-BUMP-1D")
_spec = importlib.util.spec_from_file_location(
    "dambreak_bump_run", os.path.join(_CASE_DIR, "run.py"))
_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_run)

DIAPHRAGM = _run.DIAPHRAGM
DOMAIN = _run.DOMAIN
MASS_REF = 0.505


def _step_depth(x):
    return torch.where(x < DIAPHRAGM,
                       torch.full_like(x, _run.LEFT_DEPTH),
                       torch.full_like(x, _run.RIGHT_DEPTH))


def _exact_cell_means(ncells, diaphragm=DIAPHRAGM, domain=DOMAIN):
    """Exact L2 cell averages of the dam-break depth."""
    dx = (domain[1] - domain[0]) / ncells
    edges = domain[0] + np.arange(ncells + 1) * dx
    lo = np.clip(np.minimum(edges[:-1], edges[1:]), domain[0], diaphragm)
    hi = np.clip(np.maximum(edges[:-1], edges[1:]), domain[0], diaphragm)
    frac = (hi - lo) / dx
    return _run.LEFT_DEPTH * frac + _run.RIGHT_DEPTH * (1.0 - frac)


# ---------------------------------------------------------------------------
# 1. the exact L2 projection of a discontinuous initial condition
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ncells,diaphragm", [
    (50, 0.45),     # the jump falls on a cell face
    (37, 0.4567),   # the jump falls inside a cell
    (64, 0.31),     # the jump falls inside a cell, other side
])
def test_l2_projection_with_breakpoints_reproduces_exact_cell_means(ncells, diaphragm):
    """Every modal mean must equal the exact cell average of h(x, 0).

    Before the fix the nodal interpolant aliased the jump: at N = 50 the
    cell that straddled the diaphragm had mean 0.25 instead of 0.55, and the
    total mass was 0.499 instead of 0.505 (1.19 % low).
    """
    def initial_h(x):
        return torch.where(x < diaphragm,
                           torch.full_like(x, _run.LEFT_DEPTH),
                           torch.full_like(x, _run.RIGHT_DEPTH))

    _, coeff, _, meta = solve_swe_1d(
        initial_h, lambda x: torch.zeros_like(x),
        lambda x: torch.zeros_like(x),
        ncells=ncells, degree=2, final_time=0.0, domain=DOMAIN, cfl=0.12,
        flux_kind="hll", limiter=None, well_balanced=True,
        ic_projection="l2", ic_breakpoints=[diaphragm])
    assert meta["ic_projection"] == "l2"
    dx = (DOMAIN[1] - DOMAIN[0]) / ncells
    got = coeff[:, 0, 0].numpy()
    want = _exact_cell_means(ncells, diaphragm)
    assert np.abs(got - want).max() < 1e-12, (got, want)
    mass_ref = (_run.LEFT_DEPTH * diaphragm
                + _run.RIGHT_DEPTH * (DOMAIN[1] - DOMAIN[0] - diaphragm))
    assert abs(got.sum() * dx - mass_ref) < 1e-12


def test_split_projection_is_the_exact_l2_projection_not_only_exact_in_the_mean():
    """The closed-form modal coefficients of the L2 projection of a step.

    For a cell whose centre is the jump (xi_d = 0) the exact projection of
    h = 1 (left) / 0.1 (right) onto P2 is c0 = 0.55, c1 = -0.675, c2 = 0
    (the mean, the first and the second moment).  Getting the mean right but
    the moments wrong would still conserve the mass but would represent the
    initial shock incorrectly, so the moments are pinned here as well.
    """
    from tensordg.swe_1d import _l2_projection_split, _operators

    nodes, weights, _, _, _, _ = _operators(2, torch.device("cpu"), torch.float64)
    ncells, dx = 50, 1.0 / 50
    x = (torch.arange(ncells, dtype=torch.float64) + 0.5) * dx
    ch, _ = _l2_projection_split(_step_depth, lambda t: torch.zeros_like(t),
                                x, dx, nodes, weights, 2, [DIAPHRAGM])
    assert abs(float(ch[22, 0]) - 0.55) < 1e-12
    assert abs(float(ch[22, 1]) + 0.675) < 1e-12
    assert abs(float(ch[22, 2])) < 1e-12
    # the cells that are entirely on one side stay constant
    assert abs(float(ch[21, 0]) - 1.0) < 1e-12 and abs(float(ch[21, 1])) < 1e-12
    assert abs(float(ch[23, 0]) - 0.1) < 1e-12 and abs(float(ch[23, 1])) < 1e-12
    assert abs(float(ch[:, 0].sum()) * dx - MASS_REF) < 1e-12


def test_l2_projection_without_breakpoints_is_not_exact_for_an_interior_jump():
    """Guard the *reason* the option exists: without the split the quadrature
    straddles the jump and the cell mean is wrong.

    This is the pre-fix behaviour, kept as an explicit negative control so
    that a future change cannot silently drop the split.
    """
    def initial_h(x):
        return torch.where(x < 0.4567,
                           torch.full_like(x, _run.LEFT_DEPTH),
                           torch.full_like(x, _run.RIGHT_DEPTH))

    dx = (DOMAIN[1] - DOMAIN[0]) / 37
    mass_ref = (_run.LEFT_DEPTH * 0.4567
                + _run.RIGHT_DEPTH * (DOMAIN[1] - DOMAIN[0] - 0.4567))
    for ncells, d, ref in ((37, 0.4567, mass_ref), (50, 0.45, MASS_REF)):
        _, coeff, _, _ = solve_swe_1d(
            initial_h if ncells == 37 else (lambda x: torch.where(
                x < 0.45, torch.full_like(x, _run.LEFT_DEPTH),
                torch.full_like(x, _run.RIGHT_DEPTH))),
            lambda x: torch.zeros_like(x),
            lambda x: torch.zeros_like(x),
            ncells=ncells, degree=2, final_time=0.0, domain=DOMAIN, cfl=0.12,
            flux_kind="hll", limiter=None, well_balanced=True,
            ic_projection="l2")
        plain = float(coeff[:, 0, 0].sum().item() * dx)
        assert abs(plain - ref) > 1e-4, (ncells, plain, ref)


# ---------------------------------------------------------------------------
# 2. the case metric: the conserved modal mean, not the trapezoid rule
# ---------------------------------------------------------------------------
def test_case_mass_is_read_from_the_conserved_modal_mean():
    """The reported mass must be ``sum_i c0^h_i dx`` and must hit 0.505.

    Round 1 read the mass with ``np.trapezoid`` over the cell centres, which
    misses ``(h_first + h_last) * dx / 2`` (0.55 % of the mass at N = 200).
    """
    ncells = 60
    db = _run.run_dam_break(ncells, 2, 0.02, 0.12, "hll", "minmod", DOMAIN)
    dx = (DOMAIN[1] - DOMAIN[0]) / ncells
    modal_mean = float(db["coeff"][:, 0, 0].clamp_min(0.0).sum().item() * dx)
    assert abs(db["mass"] - modal_mean) < 1e-15
    assert abs(db["mass"] - MASS_REF) < 1e-9, db["mass"]
    # the round-1 metric is demonstrably biased (this is the defect that is
    # being kept out of the gated number)
    assert abs(db["mass_trapezoid"] - MASS_REF) > 1e-3, db["mass_trapezoid"]


def test_case_mass_is_conserved_during_the_dam_break():
    """The dam break must not create or destroy mass.

    Round 1 measured 3.4 % at N = 50 (1.19 % of it the aliased initial
    condition, the rest the trapezoid metric).  With both defects fixed the
    mass is conserved to round-off.
    """
    ncells = 50
    db = _run.run_dam_break(ncells, 2, 0.05, 0.12, "hll", "minmod", DOMAIN)
    rel = abs(db["mass"] - MASS_REF) / MASS_REF
    assert rel < 1e-6, rel


# ---------------------------------------------------------------------------
# 3. the well-balanced quantity of the case (Audusse et al. 2004, Sec. 2)
# ---------------------------------------------------------------------------
def test_lake_at_rest_over_the_case_bed_is_machine_precise():
    """A lake at rest over the *case* bump must not move at all.

    This is the reference quantity ``lake_at_rest_drift = 0`` of the case
    (Audusse et al. 2004, Sec. 2, well-balanced property).  It is measured on
    the rest state over the identical bed; the dam-break trajectory cannot
    carry it, because removing the diaphragm *must* change the free surface.
    """
    lake = _run.run_lake_at_rest(60, 2, 0.05, 0.12, "hll", "minmod", DOMAIN,
                                 use_limiter=False)
    assert lake["drift"] < 1e-9, lake["drift"]
    assert lake["u_max"] < 1e-8, lake["u_max"]


def test_the_shock_capturing_limiter_perturbs_the_rest_state():
    """Document the limiter contribution (it is a diagnostic, not a defect).

    The minmod limiter is not part of the Audusse property: it limits the
    smooth but curved rest state near the bump and leaves an O(dx^2) drift.
    The case reports it separately; the test pins the magnitude so that the
    diagnostic cannot be mistaken for a solver defect.
    """
    lake = _run.run_lake_at_rest(60, 2, 0.05, 0.12, "hll", "minmod", DOMAIN,
                                 use_limiter=True)
    assert 0.0 < lake["drift"] < 1e-2, lake["drift"]
