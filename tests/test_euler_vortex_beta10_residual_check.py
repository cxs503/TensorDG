"""Regression gate for the DG-EULER-VORTEX-BETA10 exact-solution residual check.

Context (mission m31299, benchmark line, round 2)
-------------------------------------------------
The benchmark ``benchmarks/DG-EULER-VORTEX-BETA10/run.py`` ships a sanity
check, :func:`exact_solution_residual`, that verifies the closed-form
isentropic-vortex reference actually satisfies the 2-D Euler equations
``U_t + F_x + G_y = 0`` to round-off.  A non-vanishing residual would
invalidate the reference against which the solver error is measured.

Defect fixed here
-----------------
The previous implementation called ``.sum()`` on the *stacked* state/flux
tensors **before** differentiating::

    dUdx, = torch.autograd.grad(U.sum(), X, ...)   # sum over ALL components

so every returned gradient was the sum over all conservative components and
the reported "residual" was a meaningless superposition of the equation
residuals (with mismatched component counts: 4 in the state, 3 in each flux).
For a round-off-exact solution it returned O(1e3) (measured 1.23e4 at
beta=10, t=0; 3.53 at beta=5, t=1), falsely suggesting the reference was
invalid, and it could not distinguish a correct reference from a broken one.

The fix assembles the residual **component by component** with the full
four-equation Euler system (total energy as the fourth component, energy flux
``u (E + p)``), so the check now returns the true max relative residual
(measured ~1e-15 .. 1e-12 for the exact vortex).

Regression contract (fails before the fix / passes after)
----------------------------------------------------------
``test_residual_is_roundoff_for_exact_vortex`` -- for the exact free-space
isentropic vortex (beta = 5 and 10, t = 0 and 1) the max relative residual
must be at round-off level (< 1e-10).  Against the pre-fix (superposed)
implementation this assertion FAILS (the broken check returns O(1e3));
against the fixed implementation it PASSES.

The test is fast (autograd on a 101x101 grid, no PDE solve) and is the
"fails before the fix / passes after" gate required by the mission brief.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_PY = REPO_ROOT / "benchmarks" / "DG-EULER-VORTEX-BETA10" / "run.py"

# Round-off-level acceptance for the max relative residual of an exact
# solution.  The fixed check measures ~1e-15 .. 1e-12; the broken check
# measured O(1e3).  1e-10 sits cleanly between the two.
RESIDUAL_TOL = 1e-10


@pytest.fixture(scope="module")
def beta10_run():
    """Load the benchmark's run.py as a module (dir name has a dash)."""
    assert RUN_PY.exists(), f"missing benchmark script: {RUN_PY}"
    spec = importlib.util.spec_from_file_location("dg_euler_vortex_beta10_run", RUN_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_residual_is_roundoff_for_exact_vortex(beta10_run):
    """The exact free-space vortex must satisfy Euler to round-off.

    Fails against the pre-fix (superposed) residual check, which returned
    O(1e3) for this round-off-exact solution; passes against the fixed
    per-component check (~1e-15 .. 1e-12).
    """
    check = beta10_run.exact_solution_residual
    for strength in (5.0, 10.0):
        for t in (0.0, 1.0):
            residual = check(strength, (1.0, 1.0), t)
            assert residual < RESIDUAL_TOL, (
                f"exact-solution residual not at round-off level: "
                f"beta={strength} t={t} residual={residual:.3e} "
                f"(tol {RESIDUAL_TOL:.0e}); the residual check is likely "
                f"still summing component residuals instead of assembling "
                f"them per component"
            )


def test_tvb_limiter_does_not_overflag_smooth_vortex(beta10_run):
    """The benchmark's TVB constant must be scale-consistent (m31299 fix).

    The round-1 value ``tvb_constant=1.0`` was not scale-consistent for the
    strong (beta=10) vortex: the Cockburn-Shu indicator then flags resolved
    *smooth* cells around the velocity peak (where |u''| > 1) and re-projects
    them to a linear reconstruction at every SSP-RK3 sub-step, destroying the
    design order.  The fixed value ``TVB_CONSTANT=10.0`` keeps the limiter
    (almost) inactive on smooth cells.

    Discriminator: the density rel-L2 error at 24x24, t=0.3, which is
    limiter-dominated (the mesh error in density is already small).  Measured:
    tvb_constant=1.0 -> 1.434%; tvb_constant=10.0 -> 0.099%.  The gate fails
    before the fix (1.434% > 0.5%) and passes after (0.099% < 0.5%).
    """
    from tensordg import euler_dg_2d as dg2
    from benchmarks.verify_euler_dg_2d import _vortex_error

    tvb = beta10_run.TVB_CONSTANT
    ncells, degree, t, beta = 24, 2, 0.3, 10.0
    _, _, coeff, _meta = dg2.solve_euler_dg_2d_vortex(
        ncells=ncells, degree=degree, final_time=t, cfl=0.5,
        strength=beta, background_velocity=(1.0, 1.0),
        limiter="tvb", tvb_constant=tvb, limiter_stage="every",
        domain=beta10_run.DOMAIN, flux="hllc",
    )
    nodes, _w, basis, _d, _s = dg2.legendre_operators(degree, max(degree + 2, 3))
    err = _vortex_error(coeff, basis, nodes, beta10_run.DOMAIN, t, beta,
                        (1.0, 1.0), period=10.0, images=2)
    density_err = float(err["density"])
    assert density_err < 0.005, (
        f"TVB limiter over-flagging smooth cells: density rel-L2 = "
        f"{density_err:.4%} at 24x24 t=0.3 with tvb_constant={tvb} "
        f"(tol 0.5%); the TVB constant is not scale-consistent for the "
        f"beta=10 vortex (round-1 used 1.0, which flags resolved smooth "
        f"cells around the velocity peak)"
    )
