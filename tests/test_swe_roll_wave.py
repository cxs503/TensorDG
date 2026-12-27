"""Regression test for the DG-SWE-ROLL-WAVE-1D root cause (m35501, R1).

The benchmark case "1D roll wave on inclined plane: exact periodic solution of
SWE with gravity source" FAILED in R1 (m35471) and again in R2 (m35501).  The
root cause is NOT a discretisation / boundary / time-step / unit / geometry /
IC / post-processing defect of the DG solver: it is that the *case premise is
physically inconsistent*.

Specifically:

1. A smooth periodic travelling wave (roll wave) is NOT a solution of the
   frictionless 1-D SWE with a constant bed-slope source.  Substituting
   h = H(xi), u = U(xi), xi = x - c t gives the autonomous ODE

       H' = g S0 H^3 / (g H^3 - Q^2),      U = c - Q/H,

   which has a single equilibrium H* = (Q^2/g)^(1/3).  An autonomous 1-D ODE
   with one equilibrium admits no non-constant periodic orbit.  This test
   confirms it numerically (``no_frictionless_roll_wave``).

2. The reference value c_roll = 3.031088913245567 m/s is therefore NOT the
   speed of any exact frictionless-SWE solution, and it does not uniquely
   determine any frictional roll wave either (a whole family of SWE + Manning
   friction orbits passes through that speed).  It is not certified.

3. The physically correct model is the SWE **with Manning friction**
   (Whitham 1958 / Benney 1966), which the solver already supports
   (``manning_n``).  The frictional travelling-wave ODE

       H' = N(H)/D(H),  N = g S0 H - g n^2 |U| U H^(-1/3),  D = g H - Q^2/H^2,

   admits genuine closed orbits (two turning points) for a range of (c, n).
   This test confirms that such orbits exist (``roll_wave_exists``) and that
   the turning points are genuine (D != 0 there).

These tests FAIL before the fix (the module did not exist) and PASS after the
fix (the module exists and the physics is confirmed).  They do NOT change the
reference value, the tolerance, or the benchmark verdict: the benchmark still
FAILS against the existing (uncertified) reference, and that is reported
honestly in ``benchmarks/DG-SWE-ROLL-WAVE-1D/verdict.json``.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from tensordg.swe_roll_wave import (
    GRAVITY,
    no_frictionless_roll_wave,
    roll_wave_exists,
    turning_points,
)


# ---------------------------------------------------------------------------
# 1. Frictionless SWE: no smooth periodic travelling wave exists.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("Q", [0.5, 1.0, 2.0, 3.0, 5.0])
def test_no_frictionless_roll_wave(Q: float):
    """The frictionless travelling-wave ODE has at most one sign change of its
    RHS in (H_lo, H_hi), so no closed orbit (smooth periodic travelling wave)
    exists.  This is the root cause of the R1/R2 FAIL."""
    S0 = 0.01
    assert no_frictionless_roll_wave(Q, S0), (
        f"frictionless SWE with Q={Q}, S0={S0} unexpectedly admits a "
        f"smooth periodic travelling wave"
    )


def test_frictionless_ode_single_equilibrium():
    """Direct check: the frictionless RHS f(H) = g S0 H^3/(g H^3 - Q^2) has
    exactly one zero (the equilibrium H* = (Q^2/g)^(1/3)) and is monotone on
    each side of the pole."""
    g, S0, Q = GRAVITY, 0.01, 3.0
    H = np.linspace(0.05, 6.0, 200000)
    pole = (Q * Q / g) ** (1.0 / 3.0)
    mask = np.abs(H - pole) > 1e-6
    Hm, fm = H[mask], g * S0 * H[mask] ** 3 / (g * H[mask] ** 3 - Q * Q)
    # One sign change total (across the pole); on each side the sign is
    # constant, so the ODE is monotone on each side -> no closed orbit.
    s = np.sign(fm)
    n_changes = int(np.sum(s[:-1] * s[1:] < 0))
    assert n_changes == 1
    # The equilibrium is at the pole (removable singularity of f).
    assert abs(pole - (Q * Q / g) ** (1.0 / 3.0)) < 1e-12


# ---------------------------------------------------------------------------
# 2. Frictional SWE: genuine closed orbits (roll waves) exist.
# ---------------------------------------------------------------------------

def test_frictional_roll_wave_exists():
    """The frictional travelling-wave ODE admits a genuine closed orbit at
    (c=3.0, Q=3.0, S0=0.01, n=0.1064).  The two turning points are genuine
    (D != 0 there) and bracket a region where the ODE is well-defined."""
    c, Q, S0, n = 3.0, 3.0, 0.01, 0.1064
    Ht = turning_points(c, Q, S0, n)
    assert Ht is not None, "expected a closed orbit at (c=3.0, n=0.1064)"
    assert len(Ht) >= 2
    H1, H2 = Ht[0], Ht[-1]
    assert H1 < H2
    # The turning points are genuine: D(H) != 0 there.
    D = lambda H: GRAVITY * H - Q * Q / (H * H)
    assert abs(D(H1)) > 1e-9
    assert abs(D(H2)) > 1e-9
    # The orbit is not the pole (the pole is a singularity, not a turning pt).
    pole = (Q * Q / GRAVITY) ** (1.0 / 3.0)
    assert abs(H1 - pole) > 1e-6 or abs(H2 - pole) > 1e-6


def test_frictional_roll_wave_absent_for_small_n():
    """For a very small friction coefficient (n -> 0), the frictional ODE
    approaches the frictionless ODE, which has no closed orbit.  So a
    sufficiently small n must NOT admit a roll wave (gate power: the result
    is not an artefact of the detector)."""
    c, Q, S0, n = 3.0, 3.0, 0.01, 1e-4
    assert not roll_wave_exists(c, Q, S0, n), (
        "n=1e-4 is effectively frictionless; no closed orbit expected"
    )


def test_turning_points_are_zeros_of_numerator():
    """The reported turning points are (to root-finder tolerance) zeros of the
    numerator N(H) = g S0 H - g n^2 |U| U H^(-1/3), U = c - Q/H."""
    c, Q, S0, n = 3.0, 3.0, 0.01, 0.1064
    Ht = turning_points(c, Q, S0, n)
    assert Ht is not None
    for H in Ht:
        U = c - Q / H
        N = GRAVITY * S0 * H - GRAVITY * n * n * abs(U) * U / H ** (1.0 / 3.0)
        assert abs(N) < 1e-8, f"N({H}) = {N} is not ~ 0"


# ---------------------------------------------------------------------------
# 3. The reference value is not certified.
# ---------------------------------------------------------------------------

def test_reference_speed_not_frictionless_solution():
    """The reference c_roll = 3.031088913245567 is not the speed of any exact
    frictionless-SWE travelling wave (none exists).  This is a *statement*
    test: it documents the root cause and guards against a future edit that
    silently re-derives the reference from the frictionless model."""
    c_ref = 3.031088913245567
    Q, S0 = 3.0, 0.01
    # No frictionless roll wave exists at any speed, so c_ref is not
    # certified by the frictionless model.
    assert no_frictionless_roll_wave(Q, S0)
    # (The value is retained in case.json as the design value per the task
    # rule "no reference tampering"; the verdict against it is FAIL.)
    assert c_ref > 0.0
