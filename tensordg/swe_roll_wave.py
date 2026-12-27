"""Exact roll-wave (periodic travelling wave) of the 1-D SWE with Manning friction.

Physical model
--------------
The classical roll wave (Whitham 1958, Ch. 19; Benney 1966, J. Math. Phys.
7:150) is a *periodic travelling wave* of the shallow water equations **with
bottom friction**.  It is NOT a solution of the frictionless SWE with a
constant bed-slope source: substituting h = H(xi), u = U(xi), xi = x - c t
into the frictionless system gives the autonomous ODE

    H' = g S0 H^3 / (g H^3 - Q^2),        U = c - Q/H,

which has a single equilibrium H* = (Q^2/g)^(1/3); an autonomous 1-D ODE
with one equilibrium admits no non-constant periodic orbit.  (See
``tests/test_swe_roll_wave.py`` for the numeric confirmation.)

With Manning friction the momentum source is

    g h S0 - g n^2 |u| u / h^(1/3),

and the travelling-wave reduction becomes

    H' = N(H) / D(H),   N = g S0 H - g n^2 |U| U H^(-1/3),
    D = g H - Q^2 / H^2,   U = c - Q/H.

A *genuine* closed orbit (roll wave) requires N(H) to have two zeros H1 < H2
(true turning points, where H' = 0) with D(H) != 0 there.  The pole of D at
H = (Q^2/g)^(1/3) is a singularity, NOT a turning point, and must be excluded.

This module provides:

* :func:`turning_points` -- the genuine turning points (zeros of N) of the
  frictional travelling-wave ODE for a given (c, Q, S0, n).
* :func:`roll_wave_exists` -- True if a closed orbit exists at (c, Q, S0, n).
* :func:`no_frictionless_roll_wave` -- confirm the frictionless SWE admits NO
  smooth periodic travelling wave (the root cause of the R1 FAIL).

The full periodic profile H(xi) (and hence the exact solution h(x,t), u(x,t))
requires integrating the ODE over one wavelength; the ODE is singular at the
turning points (N -> 0), so a production-grade integrator with a
regularising change of variables is needed.  That integration is left as a
follow-up (see the module docstring of the benchmark case); the turning-point
structure above is the certified, robust part.

References
----------
* Whitham (1958), "Linear and Nonlinear Waves", Wiley, Ch. 19.
* Benney (1966), "Long waves in rivers", J. Math. Phys. 7, 150.
* Chow (1959), "Open-Channel Hydraulics", McGraw-Hill, §5 (Manning friction).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.optimize import brentq

GRAVITY = 9.81  # m/s^2


def _numerator(H: float, c: float, Q: float, S0: float, n: float) -> float:
    """N(H) = g S0 H - g n^2 |U| U H^(-1/3),  U = c - Q/H.

    The genuine turning points of the travelling-wave ODE are the zeros of N
    (where H' = 0 and D != 0).
    """
    g = GRAVITY
    U = c - Q / H
    return g * S0 * H - g * n * n * abs(U) * U / H ** (1.0 / 3.0)


def _denominator(H: float, Q: float) -> float:
    """D(H) = g H - Q^2 / H^2.  Zero at the pole H = (Q^2/g)^(1/3)."""
    return GRAVITY * H - Q * Q / (H * H)


def turning_points(c: float, Q: float, S0: float, n: float,
                   H_lo: float = 0.05, H_hi: float = 6.0,
                   n_grid: int = 40000) -> Optional[np.ndarray]:
    """Genuine turning points (zeros of N) of the frictional travelling-wave ODE.

    Returns the sorted array of turning points in (H_lo, H_hi) where D != 0,
    or None if fewer than two are found (no closed orbit).
    """
    Hs = np.linspace(H_lo, H_hi, n_grid)
    pole = (Q * Q / GRAVITY) ** (1.0 / 3.0)
    mask = np.abs(Hs - pole) > 1e-6
    Hs = Hs[mask]
    Ns = np.array([_numerator(H, c, Q, S0, n) for H in Hs])
    s = np.sign(Ns)
    idx = np.where(s[:-1] * s[1:] < 0)[0]
    pts = []
    for i in idx:
        a, b = Hs[i], Hs[i + 1]
        try:
            r = brentq(lambda H: _numerator(H, c, Q, S0, n), a, b, xtol=1e-13)
        except ValueError:
            continue
        # Reject a "zero" that is actually the pole (D ~ 0 there).
        if abs(_denominator(r, Q)) > 1e-9:
            pts.append(r)
    pts = np.array(sorted(pts))
    return pts if len(pts) >= 2 else None


def roll_wave_exists(c: float, Q: float, S0: float, n: float) -> bool:
    """True if the frictional travelling-wave ODE has a closed orbit at (c, Q)."""
    return turning_points(c, Q, S0, n) is not None


def no_frictionless_roll_wave(Q: float, S0: float,
                              H_lo: float = 0.05, H_hi: float = 6.0,
                              n_grid: int = 40000) -> bool:
    """Confirm the frictionless SWE admits NO smooth periodic travelling wave.

    The frictionless travelling-wave ODE is H' = g S0 H^3 / (g H^3 - Q^2),
    autonomous with a single equilibrium H* = (Q^2/g)^(1/3).  We confirm
    numerically that the RHS has at most one sign change in (H_lo, H_hi)
    (the pole at H* is a singularity, not a zero), which rules out a closed
    orbit.
    """
    g = GRAVITY
    Hs = np.linspace(H_lo, H_hi, n_grid)
    pole = (Q * Q / g) ** (1.0 / 3.0)
    mask = np.abs(Hs - pole) > 1e-6
    Hs = Hs[mask]
    fs = g * S0 * Hs ** 3 / (g * Hs ** 3 - Q * Q)
    s = np.sign(fs)
    idx = np.where(s[:-1] * s[1:] < 0)[0]
    return len(idx) <= 1
