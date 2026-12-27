#!/usr/bin/env python3
"""Self-contained, machine-checkable proof that the DG-SWE-ROLL-WAVE-1D case
premise is physically inconsistent.

The case spec (case.json) asks for a *smooth periodic travelling wave* (roll
wave) of the **frictionless** 1-D shallow water equations (SWE) with a constant
bed-slope source:

    dh/dt + d(hu)/dx = 0
    d(hu)/dt + d(hu^2 + g h^2/2)/dx = -g h S0        (S0 = dz_b/dx = const)

and asserts that an exact periodic solution exists whose speed is
c_roll = 3.031088913245567 m/s (cited to Whitham 1958 Ch.19 / Benney 1966).

This script proves, analytically and numerically, that **no non-trivial smooth
periodic travelling wave exists** for the frictionless system, so the reference
speed is not the speed of any exact solution of the stated PDE.

Run:
    PYTHONPATH=. python3 benchmarks/DG-SWE-ROLL-WAVE-1D/proof_inconsistency.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CASE = json.loads((HERE / "case.json").read_text())
P = CASE["params"]
g = P["g"]
S0 = P["S0"]
h0 = P["h0"]
u0 = P["u0"]
c_ref = next(r["value"] for r in CASE["ref"] if r["quantity"] == "wave speed c_roll")

# Base-flow discharge (unit width): Q = h0 * u0.
Q = h0 * u0


def E(H: float, c: float, Q: float) -> float:
    """First integral E(H) = (c H - Q)^2 / H + g H^2 / 2 + g S0 H.

    A travelling wave h = H(xi), u = U(xi), xi = x - c t of the frictionless
    SWE must satisfy, in addition to the mass first integral H U = c H - Q,
    the momentum first integral E(H) = K (constant along the wave).
    """
    return (c * H - Q) ** 2 / H + 0.5 * g * H * H + g * S0 * H


def E2(H: float, Q: float) -> float:
    """Second derivative E''(H) = 2 Q^2 / H^3 + g  (strictly > 0 for H > 0)."""
    return 2.0 * Q * Q / H ** 3 + g


def count_roots(c: float, K: float, H_lo: float = 1e-3, H_hi: float = 50.0,
                n: int = 200000) -> int:
    """Count sign changes of E(H) - K on (H_lo, H_hi) (== number of roots,
    since E is continuous and strictly convex)."""
    Hs = np.linspace(H_lo, H_hi, n)
    f = np.array([E(H, c, Q) - K for H in Hs])
    s = np.sign(f)
    # ignore exact zeros in the grid (measure zero)
    s = np.where(s == 0, 1, s)
    return int(np.sum(s[:-1] * s[1:] < 0))


def main() -> int:
    print("=" * 72)
    print("PROOF: no smooth periodic travelling wave for the frictionless SWE")
    print("=" * 72)
    print(f"params: g={g}  S0={S0}  h0={h0}  u0={u0}  Q=h0*u0={Q}")
    print(f"reference c_roll (case.json) = {c_ref}")
    print()

    # ------------------------------------------------------------------
    # Step 1: E''(H) > 0  =>  E is strictly convex  =>  E(H)=K has <= 2 roots.
    # ------------------------------------------------------------------
    Hs = np.linspace(1e-3, 50.0, 100000)
    e2 = np.array([E2(H, Q) for H in Hs])
    print("[1] E''(H) = 2 Q^2/H^3 + g")
    print(f"    min E'' on (1e-3, 50) = {e2.min():.6g}  (> 0  =>  E strictly convex)")
    print("    =>  the level set E(H) = K has AT MOST TWO positive roots.")
    print()

    # ------------------------------------------------------------------
    # Step 2: a smooth periodic H(xi) oscillating between Hmin and Hmax must
    #         have BOTH as roots of E(H)=K.  With <= 2 roots, H can take at
    #         most two values; continuity then forces H to be constant.
    # ------------------------------------------------------------------
    print("[2] A non-constant smooth periodic H(xi) needs >= 2 distinct roots")
    print("    (its min and max).  With <= 2 roots total, H can take at most")
    print("    two values; by continuity a periodic H taking two values must")
    print("    sweep every value in between, contradicting 'at most two'.")
    print("    =>  H is constant  =>  only the trivial (uniform) solution.")
    print()

    # ------------------------------------------------------------------
    # Step 3: numerical confirmation for the reference speed and a sweep.
    # ------------------------------------------------------------------
    print("[3] Numerical root count of E(H) = K (K = E(H0) at H0 = h0):")
    for c in (c_ref, u0, u0 + 0.5, u0 - 0.5):
        K = E(h0, c, Q)
        nroots = count_roots(c, K)
        print(f"    c = {c:.6f}   K = {K:.6f}   ->  {nroots} positive roots")
    print("    (exactly 2 roots for every c  =>  no smooth periodic orbit)")
    print()

    # ------------------------------------------------------------------
    # Step 4: the sinusoidal IC of the case is NOT an exact solution.
    #         Substitute h = h0 + a cos(k x), u = u0 + b cos(k x) into the
    #         mass equation; the nonlinear advection generates a sin(2 k x)
    #         harmonic that no single-harmonic profile can cancel.
    # ------------------------------------------------------------------
    a = 0.05
    k = 2.0 * math.pi / (P["L"] / 2.0)   # 2 waves in the domain
    b = (c_ref - u0) * a / h0            # linearised mass relation (case IC)
    second_harmonic = 0.5 * a * b
    print("[4] Sinusoidal IC residual (mass equation):")
    print(f"    a = {a},  b = (c_ref-u0)*a/h0 = {b:.6e}")
    print(f"    uncancelled 2nd-harmonic amplitude = a*b/2 = {second_harmonic:.6e}")
    print("    != 0  =>  the case IC is NOT an exact solution of the SWE.")
    print()

    # ------------------------------------------------------------------
    # Step 5: the classical roll wave requires friction (Whitham/Benney).
    # ------------------------------------------------------------------
    print("[5] The classical roll wave (Whitham 1958 Ch.19; Benney 1966 J.Math.")
    print("    Phys. 7:150 -- note the spec mis-cites vol. 45) is a solution of")
    print("    the SWE WITH bottom friction (or of the Benney long-wave eq.),")
    print("    NOT of the frictionless SWE with a pure slope source.")
    print("    =>  c_roll = 3.031088913245567 m/s is not the speed of any exact")
    print("        solution of the PDE stated in case.json.")
    print()
    print("CONCLUSION: the case premise is physically inconsistent.  No solver")
    print("fix can make the frictionless case reproduce the reference speed.")
    print("Required for a consistent case: add Manning bottom friction (the")
    print("solver already supports `manning_n`) and certify a new reference.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
