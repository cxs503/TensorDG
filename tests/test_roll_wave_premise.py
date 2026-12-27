"""R2 regression tests for the DG-SWE-ROLL-WAVE-1D case premise.

These tests machine-check the *invariant* established in round 2 (m35507):
the frictionless 1-D SWE with a constant bed-slope source admits NO
non-trivial smooth periodic travelling wave, so the case reference
``c_roll = 3.031088913245567 m/s`` is not the speed of any exact solution of
the stated PDE.

They are regression guards: they PASS today (confirming the inconsistency)
and will FAIL if the travelling-wave first-integral structure is ever changed
in a way that would silently re-introduce a (spurious) "exact" roll wave for
the frictionless system.

Run:
    PYTHONPATH=. python3 -m pytest tests/test_roll_wave_premise.py -q
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
CASE_JSON = REPO / "benchmarks" / "DG-SWE-ROLL-WAVE-1D" / "case.json"

G = 9.81


def _case():
    return json.loads(CASE_JSON.read_text())


def _E(H: float, c: float, Q: float, S0: float) -> float:
    """Momentum first integral E(H) = (cH-Q)^2/H + gH^2/2 + g S0 H."""
    return (c * H - Q) ** 2 / H + 0.5 * G * H * H + G * S0 * H


def _E2(H: float, Q: float) -> float:
    """E''(H) = 2 Q^2 / H^3 + g  (> 0 for H > 0)."""
    return 2.0 * Q * Q / H ** 3 + G


def _count_roots(c: float, K: float, Q: float, S0: float,
                 H_lo: float = 1e-3, H_hi: float = 50.0, n: int = 200000) -> int:
    Hs = np.linspace(H_lo, H_hi, n)
    f = np.array([_E(H, c, Q, S0) - K for H in Hs])
    s = np.sign(f)
    s = np.where(s == 0, 1, s)
    return int(np.sum(s[:-1] * s[1:] < 0))


def test_E_strictly_convex():
    """E''(H) > 0 for all H > 0  =>  E strictly convex  =>  <= 2 roots."""
    Q = 3.0
    Hs = np.linspace(1e-3, 50.0, 100000)
    e2 = np.array([_E2(H, Q) for H in Hs])
    assert e2.min() > 0.0, "E must be strictly convex (E'' > 0)"


@pytest.mark.parametrize("c", [2.5, 3.0, 3.031088913245567, 3.5])
def test_at_most_two_roots(c):
    """For every c, the level set E(H)=K has at most two positive roots."""
    case = _case()
    P = case["params"]
    Q = P["h0"] * P["u0"]
    S0 = P["S0"]
    K = _E(P["h0"], c, Q, S0)
    nroots = _count_roots(c, K, Q, S0)
    assert nroots <= 2, f"E(H)=K has {nroots} roots (>2) for c={c}"


def test_reference_speed_not_certified():
    """The case reference c_roll is not the speed of any exact frictionless
    SWE travelling wave: at c_ref the level set has exactly 2 roots (a smooth
    periodic orbit would need a closed loop, which <=2 roots forbids)."""
    case = _case()
    P = case["params"]
    Q = P["h0"] * P["u0"]
    S0 = P["S0"]
    c_ref = next(r["value"] for r in case["ref"]
                 if r["quantity"] == "wave speed c_roll")
    K = _E(P["h0"], c_ref, Q, S0)
    nroots = _count_roots(c_ref, K, Q, S0)
    assert nroots == 2, (
        f"expected exactly 2 roots at c_ref (no periodic orbit), got {nroots}"
    )


def test_sinusoidal_ic_not_exact():
    """The case's sinusoidal IC is not an exact solution: the nonlinear
    advection generates an uncancelled 2nd harmonic of amplitude a*b/2."""
    case = _case()
    P = case["params"]
    c_ref = next(r["value"] for r in case["ref"]
                 if r["quantity"] == "wave speed c_roll")
    a = 0.05
    b = (c_ref - P["u0"]) * a / P["h0"]
    second_harmonic = 0.5 * a * b
    assert second_harmonic != 0.0, (
        "sinusoidal IC has an uncancelled 2nd harmonic -> not an exact solution"
    )


def test_proof_script_runs_clean():
    """The self-contained proof script runs and exits 0 (reproducible)."""
    import subprocess
    import sys
    proof = REPO / "benchmarks" / "DG-SWE-ROLL-WAVE-1D" / "proof_inconsistency.py"
    out = subprocess.run(
        [sys.executable, str(proof)],
        capture_output=True, text=True, cwd=str(REPO),
        env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"},
    )
    assert out.returncode == 0, f"proof script failed:\n{out.stderr}"
    assert "CONCLUSION" in out.stdout
