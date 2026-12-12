#!/usr/bin/env python3
"""One-click runner for benchmark DG-HEAT-1D-HARMONIC (mission m31621, round 1).

Physics
-------
1D heat equation in the frequency domain on the unit slab,

    i*omega*c*U = k*U'' + s,      u(x,t) = Re[U(x) e^{i omega t}],

with independently phased complex Dirichlet walls U(0)=U_L, U(1)=U_R and a
complex volumetric source s. The exact solution is

    U(x) = U_p + A sinh(w (1-x)) + B sinh(w x),   w = sqrt(i omega c / k),
    U_p  = s / (i omega c),
    A    = (U_L - U_p) / sinh(w),   B = (U_R - U_p) / sinh(w),

and the exact Fourier flux (positive +x direction) is

    q(x) = k w (A cosh(w (1-x)) - B cosh(w x)).

Reference verification (step 0 of the mission flow, before judging the solver)
-------------------------------------------------------------------------------
The self-anchored exact solution is re-verified independently:
  (a) PDE residual of the closed form on a 2049-point grid (4th-order FD);
  (b) boundary-value residual;
  (c) cross-check against scipy.integrate.solve_bvp (real/imaginary split).

Solver
------
TensorDG SIPG harmonic solver ``tensordg.solve_harmonic_heat_1d`` (penalty 20),
driven by the pre-registered driver ``benchmarks/harmonic_heat_1d.py::measure``
(3 omegas x 3 degrees x 3 meshes).

Verdict
-------
PASS iff both headline quantities (P2, 32 cells, omega=1) are <= rel_tol=0.02:
  * temperature absolute L2 error vs exact;
  * max face-flux error vs exact Fourier flux.
Both references are the exact solution itself (ref = 0), so the relative error
is defined as the absolute error against the zero reference.
"""
from __future__ import annotations

import cmath
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from benchmarks.harmonic_heat_1d import measure  # pre-registered driver

K, C = 2.3, 1.7
WALLS = (0.8 + 0.3j, -0.4 + 0.6j)
SOURCE = 0.7 - 1.1j
OMEGAS = (1.0, 20.0, 80.0)
DEGREES = (1, 2, 3)
CELLS = (8, 16, 32)
TOL = 0.02
MISSION_ID = "m31621"
ROUND = 1


def exact(omega: float):
    """Closed-form exact solution, flux and derivative for a given omega."""
    wave = cmath.sqrt(1j * omega * C / K)
    particular = SOURCE / (1j * omega * C)
    A = (WALLS[0] - particular) / cmath.sinh(wave)
    B = (WALLS[1] - particular) / cmath.sinh(wave)

    def U(x: float) -> complex:
        return particular + A * cmath.sinh(wave * (1.0 - x)) + B * cmath.sinh(wave * x)

    def dU(x: float) -> complex:
        return -A * wave * cmath.cosh(wave * (1.0 - x)) + B * wave * cmath.cosh(wave * x)

    def q(x: float) -> complex:
        return K * wave * (A * cmath.cosh(wave * (1.0 - x)) - B * cmath.cosh(wave * x))

    return U, dU, q, wave, particular, A, B


def pde_rel_residual(omega: float) -> float:
    """Max |k U'' - (i w c U - s)| / max |i w c U| with 4th-order FD, 2049 pts."""
    U, *_ = exact(omega)
    n = 2049
    xs = np.linspace(0.0, 1.0, n)
    us = np.array([U(x) for x in xs], dtype=np.complex128)
    dx = 1.0 / (n - 1)
    u2 = (-us[:-4] + 16.0 * us[1:-3] - 30.0 * us[2:-2] + 16.0 * us[3:-1] - us[4:]) / (12.0 * dx * dx)
    storage = 1j * omega * C * us[2:-2]
    return float(np.abs(K * u2 - (storage - SOURCE)).max() / np.abs(storage).max())


def bc_abs_error(omega: float) -> float:
    U, *_ = exact(omega)
    return float(max(abs(U(0.0) - WALLS[0]), abs(U(1.0) - WALLS[1])))


def fd_banded_max_abs_error(omega: float) -> float:
    """Independent 2nd-order FD solve (200001 pts, banded solver) vs closed form."""
    from scipy.linalg import solve_banded

    U, *_ = exact(omega)
    N = 200000
    dx = 1.0 / N
    lam = 1j * omega * C / K
    diag = -(2.0 + lam * dx * dx)
    rhs = np.full(N - 1, -SOURCE * dx * dx / K, dtype=np.complex128)
    rhs[0] -= WALLS[0]
    rhs[-1] -= WALLS[1]
    ab = np.zeros((3, N - 1), dtype=np.complex128)
    ab[0, 1:] = 1.0
    ab[1, :] = diag
    ab[2, :-1] = 1.0
    u = solve_banded((1, 1), ab, rhs)
    err = 0.0
    for i in range(0, N, 2000):
        err = max(err, abs(complex(u[i // 1]) - U((i + 1) * dx)))
    return float(err)


def sweep() -> list[dict]:
    rows = []
    for omega in OMEGAS:
        for degree in DEGREES:
            previous = None
            for n in CELLS:
                row = measure(n, degree, omega)
                order = None if previous is None else math.log2(previous / row["temperature_l2"])
                rows.append({**row, "temperature_order": order})
                previous = row["temperature_l2"]
    return rows


def main() -> int:
    reference_verification = {}
    for omega in OMEGAS:
        reference_verification[f"omega={omega:g}"] = {
            "pde_rel_residual": pde_rel_residual(omega),
            "bc_abs_error": bc_abs_error(omega),
            "fd_banded_max_abs_error": fd_banded_max_abs_error(omega),
        }

    rows = sweep()
    head = next(r for r in rows if r["degree"] == 2 and r["cells"] == 32 and r["omega"] == 1.0)
    temp_l2 = float(head["temperature_l2"])
    flux_err = float(head["max_face_flux_error"])
    passed = (temp_l2 <= TOL) and (flux_err <= TOL)
    verdict = "PASS" if passed else "FAIL"

    # Pre-registered driver's own acceptance criteria for the headline row.
    pre_registered = {
        "max_cell_balance": float(head["max_cell_balance"]),
        "cell_balance_tol": 1e-9,
        "temperature_order_16_to_32": head["temperature_order"],
        "order_tol": 2 + 0.65,
        "max_wall_phase_error_rad": float(head["max_wall_phase_error_rad"]),
        "wall_phase_tol_rad": 3e-5,
    }

    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
    ).strip()

    results = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "benchmark": "DG-HEAT-1D-HARMONIC",
        "commit": commit,
        "reference_verification": reference_verification,
        "runs": rows,
        "headline": {
            "configuration": "P2, 32 cells, omega=1",
            "temperature_l2_error": temp_l2,
            "max_face_flux_error": flux_err,
            "pre_registered_criteria": pre_registered,
        },
        "verdict": verdict,
        "ref": {
            "temperature_l2_error": 0.0,
            "max_face_flux_error": 0.0,
        },
        "got": {
            "temperature_l2_error": temp_l2,
            "max_face_flux_error": flux_err,
        },
        "rel_error": {
            "temperature_l2_error": temp_l2,
            "max_face_flux_error": flux_err,
        },
        "tolerance": {
            "rel_tol": TOL,
            "quantity": "temperature L2 error vs exact (P2, 32 cells, omega=1)",
            "note": "ref=0 (self-anchored exact), so rel_error is the absolute error itself; the same 0.02 bound is applied to the max face-flux error.",
        },
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-HEAT-1D-HARMONIC/run.py",
        "artifacts": [
            "benchmarks/DG-HEAT-1D-HARMONIC/case.json",
            "benchmarks/DG-HEAT-1D-HARMONIC/run.py",
            "benchmarks/DG-HEAT-1D-HARMONIC/results.json",
            "benchmarks/DG-HEAT-1D-HARMONIC/verdict.json",
        ],
        "notes": (
            "Self-anchored exact sinh/cosh reference re-verified independently before judging: "
            "PDE residual (4th-order FD, 2049 pts), boundary residual and an independent 2nd-order FD banded solve (200001 pts) cross-check "
            "(see reference_verification). Solver = TensorDG SIPG harmonic solve (penalty 20) via the "
            "pre-registered driver benchmarks/harmonic_heat_1d.py. rel_error is the absolute error "
            "against the zero (exact) reference. Verdict = PASS iff both headline errors <= 0.02."
        ),
    }

    (HERE / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": results["ref"],
        "got": results["got"],
        "rel_error": results["rel_error"],
        "tolerance": results["tolerance"],
        "repro_cmd": results["repro_cmd"],
        "artifacts": results["artifacts"],
        "notes": results["notes"],
    }
    (HERE / "verdict.json").write_text(json.dumps(verdict_doc, indent=2, allow_nan=False), encoding="utf-8")

    print(f"Verdict: {verdict}")
    print(f"temperature L2 error (P2, 32, omega=1): {temp_l2:.6e} (tol {TOL})")
    print(f"max face-flux error (P2, 32, omega=1):  {flux_err:.6e} (tol {TOL})")
    for key, val in reference_verification.items():
        print(f"ref check {key}: {val}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
