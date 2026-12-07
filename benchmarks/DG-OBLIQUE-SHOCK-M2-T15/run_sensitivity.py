#!/usr/bin/env python3
"""Sensitivity run for DG-OBLIQUE-SHOCK-M2-T15 (mission m30509).

Runs the SAME 100x50 / [0,4]x[0,2] / M=2 / theta=15deg configuration at
polynomial degree P1 (vs the main P2 run) to show the sensitivity of the
three measured quantities to the polynomial degree.  Also re-runs the P2 case
at 50x25 so the resolution-convergence pair is produced by the same harness
on the same machine (no hand-copied numbers).

Writes sensitivity.json next to this file:
  {
    "points": [ {label, ncells, degree, L2_error_rho, L2_error_p,
                 beta_error_deg, rho_ratio_error, p_ratio_error, steps}, ... ],
    "note": "..."
  }

Usage (single-threaded to avoid the node's multi-thread segfault):
  OMP_NUM_THREADS=1 python3 benchmarks/DG-OBLIQUE-SHOCK-M2-T15/run_sensitivity.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from benchmarks.oblique_shock import Case, run_case

DOMAIN = ((0.0, 4.0), (0.0, 2.0))
X0, Y0 = 2.0, 1.0


def l2_relative_error(num: np.ndarray, exact: np.ndarray, window: np.ndarray) -> float:
    d = num[window] - exact[window]
    e = exact[window]
    denom = float(np.sqrt(np.sum(e * e)))
    if denom == 0.0:
        return 0.0 if float(np.sum(d * d)) == 0.0 else float("inf")
    return float(np.sqrt(np.sum(d * d)) / denom)


def run_one(ncells, degree: int) -> dict:
    case = Case(
        name=f"sens_{degree}_{ncells[0]}x{ncells[1]}",
        description="sensitivity",
        solution_factory="wedge",
        mach=2.0,
        value=15.0,
        ncells=ncells,
        degree=degree,
        final_time=0.06,
        cfl=0.2,
        limiter="tvb",
        tvb_constant=100.0,
        limiter_stage="final",
    )
    record, measured, solution, (x, y) = run_case(case, domain=DOMAIN, x0=X0, y0=Y0)
    density = measured["fields"]["density"]
    pressure = measured["fields"]["pressure"]
    s_field = measured["s_field"]
    window = measured["inside"]
    rho_e = np.where(s_field > 0.0, solution.downstream.rho, solution.upstream.rho)
    p_e = np.where(s_field > 0.0, solution.downstream.p, solution.upstream.p)
    return {
        "label": f"P{degree} {ncells[0]}x{ncells[1]}",
        "ncells": list(ncells),
        "degree": degree,
        "L2_error_rho": l2_relative_error(density, rho_e, window),
        "L2_error_p": l2_relative_error(pressure, p_e, window),
        "beta_error_deg": record["beta_error_deg"],
        "rho_ratio_error": record["rho_ratio_error"],
        "p_ratio_error": record["p_ratio_error"],
        "theta_error_deg": record["theta_error_deg"],
        "preserve_l1": record["preserve_l1"],
        "steps": record["steps"],
    }


def main() -> int:
    points = []
    # resolution-convergence lower point (P2 50x25); the 100x50 P2 upper point
    # is the main run.py result (not re-run here).
    points.append(run_one((50, 25), 2))
    # degree-sensitivity at the production resolution: P1 (vs main P2 100x50)
    points.append(run_one((100, 50), 1))
    payload = {
        "points": points,
        "note": (
            "Same M=2/theta=15deg/[0,4]x[0,2]/HLLC/TVB(final,M=100)/CFL0.2/t=0.06 "
            "configuration. Point 1: P2 50x25 (lower resolution-convergence point; the "
            "100x50 P2 upper point is the main run.py result). Point 2: P1 at the "
            "production 100x50 resolution (degree sensitivity vs the main P2). L2 "
            "errors are relative to the exact Rankine-Hugoniot two-state field over the "
            "interior window; the shock layer dominates and converges roughly first "
            "order in h."
        ),
    }
    (HERE / "sensitivity.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
