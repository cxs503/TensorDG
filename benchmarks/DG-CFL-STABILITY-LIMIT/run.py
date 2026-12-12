#!/usr/bin/env python3
"""One-click reproduction for benchmark DG-CFL-STABILITY-LIMIT.

Explicit-RK stability limit of the upwind-DG advection operator
(RK4 / SSP-RK3, P0-P3).

Physics
-------
TensorDG's solvers hard-code the step rule ``dt = cfl * h / ((2p+1) |a|)``
with ``cfl`` a fixed default (0.08 for :mod:`tensordg.advection_1d`) and the
``(2p+1)`` factor a rule of thumb from the RKDG literature.  This benchmark
turns "the default is safe" and "the (2p+1) scaling is the right one" into
measurements on the operator the shipped code assembles and with the time
integrators the shipped code implements:

1. **Exact semi-discrete spectrum.**  The periodic operator matrix of
   ``tensordg.advection_1d._rhs`` is assembled by pushing unit modal vectors
   through the production kernel (``tensordg.dispersion_analysis.
   assemble_operator``), then rotated into its block symbol ``T(theta)`` so
   the branch continuum over wavenumber ``theta = k h`` is available.  The
   sup over ``theta`` is the worst case over *any* mesh.
2. **Exact RK amplification.**  ``R(z)`` of each integrator is reproduced by
   replaying the stage recurrence of ``solve_advection`` on the scalar model
   problem (``u = 1``, ``L u = z u``) -- the coefficients are the code's, not
   typed in from a textbook.
3. **Limit per eigenvalue.**  For every eigenvalue ``lambda`` the first ``dt``
   with ``|R(dt lambda)| > 1`` is computed (scan + bisection); the scheme
   limit is ``min_lambda`` of it.  The RK region is not a real interval, so
   the binding eigenvalue is in general complex and, for ``p >= 2``, is *not*
   the one with the largest modulus.
4. **Empirical confirmation.**  ``solve_advection`` is bisected on its own
   ``cfl`` parameter using the measured growth exponent of the modal norm, so
   the linear prediction is checked against the code path a user actually runs.

Quantities checked against the refs in case.json (all must be within rel_tol):
  * RK4  negative-real-axis interval  ref 2.7852935634  (Hairer & Wanner 1996)
  * SSP-RK3 negative-real-axis interval  ref 2.5127453267 (Gottlieb-Shu-Tadmor 2001)

The "got" values are the intervals measured from the *replayed* amplification
``R(z)`` (the code's own stage recurrence), so the comparison is an
implementation-independent anchor: if the shipped integrators were not the
classical tableaus, the replayed ``R`` would not reproduce these intervals.

Reuses the existing TensorDG capability ``benchmarks/cfl_stability_limit``
(the full study: spectrum + per-eigenvalue limit + empirical solver bisection);
no new solver is introduced.

Usage (from the repository root):
    PYTHONPATH=. python3 benchmarks/DG-CFL-STABILITY-LIMIT/run.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))  # repository root

from benchmarks.cfl_stability_limit import (  # noqa: E402
    INTEGRATORS,
    TOL,
    make_figure,
    real_axis_interval,
    study,
)

MISSION_ID = 31618
ROUND = 1
DEGREES = [0, 1, 2, 3]
REL_TOL = 0.01

#: Classical negative-real-axis stability intervals (case.json refs).
REFS = {
    "rk4": 2.7852935634,
    "ssp_rk3": 2.5127453267,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--degrees", default="0,1,2,3",
                    help="polynomial degrees to scan (comma-separated)")
    ap.add_argument("--json", default=str(CASE_DIR / "results.json"))
    ap.add_argument("--figure", default=str(CASE_DIR / "figures" / "stability_limit.png"))
    args = ap.parse_args()

    degrees = [int(v) for v in args.degrees.split(",")]
    t_start = time.time()

    # Full study on the spec's degrees: theory (theta-sup spectrum) + mesh +
    # empirical solver bisection + mesh sweep + linearised Euler.
    results = study(
        degrees=range(min(degrees), max(degrees) + 1),
        empirical_degrees=range(min(degrees), max(degrees) + 1),
        mesh_sizes=(8,),
        sweep_degree=max(degrees),
    )
    results["wall_s_total"] = time.time() - t_start

    # "got" = the negative-real-axis intervals measured from the code's own
    # replayed amplification R(z) (the study's anchors).
    got = {integ: results["anchors"][f"{integ}_real_axis_interval"]
           for integ in INTEGRATORS}
    rel_error = {k: abs(got[k] - REFS[k]) / abs(REFS[k]) for k in REFS}
    verdict = all(v <= REL_TOL for v in rel_error.values())

    results["ref"] = REFS
    results["got"] = got
    results["rel_error"] = rel_error
    results["verdict"] = "PASS" if verdict else "FAIL"

    # Write results.json (full study, zero hand-typed numbers).
    out_json = Path(args.json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2))

    # Figure: stability-limit curves (dt_max vs p, cfl_max vs p, envelope).
    fig_path = Path(args.figure)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    make_figure(results, fig_path)

    # Verdict.json (the mission gate artifact).
    v = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": results["verdict"],
        "ref": REFS,
        "got": got,
        "rel_error": rel_error,
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "RK4/SSP-RK3 negative-real-axis interval: "
                        "rel_error = |got-ref|/|ref| <= 0.01 for both integrators "
                        "(got = interval measured from the code's replayed R(z))",
        },
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-CFL-STABILITY-LIMIT/run.py",
        "artifacts": [
            "benchmarks/DG-CFL-STABILITY-LIMIT/results.json",
            "benchmarks/DG-CFL-STABILITY-LIMIT/figures/stability_limit.png",
        ],
        "notes": "",
    }
    (CASE_DIR / "verdict.json").write_text(json.dumps(v, indent=2))

    # Per-degree CFL limits (the derived quantity the benchmark is about).
    cfl_rows = {f"P{r['degree']}": {
        "integrator": r["integrator"],
        "dt_max_h_over_a": r["dt_max_h_over_a"],
        "cfl_max": r["cfl_max"],
        "binding_lambda": r["binding_lambda"],
        "binding_theta": r["binding_theta"],
    } for r in results["theory"]}

    print(json.dumps({
        "verdict": v["verdict"],
        "ref": v["ref"],
        "got": {k: round(x, 10) for k, x in v["got"].items()},
        "rel_error": {k: f"{x:.2e}" for k, x in v["rel_error"].items()},
        "cfl_max_per_degree": cfl_rows,
        "worst_cfl_max": min(r["cfl_max"] for r in results["theory"]),
        "default_cfl": results["default_cfl"],
        "wall_s": round(results["wall_s_total"], 1),
    }, indent=2))
    return 0 if v["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
