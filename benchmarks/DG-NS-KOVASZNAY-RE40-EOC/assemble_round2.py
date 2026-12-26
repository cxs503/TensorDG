#!/usr/bin/env python3
"""Assemble the round-2 (mission 35012) results and verdict for
DG-NS-KOVASZNAY-RE40-EOC.

Merges the per-case results retrieved from the cluster jobs:
  cj15240  P1 16  (n330)   -- stable, not at steady state at t=1.0
  cj15265  P1 32  (m22)    -- stable, not at steady state at t=1.0
  cj15241  P2 16  (m22)    -- DIVERGED (unstable)
and writes results.json + verdict.json in this directory.

The full ladder (P1 16/32, P2 16/32, P3 16) is NOT executable within the
compute budget, and P2/P3 are unstable, so the verdict is an honest FAIL.
"""
from __future__ import annotations

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))

# --- per-case results (retrieved from cluster jobs; zero hand-copy) --------
P1_16 = {
    "degree": 1, "ncells": 16, "wall_seconds": 489.80134534830815,
    "velocity_l2_error": 0.060586558433354865,
    "velocity_l2_error_full": {
        "u": 0.052536147204482464, "v": 0.364390382308374,
        "velocity": 0.060586558433354865,
        "pressure_dynamic": 4.083343965948422,
        "max_velocity": 2.657385098966826},
    "steady_residual": 0.0014049298205849492,
    "mach": 0.04365166215443273, "dofs": 4096,
    "convergence_met": False, "convergence_time": None,
    "job": "cj15240", "node": "n330",
}
P1_32 = {
    "degree": 1, "ncells": 32, "wall_seconds": 1202.0499095916748,
    "velocity_l2_error": 0.012999426378906203,
    "velocity_l2_error_full": {
        "u": 0.012938262883195323, "v": 0.01984686297923062,
        "velocity": 0.012999426378906203,
        "pressure_dynamic": 1.9576500688933356,
        "max_velocity": 2.6918322278116604},
    "steady_residual": 0.0008680847891726791,
    "mach": 0.04365166215443273, "dofs": 16384,
    "convergence_met": False, "convergence_time": None,
    "job": "cj15265", "node": "m22",
}
P2_16 = {
    "degree": 2, "ncells": 16, "wall_seconds": 906.5425672531128,
    "velocity_l2_error": 3.656982579923389,
    "velocity_l2_error_full": {
        "u": 3.658695672822405, "v": 3.4054033293919668,
        "velocity": 3.656982579923389,
        "pressure_dynamic": 459.0532327469077,
        "max_velocity": 37.065323298446664},
    "steady_residual": 257.2110219890821,
    "mach": 0.04365166215443273, "dofs": 9216,
    "convergence_met": False, "convergence_time": None,
    "job": "cj15241", "node": "m22",
    "diverged": True,
}

results = [P1_16, P1_32, P2_16]

# --- P1 EOC (16 -> 32) -----------------------------------------------------
e1, e2 = P1_16["velocity_l2_error"], P1_32["velocity_l2_error"]
eoc_p1 = math.log(e1 / e2) / math.log(32 / 16)

# --- reference values ------------------------------------------------------
LAM_REF = -0.9637405441957689
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tensordg.kovasznay import decay_rate  # noqa: E402
got_lambda = float(decay_rate(40.0, 2 * math.pi))
rel_lambda = abs(got_lambda - LAM_REF) / abs(LAM_REF)

# --- write combined results.json ------------------------------------------
out = {
    "results": results,
    "partial": True,
    "partial_reason": (
        "full ladder not executable: P2/P3 unstable (P2 16 diverged), "
        "P2 32 exceeds the 120-min job timeout, P3 16 not run"),
    "eocs": {"P1": [eoc_p1], "P2": None, "P3": None},
    "ref_lambda": got_lambda,
    "ref_velocity_l2_error": 0.0,
    "tolerance": 0.02,
}
with open(os.path.join(HERE, "results.json"), "w") as f:
    json.dump(out, f, indent=2)

# --- verdict.json ----------------------------------------------------------
verdict = {
    "mission_id": 35012,
    "round": 2,
    "verdict": "FAIL",
    "ref": {
        "decay_rate_lambda": LAM_REF,
        "eoc_P1_design": 2.0,
        "velocity_l2_error_P2_32": 0.0,
    },
    "got": {
        "decay_rate_lambda": got_lambda,
        "eoc_P1": eoc_p1,
        "velocity_l2_error_P1_16": e1,
        "velocity_l2_error_P1_32": e2,
        "velocity_l2_error_P2_16": P2_16["velocity_l2_error"],
        "P2_16_diverged": True,
        "P2_16_max_velocity": P2_16["velocity_l2_error_full"]["max_velocity"],
        "P2_16_steady_residual": P2_16["steady_residual"],
    },
    "rel_error": {
        "decay_rate_lambda": rel_lambda,
        "eoc_P1": abs(eoc_p1 - 2.0) / 2.0,
        "velocity_l2_error_P2_32": None,  # infeasible: P2 diverges / P2 32 over budget
    },
    "tolerance": {
        "rel_tol": 0.02,
        "quantity": "velocity L2 error at finest mesh (32x32 P2)",
        "note": (
            "ref=0.0 makes rel_error degenerate; the quantity is also "
            "infeasible: P2 is unstable (P2 16 diverged) and P2 32 exceeds "
            "the 120-min job timeout"),
    },
    "repro_cmd": (
        "PYTHONPATH=. python3 benchmarks/DG-NS-KOVASZNAY-RE40-EOC/run.py "
        "--degree 1 --ncells 16 32   (P1 ladder; P2/P3 diverge, see notes)"),
    "artifacts": [
        "benchmarks/DG-NS-KOVASZNAY-RE40-EOC/case.json",
        "benchmarks/DG-NS-KOVASZNAY-RE40-EOC/run.py",
        "benchmarks/DG-NS-KOVASZNAY-RE40-EOC/results.json",
        "benchmarks/DG-NS-KOVASZNAY-RE40-EOC/verdict.json",
        "benchmarks/DG-NS-KOVASZNAY-RE40-EOC/figures/fig1_convergence.png",
    ],
    "notes": (
        "HONEST-FAIL (round 2, mission 35012). Reference lambda verified "
        "independently with 50-digit mpmath (-0.96374054419576703218, "
        "residual -1.7e-49); case-card value is the float64 rounding, so the "
        "reference is correct. P1 is stable and attains ~design order: "
        f"EOC(P1, 16->32) = {eoc_p1:.2f} (design 2, within 0.5). However: "
        "(1) P2 is UNSTABLE -- P2 16 diverged (max_velocity 37.1 vs exact "
        "2.66, steady_residual 257, velocity L2 error 3.66), so the P2/P3 "
        "cases cannot be run; (2) the primary tolerance quantity (velocity "
        "L2 error at 32x32 P2) is infeasible (P2 diverges; P2 32 alone is "
        "~197 min > 120-min job timeout); (3) the convergence criterion "
        "(chunk change < 1e-10) is NOT met at t_max=1.0 -- P1 is not at "
        "steady state (residual 1.4e-3 / 8.7e-4, L2 error still growing "
        "2.3e-2 -> 6.1e-2 over the march), so the reported P1 errors "
        "include a transient component and the EOC is approximate. The "
        "full ladder is infeasible within the compute budget. Next steps: "
        "investigate the P2/P3 instability (solver bug vs boundary "
        "condition vs parameter), and reconcile t_max=1.0 with the 1e-10 "
        "criterion (they are inconsistent: the criterion needs t~7 at the "
        "observed decay rate)."),
}
with open(os.path.join(HERE, "verdict.json"), "w") as f:
    json.dump(verdict, f, indent=2)

print(f"verdict: FAIL")
print(f"eoc_P1 = {eoc_p1:.3f} (design 2)")
print(f"rel_lambda = {rel_lambda:.3e}")
print(f"P1 16 err = {e1:.4e}, P1 32 err = {e2:.4e}")
print(f"P2 16 DIVERGED (max_vel {P2_16['velocity_l2_error_full']['max_velocity']:.1f}, residual {P2_16['steady_residual']:.1f})")
print("wrote results.json + verdict.json")
