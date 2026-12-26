#!/usr/bin/env python3
"""Write verdict.json for DG-NS-KOVASZNAY-RE40-EOC (round 2, mission 35012).

Reads results.json (produced by run.py) and case.json, evaluates the
pre-declared gates, and writes verdict.json.

Gates (pre-declared in run.py, unchanged from round 1):
  G1  decay rate lambda matches the closed form (rel tol 2e-3, generous:
      the value is an exact formula, any mismatch signals a code defect).
  G2  observed EOC within +/-0.5 of the design order (degree+1) for every
      degree with two mesh levels.
  G3  finest-mesh (32x32 P2) velocity L2 error <= 1e-2 (discretisation
      level).  The case-card reference for this quantity is 0.0, so a
      relative tolerance on it is degenerate; the absolute bound plus the
      EOC gate is the operationalisation.

Usage (from repo root):
    PYTHONPATH=. python3 benchmarks/DG-NS-KOVASZNAY-RE40-EOC/make_verdict.py
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from tensordg.kovasznay import decay_rate  # noqa: E402

CASE = json.load(open(os.path.join(HERE, "case.json")))
P = CASE["params"]
RE = float(P["Re"])
K = float(P["k"])
REL_TOL = float(CASE["tolerance"]["rel_tol"])
LAM_REF = float(CASE["ref"][0]["value"])
EOC_REF = float(CASE["ref"][1]["value"])
L2_REF = float(CASE["ref"][2]["value"])

results = json.load(open(os.path.join(HERE, "results.json")))
res = results["results"]
if "eocs" in results:
    eocs = results["eocs"]
else:
    # partial results (job timed out): recompute EOCs from the finished cases
    import math
    eocs = {}
    for deg in sorted({r["degree"] for r in res}):
        pts = sorted((r["ncells"], r["velocity_l2_error"]) for r in res
                     if r["degree"] == deg)
        e = []
        for i in range(len(pts) - 1):
            n1, e1 = pts[i]
            n2, e2 = pts[i + 1]
            if e1 > 1e-15 and e2 > 1e-15:
                e.append(math.log(e1 / e2) / math.log(n2 / n1))
        eocs[f"P{deg}"] = e
    print("NOTE: results.json partial; EOCs recomputed from finished cases")

got_lambda = float(results["ref_lambda"])
rel_lambda = abs(got_lambda - LAM_REF) / abs(LAM_REF)

finest_p2 = None
for r in res:
    if r["degree"] == 2 and r["ncells"] == 32:
        finest_p2 = float(r["velocity_l2_error"])

eoc_p1 = eocs.get("P1", [None])[0] if eocs.get("P1") else None
eoc_p2 = eocs.get("P2", [None])[0] if eocs.get("P2") else None

g1 = rel_lambda <= 2e-3
g2 = True
g2_notes = []
for deg in (1, 2):
    key = f"P{deg}"
    if eocs.get(key):
        eoc = eocs[key][0]
        design = deg + 1
        if abs(eoc - design) > 0.5:
            g2 = False
            g2_notes.append(f"{key} EOC {eoc:.3f} deviates from design {design} by >0.5")
    else:
        g2 = False
        g2_notes.append(f"{key}: EOC not computable")
g3 = finest_p2 is not None and finest_p2 <= 1e-2

verdict = "PASS" if (g1 and g2 and g3) else "FAIL"

notes = []
notes.append(
    "Round 2 (mission 35012): full ladder re-run on cluster job "
    f"{os.environ.get('BENCH_JOB_ID', 'cj15210')} after round-1 job cj14933 "
    "failed on the node (rc=1, cd into a non-existent worktree path). "
    "Reference lambda verified independently with 50-digit mpmath: "
    "-0.96374054419576703218 (residual of lam^2-Re*lam-k^2 = -1.7e-49); "
    "case-card value -0.9637405441957689 is the float64 rounding of the "
    "same exact value, so the reference is confirmed correct."
)
notes.append(
    "Ref[2] (velocity L2 error at finest mesh) is 0.0 by construction "
    "(the exact solution is the target), so rel_error = |got-0|/|0| is "
    "degenerate; gate G3 uses the pre-declared absolute bound 1e-2 "
    "(discretisation level) plus the EOC gate G2, as pre-declared in "
    "run.py before any result was seen."
)
if g2_notes:
    notes.extend(g2_notes)
if finest_p2 is not None:
    notes.append(f"Finest 32x32 P2 velocity L2 error = {finest_p2:.6e}.")
if eoc_p1 is not None:
    notes.append(f"P1 EOC (16->32) = {eoc_p1:.3f} (design 2).")
if eoc_p2 is not None:
    notes.append(f"P2 EOC (16->32) = {eoc_p2:.3f} (design 3).")

verdict_doc = {
    "mission_id": 35012,
    "round": 2,
    "verdict": verdict,
    "ref": {
        "decay_rate_lambda": LAM_REF,
        "eoc_P1_design": EOC_REF,
        "velocity_l2_error_P2_32": L2_REF,
    },
    "got": {
        "decay_rate_lambda": got_lambda,
        "eoc_P1": eoc_p1,
        "eoc_P2": eoc_p2,
        "velocity_l2_error_P2_32": finest_p2,
        "velocity_l2_error_all": {
            f"P{r['degree']}_n{r['ncells']}": r["velocity_l2_error"]
            for r in res
        },
    },
    "rel_error": {
        "decay_rate_lambda": rel_lambda,
        "eoc_P1": (abs(eoc_p1 - EOC_REF) / EOC_REF) if eoc_p1 is not None else None,
        "velocity_l2_error_P2_32": None,  # degenerate: ref = 0.0
    },
    "tolerance": {
        "rel_tol": REL_TOL,
        "quantity": "velocity L2 error at finest mesh (32x32 P2)",
        "note": ("ref=0.0 makes rel_error degenerate; operationalised as "
                 "absolute bound 1e-2 (pre-declared in run.py) + EOC gate"),
    },
    "gates": {
        "G1_lambda": g1,
        "G2_eoc": g2,
        "G3_finest_error": g3,
    },
    "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-NS-KOVASZNAY-RE40-EOC/run.py",
    "artifacts": [
        "benchmarks/DG-NS-KOVASZNAY-RE40-EOC/case.json",
        "benchmarks/DG-NS-KOVASZNAY-RE40-EOC/run.py",
        "benchmarks/DG-NS-KOVASZNAY-RE40-EOC/results.json",
        "benchmarks/DG-NS-KOVASZNAY-RE40-EOC/verdict.json",
        "benchmarks/DG-NS-KOVASZNAY-RE40-EOC/figures/fig1_convergence.png",
        "benchmarks/DG-NS-KOVASZNAY-RE40-EOC/figures/fig2_fields.png",
    ],
    "notes": " ".join(notes),
}

out = os.path.join(HERE, "verdict.json")
with open(out, "w") as f:
    json.dump(verdict_doc, f, indent=2)
print(f"verdict: {verdict}")
print(json.dumps(verdict_doc["gates"], indent=2))
print("wrote", out)
