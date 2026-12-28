#!/usr/bin/env python3
"""Build verdict.json for DG-HEAT-1D-SIN-EOC from results.json (zero hand-copied numbers).

Predeclared metrics (see case.json predeclared_rules):
  * EOC (P1 case): log2(err(64)/err(128)) on absolute L2 error -- finest grid pair
  * u_max: max|u_num(x,T)| on Gauss sample points, finest configuration (P3, n=128)
PASS iff rel_error = |got-ref|/|ref| <= 0.1 for BOTH quantities.
"""
from __future__ import annotations

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
MISSION_ID = "m35844"
ROUND = 1
REL_TOL = 0.1


def main() -> None:
    res = json.load(open(os.path.join(HERE, "results.json")))
    ref_eoc = res["ref"]["eoc_P1"]
    ref_umax = res["ref"]["u_max"]

    got_eoc = res["eoc"]["P1"]["64to128"]
    got_umax = res["runs"]["P3_n128"]["u_max"]

    rel_eoc = abs(got_eoc - ref_eoc) / abs(ref_eoc)
    rel_umax = abs(got_umax - ref_umax) / abs(ref_umax)

    verdict = "PASS" if (rel_eoc <= REL_TOL and rel_umax <= REL_TOL) else "FAIL"

    out = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": {
            "eoc_P1": ref_eoc,
            "u_max_T0.1": ref_umax,
            "source": ("EOC=P+1: DG design order for smooth solutions (LeVeque 2002, Ch.10); "
                       "u_max=exp(-pi^2*0.1) analytic sine-mode decay"),
        },
        "got": {
            "eoc_P1": got_eoc,
            "eoc_P1_all_pairs": res["eoc"]["P1"],
            "eoc_P2_all_pairs": res["eoc"]["P2"],
            "eoc_P3_all_pairs": res["eoc"]["P3"],
            "u_max_T0.1": got_umax,
            "u_max_all_runs": {k: v["u_max"] for k, v in res["runs"].items()},
        },
        "rel_error": {
            "eoc_P1": rel_eoc,
            "u_max_T0.1": rel_umax,
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "EOC (P1 case) and u_max(T=0.1)",
        },
        "repro_cmd": ("PYTHONPATH=. python3 benchmarks/DG-HEAT-1D-SIN-EOC/run.py "
                      "--P 1 2 3 --grids 16 32 64 128 --CFL 0.5 --T 0.1"),
        "artifacts": [
            "benchmarks/DG-HEAT-1D-SIN-EOC/case.json",
            "benchmarks/DG-HEAT-1D-SIN-EOC/run.py",
            "benchmarks/DG-HEAT-1D-SIN-EOC/results.json",
            "benchmarks/DG-HEAT-1D-SIN-EOC/verdict.json",
            "benchmarks/DG-HEAT-1D-SIN-EOC/fig1_solution.png",
            "benchmarks/DG-HEAT-1D-SIN-EOC/fig2_eoc.png",
        ],
        "notes": "",
    }
    with open(os.path.join(HERE, "verdict.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({"verdict": verdict, "rel_error": out["rel_error"],
                      "got": {"eoc_P1": got_eoc, "u_max": got_umax}}, indent=2))


if __name__ == "__main__":
    main()
