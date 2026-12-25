#!/usr/bin/env python3
"""DG-SMOOTH-BUMP-ROT-64-P3 -- verdict writer (zero hand-copying).

Reads runs/results.json (declared 64x64 P3 run) and writes verdict.json.
Gate: rel_tol = 3% on (a) disk-relative L1 error (ref=0, self-anchored: the
error quantity itself must be <= 3%), (b) peak retention (ref=1.0),
(c) global mass vs closed form pi*R^2/3 (ref=0.02356194490192345).
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MISSION_ID = 35232
ROUND = 1
GATE = 0.03
MASS_REF = 0.02356194490192345  # pi * 0.15^2 / 3, closed form


def main() -> None:
    rec = json.loads((HERE / "runs" / "results.json").read_text())
    m = rec["metrics"]

    l1 = m["relative_l1_disk"]
    peak = m["peak_retention"]
    mass_err = m["mass_initial_rel_error"]

    g1 = l1 <= GATE
    g2 = abs(peak - 1.0) / 1.0 <= GATE
    g3 = mass_err <= GATE
    verdict = "PASS" if (g1 and g2 and g3) else "FAIL"

    v = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": {
            "disk_relative_l1_error": 0.0,
            "peak_retention": 1.0,
            "global_mass": MASS_REF,
            "source": ("LeVeque 2002 Ch.19 (self-anchored u(T=1)=u(0), "
                        "omega=2*pi, T=1); DOI 10.1017/cbo9780511791253; "
                        "mass closed form pi*R^2/3, R=0.15"),
        },
        "got": {
            "disk_relative_l1_error": l1,
            "peak_retention": peak,
            "global_mass": m["mass_initial"],
            "disk_relative_l2_error": m["relative_l2_disk"],
            "global_relative_l1_error": m["relative_l1_global"],
            "disk_coverage_of_l1": m["coverage"],
            "projection_relative_l1_disk": m["projection_relative_l1_disk"],
            "mass_drift_rel": m["mass_drift_rel"],
            "steps": rec["steps"],
            "dt": rec["dt"],
            "dofs": rec["dofs"],
            "wall_s": rec["wall_s"],
        },
        "rel_error": {
            "disk_relative_l1_error": l1,
            "peak_retention": abs(peak - 1.0),
            "global_mass": mass_err,
            "note": ("ref=0 quantity (disk L1): |got-ref|/|ref| undefined; the "
                     "error quantity itself is bounded by the declared 3% gate. "
                     "Peak retention and mass use plain |got-ref|/|ref|."),
        },
        "tolerance": {
            "rel_tol": GATE,
            "quantity": "disk-relative L1 error after one revolution",
            "applied_to": ["disk_relative_l1_error", "peak_retention",
                           "global_mass"],
            "source": "case.json tolerance block (declared 3% gate)",
        },
        "gates": {
            "G1 disk L1 <= 0.03": g1,
            "G2 peak retention rel err <= 0.03": g2,
            "G3 mass rel err <= 0.03": g3,
            "mass_drift_rel < 1e-12 (conservation sanity)":
                m["mass_drift_rel"] < 1e-12,
        },
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-SMOOTH-BUMP-ROT-64-P3/run.py",
        "artifacts": [
            "benchmarks/DG-SMOOTH-BUMP-ROT-64-P3/case.json",
            "benchmarks/DG-SMOOTH-BUMP-ROT-64-P3/run.py",
            "benchmarks/DG-SMOOTH-BUMP-ROT-64-P3/make_figures.py",
            "benchmarks/DG-SMOOTH-BUMP-ROT-64-P3/write_verdict.py",
            "benchmarks/DG-SMOOTH-BUMP-ROT-64-P3/runs/results.json",
            "benchmarks/DG-SMOOTH-BUMP-ROT-64-P3/runs/fields.npz",
            "benchmarks/DG-SMOOTH-BUMP-ROT-64-P3/runs/ladder16/results.json",
            "benchmarks/DG-SMOOTH-BUMP-ROT-64-P3/runs/ladder32/results.json",
            "benchmarks/DG-SMOOTH-BUMP-ROT-64-P3/runs/p2_64/results.json",
            "benchmarks/DG-SMOOTH-BUMP-ROT-64-P3/fig_fields.png",
            "benchmarks/DG-SMOOTH-BUMP-ROT-64-P3/fig_convergence.png",
            "benchmarks/DG-SMOOTH-BUMP-ROT-64-P3/verdict.json",
        ],
        "notes": "",
    }
    (HERE / "verdict.json").write_text(json.dumps(v, indent=2))
    print(f"verdict={verdict}  L1={l1:.6e}  peak={peak:.9f}  "
          f"mass_err={mass_err:.3e}")


if __name__ == "__main__":
    main()
