#!/usr/bin/env python3
"""Write verdict.json for DG-COSBELL-ROT-100-P3 (m30643).

All numbers are read programmatically from runs/results.json (the run
artifact) -- zero hand-copy.  The reference values are the self-anchored
exact solution (LeVeque 2002 Ch.19): u(T=1)=u(0) for rigid rotation with
omega=2*pi, so

  * disk-relative L1 error after one revolution  -> ref 0.0
  * peak retention (nodal max / exact max)       -> ref 1.0
  * global mass drift over one revolution        -> ref 0.0

For the two ref=0 quantities the ratio |got-ref|/|ref| is undefined; per the
pre-registered gates (benchmarks/solid_body_rotation_case_pool.py) the error
quantity itself is bounded: relative_l1_disk <= 0.05 (G1) and
mass_drift_rel <= 1e-12 (G2).  Peak retention (ref=1.0) uses the plain
relative error |got-1|/1 <= 0.05 (G3).

Usage:
  PYTHONPATH=. python3 benchmarks/DG-COSBELL-ROT-100-P3/write_verdict.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

RESULTS = HERE / "runs" / "results.json"
VERDICT = HERE / "verdict.json"

# Pre-registered gates (from benchmarks/solid_body_rotation_case_pool.py)
G1_L1 = 0.05      # disk-relative L1 error
G2_MASS = 1e-12   # global mass drift (relative)
G3_PEAK = 0.95    # peak retention


def main() -> int:
    if not RESULTS.exists():
        print(f"FATAL: {RESULTS} not found -- run the benchmark first")
        return 1
    d = json.loads(RESULTS.read_text())
    m = d["metrics"]

    # ---- reference values (self-anchored, verified) ----
    ref = {
        "disk_relative_l1_error": 0.0,
        "peak_retention": 1.0,
        "global_mass_drift": 0.0,
        "source": "LeVeque 2002 Ch.19 (self-anchored u(T=1)=u(0)); "
                  "DOI 10.1017/cbo9780511791253",
    }

    # ---- got values ----
    got = {
        "disk_relative_l1_error": m["relative_l1_disk"],
        "peak_retention": m["peak_retention"],
        "global_mass_drift": m["mass_drift_rel"],
        "disk_relative_l2_error": m["relative_l2_disk"],
        "global_relative_l1_error": m["relative_l1_global"],
        "disk_coverage_of_l1": m["coverage"],
        "projection_relative_l1_disk": m["projection_relative_l1_disk"],
        "steps": d["steps"],
        "dt": d["dt"],
        "dofs": d["dofs"],
        "wall_s": d["wall_s"],
    }

    # ---- relative errors ----
    # ref=0 quantities: |got-ref|/|ref| undefined; report the error itself.
    rel_error = {
        "disk_relative_l1_error": m["relative_l1_disk"],
        "peak_retention": abs(m["peak_retention"] - 1.0),
        "global_mass_drift": m["mass_drift_rel"],
        "note": "ref=0 quantities: |got-ref|/|ref| undefined; per the "
                "pre-registered gates the error quantity itself is bounded "
                "(L1 <= 0.05, mass <= 1e-12). Peak retention uses the plain "
                "relative error |got-1|/1.",
    }

    # ---- gates ----
    gates = {
        "G1_DECLARED (disk L1 < 5e-2)": m["relative_l1_disk"] < G1_L1,
        "G2_MASS (drift < 1e-12)": m["mass_drift_rel"] < G2_MASS,
        "G3_PEAK (retention > 0.95)": m["peak_retention"] > G3_PEAK,
        "coverage == 1.0 (disk masks whole L1 mass)": m["coverage"] == 1.0,
    }
    all_pass = all(gates.values())

    verdict = {
        "mission_id": 30643,
        "round": 1,
        "verdict": "PASS" if all_pass else "FAIL",
        "ref": ref,
        "got": got,
        "rel_error": rel_error,
        "tolerance": {
            "rel_tol": 0.05,
            "quantity": "disk-relative L1 error after one revolution",
            "mass_drift_gate": G2_MASS,
            "peak_gate": G3_PEAK,
            "source": "case.json tolerance block + pre-registered GATES in "
                      "benchmarks/solid_body_rotation_case_pool.py",
        },
        "gates": {k: bool(v) for k, v in gates.items()},
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-COSBELL-ROT-100-P3/run.py",
        "artifacts": [
            "benchmarks/DG-COSBELL-ROT-100-P3/case.json",
            "benchmarks/DG-COSBELL-ROT-100-P3/run.py",
            "benchmarks/DG-COSBELL-ROT-100-P3/make_figures.py",
            "benchmarks/DG-COSBELL-ROT-100-P3/write_verdict.py",
            "benchmarks/DG-COSBELL-ROT-100-P3/runs/results.json",
            "benchmarks/DG-COSBELL-ROT-100-P3/runs/fields.npz",
            "benchmarks/DG-COSBELL-ROT-100-P3/verdict.json",
        ],
        "notes": (
            "Self-anchored reference verified: omega=2*pi => period T=1, "
            "u(T)=u(0) identically; no third-party solver needed (design "
            "values confirmed as-is, no corrections). Gate metrics restricted "
            "to the disk r=0.45 about (0.5,0.5) (contains the bell trajectory "
            "annulus r in [0.10,0.40]) because the rigid-rotation velocity is "
            "discontinuous across the periodic seam; disk coverage of the "
            "analytic L1 mass = 1.000000 (auditable). "
            f"Declared run: {d['steps']} RK4 steps, dt={d['dt']:.6e}, "
            f"{d['dofs']} DOFs, {d['wall_s']} s wall on cluster node "
            f"{d.get('provenance', {}).get('host', 'n/a')} (submitted via "
            "compute gate, no pinned node). "
            f"All three declared gates "
            f"{'PASS' if all_pass else 'FAIL'}: "
            f"disk-relative L1 = {m['relative_l1_disk']:.3e} "
            f"{'<<' if m['relative_l1_disk'] < G1_L1 else '>='} {G1_L1}, "
            f"mass drift = {m['mass_drift_rel']:.2e} "
            f"{'<<' if m['mass_drift_rel'] < G2_MASS else '>='} {G2_MASS}, "
            f"peak retention = {m['peak_retention']:.6f} "
            f"{'>' if m['peak_retention'] > G3_PEAK else '<='} {G3_PEAK}."
        ),
    }

    VERDICT.write_text(json.dumps(verdict, indent=2))
    print(f"wrote {VERDICT}")
    print(f"verdict: {verdict['verdict']}")
    for name, passed in gates.items():
        print(f"  {name:48s} {'OK' if passed else 'FAIL'}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
