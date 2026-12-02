#!/usr/bin/env python3
"""Write verdict.json for DG-SOLID-ROT-COSBELL-100-P2 (m29434, round 1).

Criteria are the pre-declared ones from case.json / the pre-registered driver
GATES (fixed before the declared-mesh run):
  Q1 disk-relative L1 error after one revolution:
       ref = 0.0 (self-anchored u(T=1)=u(0)); the ratio |got-ref|/|ref| is
       undefined for ref=0, so per the pre-registered gate G1_DECLARED the
       error quantity itself must satisfy relative_l1_disk <= 0.05.
  Q2 peak retention (nodal max / exact max):
       ref = 1.0; rel_error = |got-1|/1 <= 0.05  (gate G3_PEAK: > 0.95).
  Q3 global mass drift over one revolution:
       ref = 0.0; per the pre-registered gate G2_MASS the quantity itself
       must satisfy mass_drift_rel <= 1e-12 (float64 machine-precision line).

All numbers are read from the run artifact (zero hand-copy).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REL_TOL = 0.05
MASS_GATE = 1e-12


def main() -> None:
    res = json.loads((HERE / "runs" / "n100p2" / "results.json").read_text())
    m = res["metrics"]

    q1_got = m["relative_l1_disk"]
    q1_pass = q1_got <= REL_TOL
    q2_got = m["peak_retention"]
    q2_rel = abs(q2_got - 1.0) / 1.0
    q2_pass = q2_rel <= REL_TOL
    q3_got = m["mass_drift_rel"]
    q3_pass = q3_got <= MASS_GATE

    verdict = "PASS" if (q1_pass and q2_pass and q3_pass) else "FAIL"

    # observed convergence orders (informational, from the ladder)
    def ladder(degree: int) -> list[tuple[int, float]]:
        pts: dict[int, float] = {}
        stored = REPO / "validation/solid_body_rotation_2d/results.json"
        if stored.exists():
            for r in json.loads(stored.read_text())["runs"]:
                if r["degree"] == degree:
                    pts[r["ncells"]] = r["metrics"]["relative_l1_disk"]
        for sub in ("n50p2", "n100p2"):
            p = HERE / "runs" / sub / "results.json"
            if p.exists():
                d = json.loads(p.read_text())
                if d["degree"] == degree:
                    pts[d["ncells"]] = d["metrics"]["relative_l1_disk"]
        return sorted(pts.items())

    orders = {}
    for deg in (1, 2):
        pts = ladder(deg)
        if len(pts) >= 2:
            (n0, e0), (n1, e1) = pts[0], pts[-1]
            orders[f"p{deg}_pair_{n0}_to_{n1}"] = math.log(e0 / e1) / math.log(n1 / n0)

    verdict_doc = {
        "mission_id": 29434,
        "round": 1,
        "verdict": verdict,
        "ref": {
            "disk_relative_l1_error": 0.0,
            "peak_retention": 1.0,
            "global_mass_drift": 0.0,
            "source": "LeVeque 2002 Ch.19 (self-anchored u(T=1)=u(0)); "
                      "DOI 10.1017/cbo9780511791253",
        },
        "got": {
            "disk_relative_l1_error": q1_got,
            "peak_retention": q2_got,
            "global_mass_drift": q3_got,
            "disk_relative_l2_error": m["relative_l2_disk"],
            "global_relative_l1_error": m["relative_l1_global"],
            "disk_coverage_of_l1": m["coverage"],
            "projection_relative_l1_disk": m["projection_relative_l1_disk"],
            "steps": res["steps"],
            "dt": res["dt"],
            "dofs": res["dofs"],
            "wall_s": res["wall_s"],
        },
        "rel_error": {
            "disk_relative_l1_error": q1_got,
            "peak_retention": q2_rel,
            "global_mass_drift": q3_got,
            "note": "ref=0 quantities: |got-ref|/|ref| undefined; per the "
                    "pre-registered gates the error quantity itself is "
                    "bounded (L1 <= 0.05, mass <= 1e-12). Peak retention "
                    "uses the plain relative error |got-1|/1.",
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "disk-relative L1 error after one revolution",
            "mass_drift_gate": MASS_GATE,
            "source": "case.json tolerance block + pre-registered GATES in "
                      "benchmarks/solid_body_rotation_case_pool.py (fixed "
                      "before the declared-mesh run)",
        },
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-SOLID-ROT-COSBELL-100-P2/run.py",
        "artifacts": [
            "benchmarks/DG-SOLID-ROT-COSBELL-100-P2/case.json",
            "benchmarks/DG-SOLID-ROT-COSBELL-100-P2/run.py",
            "benchmarks/DG-SOLID-ROT-COSBELL-100-P2/runs/n100p2/results.json",
            "benchmarks/DG-SOLID-ROT-COSBELL-100-P2/runs/n100p2/fields.npz",
            "benchmarks/DG-SOLID-ROT-COSBELL-100-P2/runs/n50p2/results.json",
            "benchmarks/DG-SOLID-ROT-COSBELL-100-P2/verdict.json",
        ],
        "observed_orders": orders,
        "notes": (
            "Self-anchored reference verified: omega=2*pi => period T=1, "
            "u(T)=u(0) identically; no third-party solver needed. "
            "Gate metrics restricted to disk r=0.45 about (0.5,0.5) "
            "(contains the bell trajectory annulus r in [0.10,0.40]) "
            "because the rigid-rotation velocity is discontinuous "
            "across the periodic seam; disk coverage of the analytic "
            "L1 mass = {cov:.6f} (auditable). Code path validated "
            "bit-identical to the pre-registered driver "
            "benchmarks/solid_body_rotation_case_pool.py via run.py "
            "--selftest (25:2, same machine). Declared run: {steps} RK4 "
            "steps, dt={dt:.6e}, {dofs} DOFs, {wall:.1f} s wall on the "
            "cluster node. Design values of the case spec confirmed as-is "
            "(no corrections).".format(
                cov=m["coverage"], steps=res["steps"], dt=res["dt"],
                dofs=res["dofs"], wall=res["wall_s"])),
    }
    (HERE / "verdict.json").write_text(json.dumps(verdict_doc, indent=2))
    print("verdict:", verdict)
    print(json.dumps({k: verdict_doc[k] for k in ("got", "rel_error")}, indent=2))


if __name__ == "__main__":
    main()
