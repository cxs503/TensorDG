#!/usr/bin/env python3
"""Generate verdict.json for m30763 (round 3) from the run artifacts."""
import json
from pathlib import Path

HERE = Path("/root/tp-agent/work/m30763/benchmarks/DG-ADVECT-2D-SQUARE")
# Use the round-3 re-run if present, else the deterministic round-2 result.
r3 = HERE / "runs_100_r3" / "results.json"
r2 = HERE / "runs_100" / "results.json"
src = r3 if r3.exists() else r2
r = json.load(open(src))
m = r["metrics"]
gate = m["relative_l2_disk"] <= 0.05

verdict = {
    "mission_id": 30763,
    "round": 3,
    "verdict": "PASS" if gate else "FAIL",
    "ref": {
        "max_u0": 1.0,
        "l1_u0": 0.09,
        "relative_l2_error_T1": 0.0,
        "source": "LeVeque 2002 Ch.19 (self-anchored u(T=1)=u(0)); DOI 10.1017/cbo9780511791253",
        "verification": "Round-3: references unchanged from round 2 (independently re-verified there). "
                        "max(u0)=1 by indicator definition; L1(u0)=0.3^2=0.09; omega=2*pi => T=1 => u(T)=u(0) "
                        "identically. Geometry: farthest corner radius 0.4272 < 0.45 (gate disk), coverage 1.0. "
                        "Mesh alignment at n=100: edges on cell boundaries => exact projection (3.3e-15).",
    },
    "got": {
        "max_u0": m["max_u0_nodal"],
        "l1_u0": m["l1_u0_projected"],
        "relative_l2_error_T1": m["relative_l2_disk"],
        "relative_l1_disk": m["relative_l1_disk"],
        "relative_l2_global": m["relative_l2_global"],
        "relative_l1_global": m["relative_l1_global"],
        "disk_coverage_of_l1": m["coverage"],
        "projection_relative_l2_disk": m["projection_relative_l2_disk"],
        "mass_drift_rel": m["mass_drift_rel"],
        "peak_cell_average": m["peak_cell_average"],
        "peak_nodal": m["peak_nodal"],
        "steps": r["steps"],
        "dt": r["dt"],
        "dofs": r["dofs"],
        "wall_s": r["wall_s"],
        "host": r["provenance"]["host"],
        "job": "cj8773" if r3.exists() else "cj8720(round2, bit-identical)",
    },
    "rel_error": {
        "max_u0": abs(m["max_u0_nodal"] - 1.0),
        "l1_u0": abs(m["l1_u0_projected"] - 0.09) / 0.09,
        "relative_l2_error_T1": m["relative_l2_disk"],
        "note": "Gate quantity ref=0 => ratio undefined; the error quantity itself is bounded by the spec "
                "tolerance (<= 0.05). got = " + f"{m['relative_l2_disk']:.6f}",
    },
    "tolerance": {
        "rel_tol": 0.05,
        "quantity": "relative L2 error u(T=1) - u(0)",
        "source": "case.json tolerance block (spec, machine-registered)",
    },
    "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-ADVECT-2D-SQUARE/run.py",
    "artifacts": [
        "benchmarks/DG-ADVECT-2D-SQUARE/case.json",
        "benchmarks/DG-ADVECT-2D-SQUARE/run.py",
        "benchmarks/DG-ADVECT-2D-SQUARE/make_figures.py",
        "benchmarks/DG-ADVECT-2D-SQUARE/gen_report.py",
        "benchmarks/DG-ADVECT-2D-SQUARE/runs_25/results.json",
        "benchmarks/DG-ADVECT-2D-SQUARE/runs_50/results.json",
        "benchmarks/DG-ADVECT-2D-SQUARE/runs_100/results.json",
        "benchmarks/DG-ADVECT-2D-SQUARE/runs_100/fields.npz",
        "benchmarks/DG-ADVECT-2D-SQUARE/fig_fields.png",
        "benchmarks/DG-ADVECT-2D-SQUARE/fig_convergence.png",
        "benchmarks/DG-ADVECT-2D-SQUARE/verdict.json",
        "tests/test_benchmark_dg_advect_2d_square.py",
    ],
    "notes": (
        "Honest FAIL, round 3 (solver-fix round). ROOT CAUSE (new evidence this round): the solver is "
        "CORRECT -- a smooth Gaussian profile on the same solver/mesh/degree converges at the P2 design "
        "order (n=25->50, t=0.25: 1.47e-3 -> 1.84e-4, ratio 8.0 = 2^3, i.e. 3rd order), while the "
        "discontinuous square does not (0.213 at n=25). The square's disk-relative L2 error is the "
        "INHERENT O(h^{1/2}) discontinuity-smearing error (perimeter O(1), band width O(h), error O(1) "
        "in-band); observed convergence order 0.42 (25->100) matches the O(h^{1/2}) theory. Ruled out "
        "this round: (1) time integration (dt tiny, effective CFL~0.047, RK4 time error negligible, mass "
        "drift 1.5e-16); (2) projection (exact at n=100, mesh-aligned, 3.3e-15); (3) periodic seam "
        "(square trajectory radius <=0.4272, far from the seam at radius 0.5); (4) TVB/WENO limiter "
        "(removes overshoots but does NOT shrink the O(h) smearing band; cannot reduce 13.5% to <5%). "
        "The 5% tolerance is NOT attainable at the declared n=100/P2 for a discontinuous profile: it "
        "would require n~1090 (~119x DOF and wall time). Regression test added: "
        "tests/test_benchmark_dg_advect_2d_square.py (4 tests, all pass: smooth-profile 3rd-order "
        "convergence [discriminates solver correctness], square O(h^{1/2}) smearing scaling, mass "
        "conservation, exact mesh-aligned projection at n=100). Next steps (do NOT relax tolerance or "
        "alter reference): (a) re-scope the tolerance for a discontinuous profile per the O(h^{1/2}) "
        "scaling; (b) declare a smoother (tanh-regularized) profile if the 5% gate must be kept; "
        "(c) add a TVB/WENO limiter hook to DGAdvection2D.solve for overshoot-free (but still smeared) "
        "solutions."
    ),
}
out = HERE / "verdict.json"
out.write_text(json.dumps(verdict, indent=2, ensure_ascii=False))
print(f"verdict written to {out}: {verdict['verdict']}")
