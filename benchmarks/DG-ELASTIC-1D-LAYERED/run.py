#!/usr/bin/env python3
"""One-click reproduction for benchmark DG-ELASTIC-1D-LAYERED (mission 31617).

Runs the pre-registered driver (benchmarks.elastic_1d_layered) on the
machine-tabled case: a right-going Gaussian stress pulse in a two-layer rod
(Z2/Z1 = 4) measured after the interface interaction, plus a p/h convergence
ladder for the report.  Writes results.json, verdict.json and figures into
this directory.  Zero hand-copied numbers: every value in the outputs is
taken from the solver run.

Usage (from the repository root):

    PYTHONPATH=. python3 benchmarks/DG-ELASTIC-1D-LAYERED/run.py
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from benchmarks.elastic_1d_layered import (  # noqa: E402
    CASES,
    TOLERANCE,
    convergence_spec,
    make_figures,
    scattering_case,
)
import benchmarks.elastic_1d_layered as driver  # noqa: E402

MAIN_SPEC = CASES[0]  # key="contrast", Z2/Z1 = 4 (stiff, heavy)


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:                                   # pragma: no cover
        return "unknown"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-ladder", action="store_true",
                        help="skip the p/h convergence ladder (main case only)")
    parser.add_argument("--merge", action="store_true",
                        help="load the ladder from ladder.json (written by "
                             "ladder.py) instead of recomputing it")
    args = parser.parse_args(argv)

    case = json.loads((HERE / "case.json").read_text())
    p = case["params"]
    ncells, degree = int(p["ncells"]), int(p["degree"])
    torch.set_num_threads(1)

    t0 = time.time()
    res = scattering_case(MAIN_SPEC, ncells, degree)
    t_main = time.time() - t0

    if args.skip_ladder:
        ladder = []
    elif args.merge:
        ladder = json.loads((HERE / "ladder.json").read_text())
    else:
        ladder = convergence_spec()
    t_total = time.time() - t0

    # ------------------------------------------------------------------
    # ref vs got (rel_error = |got - ref| / |ref|; ref = 0 -> absolute gate)
    # ------------------------------------------------------------------
    ref_R = 0.6
    ref_T = 1.6
    got_R = res["r_numeric"]
    got_T = res["t_numeric"]
    got_l2 = res["field_rel_l2"]
    rel_R = abs(got_R - ref_R) / abs(ref_R)
    rel_T = abs(got_T - ref_T) / abs(ref_T)
    rel_l2 = got_l2  # ref is 0.0 (self-anchored exact profile)

    gates = {
        "R": rel_R <= TOLERANCE,
        "T": rel_T <= TOLERANCE,
        "field_L2": got_l2 <= TOLERANCE,
    }
    verdict = "PASS" if all(gates.values()) else "FAIL"

    results = {
        "schema": "tensordg-benchmark-results/1",
        "case_code": case["code"],
        "mission_id": 31617,
        "round": 1,
        "git_commit": git_commit(),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
        },
        "parameters": {
            "bc": p["bc"], "cfl": p["cfl"], "degree": degree,
            "ncells": ncells, "length": p["length"],
            "interface": p["interface"], "contrast": p["contrast"],
            "t_measure": p["t_measure"], "t_incident": p["t_incident"],
            "pulse_center": p["pulse_center"], "pulse_width": p["pulse_width"],
            "time_stepping": p["time_stepping"],
            "rho2": MAIN_SPEC["rho2"], "young2": MAIN_SPEC["young2"],
        },
        "materials": {
            "layer1": {"rho": 1.0, "young": 1.0, "c": 1.0, "Z": 1.0},
            "layer2": {"rho": MAIN_SPEC["rho2"], "young": MAIN_SPEC["young2"],
                       "c": res["c2"], "Z": res["z2"]},
            "impedance_ratio": res["impedance_ratio"],
        },
        "got": {
            "R": got_R, "T": got_T, "field_rel_l2": got_l2,
            "velocity_rel_l2": res["velocity_rel_l2"],
            "incident_peak": res["incident_peak"],
            "reflected_peak": res["reflected_peak"],
            "transmitted_peak": res["transmitted_peak"],
            "reflected_x": res["reflected_x"],
            "transmitted_x": res["transmitted_x"],
            "energy_rel_drift": res["energy_rel_drift"],
            "steps": res["steps"], "dt": res["dt"],
        },
        "ref": {"R": ref_R, "T": ref_T, "field_rel_l2": 0.0},
        "rel_error": {"R": rel_R, "T": rel_T, "field_L2_abs": rel_l2},
        "tolerance": {"rel_tol": TOLERANCE},
        "gates": gates,
        "verdict": verdict,
        "convergence": ladder,
        "timing": {"main_case_s": t_main, "total_s": t_total},
        "samples": res["samples"],
    }
    (HERE / "results.json").write_text(json.dumps(
        {k: v for k, v in results.items() if k != "samples"}, indent=2))
    import numpy as np
    s = res["samples"]
    np.savez_compressed(
        HERE / "profiles.npz",
        x=np.asarray(s["x"]), sigma_numeric=np.asarray(s["sigma_numeric"]),
        sigma_exact=np.asarray(s["sigma_exact"]),
        v_numeric=np.asarray(s["v_numeric"]), v_exact=np.asarray(s["v_exact"]))

    verdict_payload = {
        "mission_id": 31617,
        "round": 1,
        "verdict": verdict,
        "ref": {
            "R": ref_R, "T": ref_T, "field_rel_l2": 0.0,
            "source": "case.json ref block (Achenbach 1973 Ch.3 / Graff 1975; "
                      "self-anchored exact scattered profile); independently "
                      "re-verified by 4 paths before the run (see case.json "
                      "ref_verification_m31617)",
        },
        "got": {"R": got_R, "T": got_T, "field_rel_l2": got_l2},
        "rel_error": {"R": rel_R, "T": rel_T, "field_L2_abs": rel_l2},
        "tolerance": {"rel_tol": TOLERANCE,
                      "note": "rel_tol applied to R and T; field L2 (ref=0) "
                              "gated absolutely at the same 2% level"},
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-ELASTIC-1D-LAYERED/run.py",
        "artifacts": [
            "benchmarks/DG-ELASTIC-1D-LAYERED/case.json",
            "benchmarks/DG-ELASTIC-1D-LAYERED/results.json",
            "benchmarks/DG-ELASTIC-1D-LAYERED/profiles.npz",
            "benchmarks/DG-ELASTIC-1D-LAYERED/verdict.json",
        ],
        "notes": "",
    }

    # ------------------------------------------------------------------
    # figures (reuse the pre-registered driver's figure code)
    # ------------------------------------------------------------------
    fig = HERE / "elastic_1d_layered_profiles.png"
    make_figures([res], ladder, fig)
    verdict_payload["artifacts"] += [
        "benchmarks/DG-ELASTIC-1D-LAYERED/elastic_1d_layered_profiles.png",
        "benchmarks/DG-ELASTIC-1D-LAYERED/elastic_1d_layered_coefficients.png",
    ]

    if verdict == "PASS":
        verdict_payload["notes"] = (
            f"R={got_R:+.6f} vs 0.6 (rel {rel_R:.3%}), T={got_T:.6f} vs 1.6 "
            f"(rel {rel_T:.3%}), field L2 {got_l2:.3%} vs exact scattered "
            f"profile; all <= 2%. Energy drift {res['energy_rel_drift']:.2e}. "
            f"Convergence ladder: "
            + "; ".join(
                f"{r['axis']} p{r['degree']}xN{r['ncells']}: "
                f"L2={r['field_rel_l2']:.2e}, dR={r['rel_error_R']:.2e}, "
                f"dT={r['rel_error_T']:.2e}" for r in ladder)
            if ladder else "ladder skipped")
    else:
        failed = [k for k, ok in gates.items() if not ok]
        verdict_payload["notes"] = (
            f"FAIL: gates not met for {failed}. R={got_R:+.6f} (rel "
            f"{rel_R:.3%}), T={got_T:.6f} (rel {rel_T:.3%}), field L2 "
            f"{got_l2:.3%}.")

    (HERE / "verdict.json").write_text(json.dumps(verdict_payload, indent=2))
    print(f"[DG-ELASTIC-1D-LAYERED] verdict={verdict}  "
          f"R={got_R:+.6f} (rel {rel_R:.3%})  T={got_T:.6f} (rel {rel_T:.3%})  "
          f"fieldL2={got_l2:.3%}  [{t_total:.1f}s]")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
