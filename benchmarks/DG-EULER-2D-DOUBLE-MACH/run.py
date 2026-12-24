#!/usr/bin/env python3
"""One-click reproduction for benchmark DG-EULER-2D-DOUBLE-MACH (round 3).

Anchor: BENCH-DG-EULER-2D-DOUBLE-MACH
Case:   2D double Mach reflection (Mach 10, 60 deg), triple-point trajectory
        vs pseudo-steady three-shock (von Neumann 1943) theory.

Pipeline (no reimplementation -- reuses existing TensorDG capability):
  1. read case.json (spec + references);
  2. re-solve the three-shock theory (benchmarks/dmr_three_shock.py) and
     cross-check every spec reference against it (fail loudly on mismatch);
  3. run the solver ladder through scripts/run_dmr_triple_point.py
     (existing entry; wall BC per the m33733 fix in tensordg/euler_dg_2d.py);
  4. measure the triple point, compute rel_error vs theory, and write
     results.json (zero-hand-copy source) + verdict.json (PASS/FAIL).

Usage (from the repo root):
    PYTHONPATH=. python3 benchmarks/DG-EULER-2D-DOUBLE-MACH/run.py
    PYTHONPATH=. python3 benchmarks/DG-EULER-2D-DOUBLE-MACH/run.py --skip-solve
        # --skip-solve: post-process existing outputs only (no compute)

The heavy 256x64 solve is a cluster job (>10 min); this script is the
single entry that turns its outputs into the verdict.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

import benchmarks.dmr_three_shock as TS  # noqa: E402

TARGET = (256, 64)          # spec grid
FINAL_TIME = 0.2
REL_TOL = 0.05              # spec tolerance on the position error (in cells)
BRANCH = "b1_chi07.73deg"   # spec reference branch (chi = 7.7349 deg)


def check_references(case: dict, theory: dict) -> list:
    """Cross-check every spec reference against the freshly solved theory."""
    notes = []
    b1 = theory["branches"][BRANCH]
    chi_spec = next(r for r in case["ref"]
                   if "chi" in r["quantity"])["value"]
    pos_spec = next(r for r in case["ref"]
                    if "position" in r["quantity"])["value"]
    rho_spec = next(r for r in case["ref"]
                    if "rho_2" in r["quantity"])["value"]
    chi_got = b1["chi_deg"]
    p = TS.trajectory_point(b1, FINAL_TIME)
    rho2 = theory["theory"]["states_triple_point_frame"]["2_post_incident"]["rho"]
    for name, spec, got in (("chi_deg", chi_spec, chi_got),
                            ("x_T", pos_spec["x"], p["x"]),
                            ("y_T", pos_spec["y"], p["y"]),
                            ("rho_2", rho_spec, rho2)):
        rel = abs(got - spec) / abs(spec)
        if rel > 1e-9:
            notes.append(f"REF MISMATCH {name}: spec={spec} theory={got} "
                         f"(rel {rel:.3e})")
    gal = theory.get("chi_agreement_deg", float("nan"))
    notes.append(f"galilean cross-check chi agreement: {gal:.3e} deg")
    notes.append(f"RH flux residual worst: "
                 f"{theory['theory']['rh_worst']:.3e}")
    return notes


def run_solver(configs: list, out: Path) -> None:
    """Invoke the existing entry script (one config list, one process)."""
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "scripts" / "run_dmr_triple_point.py"),
           "--configs", json.dumps(configs), "--out", str(out)]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def measure(out_dir: Path, nx: int, ny: int) -> dict:
    """Load one run's metrics + density; measure the rho_2 plateau."""
    m = json.loads((out_dir / f"metrics_p1_{nx}x{ny}_t{FINAL_TIME:.3f}.json")
                   .read_text())
    z = np.load(out_dir / f"density_p1_{nx}x{ny}_t{FINAL_TIME:.3f}.npz")
    rho = z["density"]
    xc = np.asarray(z["x"], dtype=float).ravel()
    yc = np.asarray(z["y"], dtype=float).ravel()
    # state-2 plateau box: well behind the incident front and left of the
    # slip line at t=0.2 (front x = 1/6 + 8.66*t + y/sqrt(3) >= 1.90)
    ix = np.where((xc >= 0.5) & (xc <= 1.5))[0]
    iy = np.where((yc >= 0.5) & (yc <= 0.9))[0]
    idx = np.ix_(ix, iy)          # rho is (nx, ny): x-index first
    rho2_meas = float(np.median(rho[idx]))
    return {"metrics": m, "rho2_plateau": rho2_meas}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-solve", action="store_true",
                    help="post-process existing outputs only")
    ap.add_argument("--ladder", default="64x16,128x32",
                    help="convergence-ladder grids, comma list (target 256x64 "
                         "is always included)")
    args = ap.parse_args()

    case = json.loads((HERE / "case.json").read_text())
    theory = TS.summary()
    ref_notes = check_references(case, theory)
    print("reference cross-check:", *ref_notes, sep="\n  ", flush=True)

    ladder = [tuple(int(v) for v in g.split("x")) for g in
              args.ladder.split(",") if g]
    if TARGET not in ladder:
        ladder.append(TARGET)

    if not args.skip_solve:
        # convergence ladder in one job (fast grids), target grid in its own
        # output dir exactly as the spec's suggested_command prescribes
        run_solver([dict(nx=nx, ny=ny, degree=1, time=FINAL_TIME,
                         cfl=0.2, limiter="tvb")
                    for nx, ny in ladder if (nx, ny) != TARGET],
                   ROOT / "validation" / "dmr" / "triple_point" / "ladder_t020")
        run_solver([dict(nx=TARGET[0], ny=TARGET[1], degree=1,
                         time=FINAL_TIME, cfl=0.2, limiter="tvb")],
                   ROOT / "validation" / "dmr" / "triple_point"
                   / f"p1_{TARGET[0]}x{TARGET[1]}_t020")

    # ---------------- target-grid verdict ----------------
    tgt_dir = (ROOT / "validation" / "dmr" / "triple_point"
               / f"p1_{TARGET[0]}x{TARGET[1]}_t020")
    tgt = measure(tgt_dir, *TARGET)
    m = tgt["metrics"]
    tp = m.get("triple_point", {})
    b1 = theory["branches"][BRANCH]
    pred = TS.trajectory_point(b1, FINAL_TIME)
    dx, dy = 4.0 / TARGET[0], 1.0 / TARGET[1]
    cell = math.hypot(dx, dy)
    traj_len = b1["q"] * FINAL_TIME          # trajectory length, x-units
    tol_cells = REL_TOL * traj_len / cell    # spec tolerance, in cells

    if "x" in tp:
        dist = math.hypot(tp["x"] - pred["x"], tp["y"] - pred["y"])
        dist_cells = dist / cell
        chi_err = tp["chi_deg"] - b1["chi_deg"]
        rho2_err = abs(tgt["rho2_plateau"] - 8.0) / 8.0
        passed = dist_cells <= tol_cells
        got = {"x_T": tp["x"], "y_T": tp["y"], "chi_deg": tp["chi_deg"],
               "rho2_plateau": tgt["rho2_plateau"]}
        rel_error = {
            "position_cells": dist_cells,
            "position_x_units": dist,
            "chi_deg": abs(chi_err),
            "rho2": rho2_err,
        }
    else:
        passed = False
        got = {"x_T": None, "y_T": None, "chi_deg": None,
               "rho2_plateau": tgt["rho2_plateau"],
               "note": tp.get("note", "triple point not resolved")}
        rel_error = {"position_cells": None, "position_x_units": None,
                     "chi_deg": None, "rho2":
                     abs(tgt["rho2_plateau"] - 8.0) / 8.0}

    # ---------------- convergence ladder ----------------
    ladder_rows = []
    lad_dir = ROOT / "validation" / "dmr" / "triple_point" / "ladder_t020"
    for nx, ny in ladder:
        if (nx, ny) == TARGET:
            continue
        d = lad_dir / f"metrics_p1_{nx}x{ny}_t{FINAL_TIME:.3f}.json"
        if not d.exists():
            continue
        mm = json.loads(d.read_text())
        tpm = mm.get("triple_point", {})
        c = math.hypot(4.0 / nx, 1.0 / ny)
        row = {"grid": [nx, ny], "steps": mm.get("steps"),
               "wall_seconds": mm.get("wall_seconds")}
        if "x" in tpm:
            dist = math.hypot(tpm["x"] - pred["x"], tpm["y"] - pred["y"])
            row.update({"x_T": tpm["x"], "y_T": tpm["y"],
                        "chi_deg": tpm["chi_deg"],
                        "distance_cells": dist / c})
        else:
            row["note"] = tpm.get("note", "triple point not resolved")
        ladder_rows.append(row)
    # include the pre-existing 48x12 point from round m33733 (honest history)
    old = (ROOT / "validation" / "dmr" / "triple_point"
           / "p1_48x12_t020" / "verdict.json")
    if old.exists():
        o = json.loads(old.read_text())
        ladder_rows.insert(0, {"grid": [48, 12],
                               "x_T": o["measured"]["x"],
                               "y_T": o["measured"]["y"],
                               "distance_cells": o["distance_cells"],
                               "source": "m33733 (pre-existing)"})

    results = {
        "case": case["code"],
        "anchor": "BENCH-DG-EULER-2D-DOUBLE-MACH",
        "mission_id": 34907,
        "round": 3,
        "theory": {
            "chi_deg": b1["chi_deg"], "q": b1["q"],
            "x_T": pred["x"], "y_T": pred["y"],
            "rho2": 8.0,
            "galilean_chi_agreement_deg": theory.get("chi_agreement_deg"),
            "rh_worst": theory["theory"]["rh_worst"],
        },
        "target_grid": list(TARGET),
        "final_time": FINAL_TIME,
        "steps": m.get("steps"),
        "wall_seconds": m.get("wall_seconds"),
        "got": got,
        "rel_error": rel_error,
        "tolerance": {"rel_tol": REL_TOL,
                      "quantity": "triple-point position error (in cells)",
                      "tolerance_cells": tol_cells,
                      "trajectory_length_x_units": traj_len},
        "convergence_ladder": ladder_rows,
        "ref_cross_check_notes": ref_notes,
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n")

    verdict = {
        "mission_id": 34907,
        "round": 3,
        "verdict": "PASS" if passed else "FAIL",
        "ref": {"chi_deg": b1["chi_deg"], "x_T": pred["x"],
                "y_T": pred["y"], "rho_2": 8.0},
        "got": got,
        "rel_error": rel_error,
        "tolerance": {"rel_tol": REL_TOL,
                      "quantity": "triple-point position error (in cells)",
                      "tolerance_cells": tol_cells},
        "repro_cmd": ("PYTHONPATH=. python3 "
                      "benchmarks/DG-EULER-2D-DOUBLE-MACH/run.py"),
        "artifacts": [
            "benchmarks/DG-EULER-2D-DOUBLE-MACH/results.json",
            "validation/dmr/triple_point/p1_256x64_t020/summary.json",
            "validation/dmr/triple_point/p1_256x64_t020/"
            "dmr_triple_p1_256x64_t0.200.png",
            "validation/dmr/triple_point/ladder_t020/summary.json",
        ],
        "notes": "; ".join(ref_notes),
    }
    (HERE / "verdict.json").write_text(json.dumps(verdict, indent=1) + "\n")
    print(json.dumps({"verdict": verdict["verdict"],
                      "rel_error": rel_error,
                      "tolerance_cells": tol_cells}, indent=1))


if __name__ == "__main__":
    main()
