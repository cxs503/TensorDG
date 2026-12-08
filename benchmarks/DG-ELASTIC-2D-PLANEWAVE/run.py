#!/usr/bin/env python3
"""One-click reproduction of benchmark DG-ELASTIC-2D-PLANEWAVE (m30343, round 1).

Runs the 2-D P-SV velocity--stress DG solver (``tensordg.elastic_2d``) on the
exact plane-wave initial data of ``case.json`` and measures, with zero
hand-copying:

* G1 -- relative L2 error vs the exact plane wave (all 5 fields) at T=0.02,
  for modes P/S x degrees 1/2/3 x cells 8/16/32/64 (ny=1, CFL=0.1, periodic);
* G2 -- observed order of accuracy (EOC) on the finest pair (32 -> 64) at
  degree 3, for both modes (design order p+1 = 4);
* G3 -- relative elastic-energy drift over T=0.08 (P wave, 32x1 cells,
  degree 2, periodic box; the conservative system must conserve energy).

Writes ``runs/results.json`` (every number) and ``verdict.json``.

Run from the repo root:  PYTHONPATH=. python3 benchmarks/DG-ELASTIC-2D-PLANEWAVE/run.py
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path

import torch

from tensordg.elastic_2d import (ElasticMedium, plane_wave, relative_l2_error,
                                 solve_elastic_2d)

HERE = Path(__file__).resolve().parent
CASE = json.loads((HERE / "case.json").read_text())
P = CASE["params"]
TOL = float(CASE["tolerance"]["rel_tol"])


def run_ladder(medium: ElasticMedium) -> dict:
    """Relative L2 error vs the exact plane wave at T=0.02 for every run."""
    k = float(P["wavenumber_k"])
    t_end = float(P["final_time"])
    rows = {}
    for mode in P["mode"]:
        exact = plane_wave(mode, k, 0.0, 1.0, medium)
        for degree in P["degree"]:
            errs, steps, dts = [], [], []
            for n in P["cells"]:
                res = solve_elastic_2d(lambda x, y: exact(x, y, 0.0), nx=n,
                                       ny=int(P["ny"]), degree=degree,
                                       final_time=t_end, cfl=float(P["cfl"]),
                                       medium=medium)
                x, y = res.quadrature_grid()
                errs.append(float(relative_l2_error(
                    res.fields(), exact(x, y, t_end), res.ops["weights"])))
                steps.append(int(res.times[1]))
                dts.append(float(res.times[0]))
            eoc = [None] + [math.log(errs[i - 1] / errs[i]) / math.log(2.0)
                             for i in range(1, len(errs))]
            rows[f"{mode}_p{degree}"] = {
                "cells": list(P["cells"]), "rel_l2": errs, "eoc": eoc,
                "steps": steps, "dt": dts,
            }
    return rows


def run_energy(medium: ElasticMedium) -> dict:
    """Elastic-energy drift over T=0.08 (P wave, 32x1, p=2, periodic)."""
    k = float(P["wavenumber_k"])
    t_end = 0.08
    exact = plane_wave("P", k, 0.0, 1.0, medium)
    snaps = (0.0, 0.02, 0.04, 0.06, 0.08)
    res = solve_elastic_2d(lambda x, y: exact(x, y, 0.0), nx=32, ny=1,
                          degree=2, final_time=t_end, cfl=float(P["cfl"]),
                          medium=medium, snapshot_times=snaps)
    energies = {t: float(res.energy(res.snapshots[t])) for t in snaps}
    e0 = energies[0.0]
    return {
        "config": {"mode": "P", "cells": 32, "ny": 1, "degree": 2,
                   "cfl": float(P["cfl"]), "t_end": t_end},
        "times": list(snaps),
        "energy": [energies[t] for t in snaps],
        "ratio_to_initial": [energies[t] / e0 for t in snaps],
        "drift_T008": energies[t_end] / e0 - 1.0,
        "steps": int(res.times[1]), "dt": float(res.times[0]),
    }


def main() -> None:
    t_start = time.time()
    medium = ElasticMedium(rho=float(P["rho"]), lam=float(P["lam"]),
                           mu=float(P["mu"]))
    ladder = run_ladder(medium)
    energy = run_energy(medium)

    # ---- gates (pre-declared in case.json) --------------------------------
    all_errs = [e for row in ladder.values() for e in row["rel_l2"]]
    g1_got = max(all_errs)
    g1_pass = g1_got <= TOL

    eoc_p3 = {mode: ladder[f"{mode}_p3"]["eoc"][-1]   # finest pair 32 -> 64
              for mode in P["mode"]}
    g2_pass = all(v is not None and abs(v - 4.0) / 4.0 <= TOL
                  for v in eoc_p3.values())

    g3_got = abs(energy["drift_T008"])
    g3_pass = g3_got <= TOL

    verdict = "PASS" if (g1_pass and g2_pass and g3_pass) else "FAIL"

    commit = None
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
            cwd=HERE.parents[1]).strip()
    except Exception:
        pass

    results = {
        "case": CASE["code"],
        "mission_id": 30343,
        "round": 1,
        "commit": commit,
        "medium": {"rho": medium.rho, "lam": medium.lam, "mu": medium.mu,
                   "cp": medium.cp, "cs": medium.cs,
                   "zp": medium.zp, "zs": medium.zs},
        "params": P,
        "ladder": ladder,
        "energy": energy,
        "gates": {
            "G1_max_rel_l2_at_T002": {"got": g1_got, "gate": TOL,
                                      "pass": g1_pass},
            "G2_eoc_finest_pair_p3": {"got": eoc_p3, "ref": 4.0,
                                      "rel_error": {m: abs(v - 4.0) / 4.0
                                                    for m, v in eoc_p3.items()},
                                      "gate": TOL, "pass": g2_pass},
            "G3_energy_drift_T008": {"got": energy["drift_T008"],
                                     "abs_got": g3_got, "gate": TOL,
                                     "pass": g3_pass},
        },
        "verdict": verdict,
        "wall_s": time.time() - t_start,
    }
    runs = HERE / "runs"
    runs.mkdir(exist_ok=True)
    (runs / "results.json").write_text(json.dumps(results, indent=2,
                                                  sort_keys=True))

    verdict_doc = {
        "mission_id": 30343,
        "round": 1,
        "verdict": verdict,
        "ref": {
            "rel_l2_error_T002": 0.0,
            "eoc_finest_pair_p3": 4.0,
            "energy_drift_T008": 0.0,
            "source": "case.json ref block (self-anchored exact plane wave; "
                      "Cockburn & Shu 1998 design order; conservative-system "
                      "energy conservation)",
        },
        "got": {
            "rel_l2_error_T002_max": g1_got,
            "rel_l2_error_T002": {key: row["rel_l2"]
                                  for key, row in ladder.items()},
            "eoc_finest_pair_p3": eoc_p3,
            "eoc_all": {key: row["eoc"] for key, row in ladder.items()},
            "energy_drift_T008": energy["drift_T008"],
            "energy_ratio_to_initial": energy["ratio_to_initial"],
        },
        "rel_error": {
            "rel_l2_error_T002": "ref=0: |got-ref|/|ref| undefined; absolute "
                                 "gate got <= 0.03 applied (see notes)",
            "eoc_finest_pair_p3": {m: abs(v - 4.0) / 4.0
                                   for m, v in eoc_p3.items()},
            "energy_drift_T008": "ref=0: absolute gate |got| <= 0.03 applied",
        },
        "tolerance": CASE["tolerance"],
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-ELASTIC-2D-PLANEWAVE/run.py",
        "artifacts": [
            "benchmarks/DG-ELASTIC-2D-PLANEWAVE/case.json",
            "benchmarks/DG-ELASTIC-2D-PLANEWAVE/run.py",
            "benchmarks/DG-ELASTIC-2D-PLANEWAVE/runs/results.json",
            "benchmarks/DG-ELASTIC-2D-PLANEWAVE/verdict.json",
        ],
        "notes": "",
    }
    (HERE / "verdict.json").write_text(json.dumps(verdict_doc, indent=2))
    print(json.dumps(results["gates"], indent=2))
    print("verdict:", verdict, f"({results['wall_s']:.1f} s wall)")


if __name__ == "__main__":
    main()
