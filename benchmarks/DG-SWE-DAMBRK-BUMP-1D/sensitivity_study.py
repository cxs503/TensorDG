#!/usr/bin/env python3
"""Sensitivity study for DG-SWE-DAMBRK-BUMP-1D.

The gated metric (mass conservation) must not depend on the numerical
parameters that the case does not fix.  This script varies, at the case
configuration (N = 200, P2, cfl = 0.12, HLL, minmod):

  * the CFL number        (0.06, 0.12, 0.24),
  * the polynomial degree (P1, P2),
  * the limiter           (minmod, none),
  * the flux              (HLL, Lax-Friedrichs),

and reports the relative mass error and the well-balanced drift of each
variant.  A conservative scheme must stay at the round-off level for all of
them.

Usage:
    PYTHONPATH=. python benchmarks/DG-SWE-DAMBRK-BUMP-1D/sensitivity_study.py \
        --out benchmarks/DG-SWE-DAMBRK-BUMP-1D/sensitivity.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "dambreak_bump_run", os.path.join(_HERE, "run.py"))
_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_run)

MASS_REF = 0.505


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ncells", type=int, default=200)
    ap.add_argument("--final-time", type=float, default=0.1)
    ap.add_argument("--out", default=os.path.join(_HERE, "sensitivity.json"))
    args = ap.parse_args()
    torch.set_num_threads(4)

    variants = [
        {"name": "case (cfl 0.12, P2, HLL, minmod)", "cfl": 0.12, "degree": 2,
         "flux_kind": "hll", "limiter": "minmod"},
        {"name": "cfl 0.06", "cfl": 0.06, "degree": 2,
         "flux_kind": "hll", "limiter": "minmod"},
        {"name": "cfl 0.24", "cfl": 0.24, "degree": 2,
         "flux_kind": "hll", "limiter": "minmod"},
        {"name": "P1", "cfl": 0.12, "degree": 1,
         "flux_kind": "hll", "limiter": "minmod"},
        {"name": "no limiter", "cfl": 0.12, "degree": 2,
         "flux_kind": "hll", "limiter": "none"},
        {"name": "Lax-Friedrichs flux", "cfl": 0.12, "degree": 2,
         "flux_kind": "lf", "limiter": "minmod"},
    ]

    rows = []
    for v in variants:
        t0 = time.time()
        db = _run.run_dam_break(args.ncells, v["degree"], args.final_time,
                                v["cfl"], v["flux_kind"], v["limiter"],
                                _run.DOMAIN)
        lake = _run.run_lake_at_rest(args.ncells, v["degree"], args.final_time,
                                     v["cfl"], v["flux_kind"], v["limiter"],
                                     _run.DOMAIN, use_limiter=False)
        row = {
            "variant": v["name"], "cfl": v["cfl"], "degree": v["degree"],
            "flux_kind": v["flux_kind"], "limiter": v["limiter"],
            "mass": db["mass"],
            "mass_err_rel": abs(db["mass"] - MASS_REF) / MASS_REF,
            "mass_trapezoid_err_rel":
                abs(db["mass_trapezoid"] - MASS_REF) / MASS_REF,
            "lake_at_rest_drift": lake["drift"],
            "steps": db["meta"].get("steps"),
            "wall_time_s": round(time.time() - t0, 1),
        }
        rows.append(row)
        print(f"{v['name']:36s} mass_err={row['mass_err_rel']:.3e} "
              f"(trapezoid {row['mass_trapezoid_err_rel']:.3e}) "
              f"wb_drift={row['lake_at_rest_drift']:.3e} "
              f"[{row['wall_time_s']} s]", flush=True)

    out = {"mission_id": 31190, "ncells": args.ncells,
           "final_time": args.final_time, "reference_mass": MASS_REF,
           "tolerance_rel": 0.01, "rows": rows}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
