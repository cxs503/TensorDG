#!/usr/bin/env python3
"""Resolution study for DG-SWE-DAMBRK-BUMP-1D.

Runs the dam-break case on a ladder of meshes with the *fixed* initial
condition (exact L2 projection of the discontinuous depth) and reports, for
each mesh,

  * ``mass_err_rel``       the error of the mass read from the conserved
                           modal mean, ``sum_i c0^h_i dx`` (the gated metric),
  * ``mass_trapezoid_err_rel``  the same mass read with the round-1
                           post-processing (trapezoid over the cell centres),
                           kept to document the O(dx) bias of that metric.

The round-1 values (measured with the trapezoid metric on the aliased
initial condition) are kept in the output file as ``round1`` so that the
figure can show both.

Usage:
    PYTHONPATH=. python benchmarks/DG-SWE-DAMBRK-BUMP-1D/convergence_study.py \
        --ncells 50 100 200 400 --out benchmarks/DG-SWE-DAMBRK-BUMP-1D/convergence.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "dambreak_bump_run", os.path.join(os.path.dirname(os.path.abspath(__file__)), "run.py"))
_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_run)

CFL = _run.CFL
DEGREE = _run.DEGREE
DOMAIN = _run.DOMAIN
FINAL_TIME = _run.FINAL_TIME
FLUX_KIND = _run.FLUX_KIND
LIMITER = _run.LIMITER
run_dam_break = _run.run_dam_break

#: Round-1 measurements (m31167/m31131): the mass was read with a trapezoid
#: rule over the cell centres and the initial state was the nodal
#: interpolant of the step, so the reported error was dominated by two O(dx)
#: post-processing/initialisation defects rather than by the scheme.
ROUND1 = [
    {"ncells": 50, "mass_err_rel": 0.0336490934642407},
    {"ncells": 100, "mass_err_rel": 0.01386146889273811},
    {"ncells": 200, "mass_err_rel": 0.006930693068196604},
    {"ncells": 400, "mass_err_rel": 0.0027227722798256744},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ncells", type=int, nargs="+", default=[50, 100, 200, 400])
    ap.add_argument("--degree", type=int, default=DEGREE)
    ap.add_argument("--final-time", type=float, default=FINAL_TIME)
    ap.add_argument("--cfl", type=float, default=CFL)
    ap.add_argument("--flux-kind", default=FLUX_KIND)
    ap.add_argument("--limiter", default=LIMITER)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "convergence.json"))
    args = ap.parse_args()

    torch.set_num_threads(4)
    rows = []
    for ncells in args.ncells:
        t0 = time.time()
        db = run_dam_break(ncells, args.degree, args.final_time, args.cfl,
                           args.flux_kind, args.limiter, DOMAIN)
        dx = (DOMAIN[1] - DOMAIN[0]) / ncells
        mass = db["mass"]
        mass_ref = 0.505
        row = {
            "ncells": ncells,
            "dx": dx,
            "mass": mass,
            "mass_err_rel": abs(mass - mass_ref) / mass_ref,
            "mass_trapezoid": db["mass_trapezoid"],
            "mass_trapezoid_err_rel": abs(db["mass_trapezoid"] - mass_ref) / mass_ref,
            "steps": db["meta"].get("steps"),
            "dt_last": db["meta"].get("dt"),
            "wall_time_s": round(time.time() - t0, 1),
        }
        rows.append(row)
        print(f"ncells={ncells:4d} mass={mass:.12f} err={row['mass_err_rel']:.3e} "
              f"(trapezoid {row['mass_trapezoid_err_rel']:.3e}) "
              f"[{row['wall_time_s']} s]", flush=True)

    out = {
        "mission_id": 31190,
        "quantity": "mass_conservation (rel. error of sum_i c0^h_i dx)",
        "reference": 0.505,
        "tolerance_rel": 0.01,
        "rows": rows,
        "round1": ROUND1,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
