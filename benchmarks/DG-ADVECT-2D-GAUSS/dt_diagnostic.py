#!/usr/bin/env python3
"""Diagnostic: is the flat L2 floor time- or space-dominated?

Runs the spec case (n=32, P2) at several max_dt caps and reports the
relative L2 error. If the error collapses as dt shrinks, the floor is
time-integration; if it stays flat, it is spatial (upwind-flux diffusion).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))
sys.path.insert(0, str(CASE_DIR))

from tensordg.advection_2d import solve_advection_2d  # noqa: E402
from run import make_exact, make_initial, l2_error  # noqa: E402


def main() -> int:
    case = json.loads((CASE_DIR / "case.json").read_text(encoding="utf-8"))
    p = case["params"]
    sigma0 = p["sigma0"]
    center0 = tuple(p["center"])
    velocity = tuple(p["velocity"])
    T = p["final_time"]
    centerT = (center0[0] + velocity[0] * T, center0[1] + velocity[1] * T)
    exact = make_exact(centerT, sigma0)
    runs_dir = CASE_DIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for cap in (None, 1.333333e-4):
        t0 = time.time()
        _, _, coeff, meta = solve_advection_2d(
            ncells=p["ncells"], degree=p["degree"], final_time=T,
            velocity=velocity, cfl=p["cfl"], device="cpu",
            dtype=torch.float64, initial=make_initial(center0, sigma0),
            lengths=(1.0, 1.0), max_dt=cap,
        )
        nx, ny = meta["ncells"]
        rel_l2 = l2_error(coeff, exact, nx, ny, p["degree"])
        rows.append({
            "max_dt": cap, "dt": meta["dt"], "steps": meta["steps"],
            "relative_l2": rel_l2, "wall_seconds": time.time() - t0,
        })
        print(f"max_dt={str(cap):>12s}  dt={meta['dt']:.6e}  "
              f"steps={meta['steps']:6d}  rel_l2={rel_l2:.6e}  "
              f"wall={time.time()-t0:.1f}s")

    out = runs_dir / "dt_diagnostic.json"
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
