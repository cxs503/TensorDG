#!/usr/bin/env python3
"""Benchmark runner for DG-WAVE-2D-EXACT (QW36 fix).

Uses the fixed acoustic solver with correct Dirichlet BCs.
Compares against exact solution u(x,y,t) = sin(pi*x)*sin(pi*y)*cos(sqrt(2)*pi*t).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import torch

# Use local tensordg module
sys.path.insert(0, '/root/tp-agent/work/m33616')

HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.path.dirname(HERE)
sys.path.insert(0, PARENT)

# Import the fixed solver
from acoustics_fixed import solve_acoustic_2d_fixed, AcousticMedium
from tensordg.acoustics import acoustic_sine_wave_exact


def main() -> int:
    with open(os.path.join(PARENT, "case.json"), "r") as f:
        case = json.load(f)
    params = case["params"]
    c = float(params["c"])
    nx, ny = params["cells"]
    degree = int(params["degree"])
    final_time = float(params["final_time"])
    rel_tol = float(case["tolerance"]["rel_tol"])
    t_check = 1.0 / math.sqrt(2.0)  # first minimum of the modal cosine

    results = {
        "case": case["code"],
        "nx": nx, "ny": ny, "degree": degree,
        "c": c, "final_time": final_time, "t_check": t_check,
        "rel_tol": rel_tol,
        "solver": "tensordg.acoustics_fixed.solve_acoustic_2d_fixed (QW36 patch)",
        "bc": "dirichlet",
    }

    medium = AcousticMedium(rho=1.0, c=c)

    def initial_state(x, y):
        p = torch.sin(math.pi * x) * torch.sin(math.pi * y)
        z = torch.zeros_like(p)
        return torch.stack([p, z, z], dim=-1)

    t0 = time.time()
    try:
        res = solve_acoustic_2d_fixed(
            initial_state, nx=nx, ny=ny, degree=degree,
            final_time=final_time, length_x=1.0, length_y=1.0,
            medium=medium, cfl=0.2, bc_x="dirichlet", bc_y="dirichlet",
            snapshot_times=[t_check], dtype=torch.float64, device="cpu",
        )
    except Exception as exc:
        results.update(status="solver_crash", error=repr(exc),
                       fail_stage="solver_run",
                       elapsed_seconds=round(time.time() - t0, 3))
        _write(results)
        print("SOLVER CRASH:", repr(exc))
        return 1

    elapsed = time.time() - t0
    x, y = res.quadrature_grid()
    exact = acoustic_sine_wave_exact(x, y, t_check, medium=medium)
    l2_err = res.relative_l2_error(exact, component=0,
                                   coeff=res.snapshots[t_check])
    passed = bool(l2_err <= rel_tol)
    results.update(
        status="ok",
        n_steps=res.n_steps, dt=res.dt,
        rel_l2_error_pressure=float(l2_err),
        passed=passed,
        elapsed_seconds=round(elapsed, 3),
    )
    _write(results)
    print(f"relative L2 error (pressure) @ t={t_check:.6f}: {l2_err:.6e}")
    print(f"tolerance: {rel_tol}   passed: {passed}")
    return 0 if passed else 1


def _write(results: dict) -> None:
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    sys.exit(main())
