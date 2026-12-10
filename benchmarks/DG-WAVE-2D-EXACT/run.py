#!/usr/bin/env python3
"""Benchmark runner for DG-WAVE-2D-EXACT (R2, m31064).

Runs the *actual* TensorDG modal-DG acoustic solver
(``tensordg.acoustics.solve_acoustic_2d``) on the 2-D wave equation

    u_tt = c^2 (u_xx + u_yy),   (x, y) in [0, 1]^2,   u = 0 on the boundary,

with the separable initial data ``u(x, y, 0) = sin(pi x) sin(pi y)``,
``u_t(x, y, 0) = 0``, whose exact solution is

    u(x, y, t) = sin(pi x) sin(pi y) cos(sqrt(2) pi c t).

The solver is driven in its first-order acoustic form
``(p, u, v)`` with ``p = u`` and Dirichlet (pressure-release) boundaries,
then the pressure field is compared against the exact solution.

This runner does NOT evaluate the exact solution against itself (that was the
defect of the R1 runner, which reported a vacuous ``l2_error = 0``).  It runs
the committed solver and records whatever it produces -- including a solver
crash -- so the verdict is an honest measurement of the current capability.

Exit code 0 iff the run completes AND the relative L2 error at
``t = 1/sqrt(2)`` is within ``tolerance.rel_tol``.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
    with open(os.path.join(HERE, "case.json"), "r") as f:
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
        "solver": "tensordg.acoustics.solve_acoustic_2d (committed)",
        "bc": "dirichlet",
    }

    # ---- run the committed solver -----------------------------------------
    try:
        import torch
        from tensordg.acoustics import (
            AcousticMedium, solve_acoustic_2d, acoustic_sine_wave_exact,
        )
    except Exception as exc:  # import failure is itself a capability defect
        results.update(status="import_error", error=repr(exc),
                       fail_stage="import")
        _write(results)
        print("IMPORT ERROR:", repr(exc))
        return 1

    medium = AcousticMedium(rho=1.0, c=c)

    def initial_state(x, y):
        p = torch.sin(math.pi * x) * torch.sin(math.pi * y)
        z = torch.zeros_like(p)
        return torch.stack([p, z, z], dim=-1)

    t0 = time.time()
    try:
        res = solve_acoustic_2d(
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
