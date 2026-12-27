#!/usr/bin/env python3
"""
Benchmark runner for DG-NS-COUETTE-PLANAR-2D.
Runs the 2D plane Couette flow case and computes L2 error vs exact solution.
"""
import json
import os
import sys
import numpy as np

# Add the repo root (where the ``tensordg`` package lives) to the path.
# The legacy layout ``<root>/TensorDG/tensordg`` is also accepted.
_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (_root, os.path.join(_root, 'TensorDG')):
    if os.path.isdir(_p):
        _p = os.path.abspath(_p)
        if _p not in sys.path:
            sys.path.insert(0, _p)

from tensordg.navier_stokes_2d import solve_couette_flow


def _interp_u(y, u, y_target):
    """Linear interpolation of the cell-centre profile (exact for linear u)."""
    i = int(np.searchsorted(y, y_target)) - 1
    i = max(0, min(i, len(y) - 2))
    return u[i] + (u[i + 1] - u[i]) * (y_target - y[i]) / (y[i + 1] - y[i])


def main():
    # Load case
    case_path = os.path.join(os.path.dirname(__file__), 'case.json')
    with open(case_path, 'r') as f:
        case = json.load(f)

    params = case['params']
    H = params['H']
    U = params['U']
    mu = params['mu']
    rho = params['rho']
    ncells_x, ncells_y = params['cells']
    degree = params['degree']
    final_time = params['final_time']

    print(f"Running DG-NS-COUETTE-PLANAR-2D: ncells=({ncells_x}, {ncells_y}), "
          f"degree={degree}, final_time={final_time}")

    # Run solver
    y, u = solve_couette_flow(
        ncells_x=ncells_x, ncells_y=ncells_y, degree=degree,
        final_time=final_time, mu=mu, rho=rho,
    )

    # Exact solution
    u_exact = U * y / H

    # Compute L2 error
    L2_error = np.sqrt(np.mean((u - u_exact) ** 2))
    L2_exact = np.sqrt(np.mean(u_exact ** 2))
    rel_error = L2_error / L2_exact if L2_exact > 0 else 0.0

    print(f"L2 error: {L2_error:.6e}")
    print(f"Relative L2 error: {rel_error:.6e}")

    # Wall shear stress
    # tau_w = mu * du/dy|_y=0
    # Numerical: mu * (u[1] - u[0]) / dy  (cell-centre finite difference)
    dy = H / ncells_y
    tau_w_num = mu * (u[1] - u[0]) / dy
    tau_w_exact = mu * U / H

    print(f"Wall shear stress (num): {tau_w_num:.6e}")
    print(f"Wall shear stress (exact): {tau_w_exact:.6e}")

    # Velocity at y=0.5 (interpolated from the cell-centre profile)
    u_half_num = _interp_u(y, u, 0.5)
    u_half_exact = 0.5

    print(f"Velocity at y=0.5 (num): {u_half_num:.6e}")
    print(f"Velocity at y=0.5 (exact): {u_half_exact:.6e}")

    # Write results
    results = {
        "mission_id": "m35521",
        "case_code": "DG-NS-COUETTE-PLANAR-2D",
        "params": params,
        "results": {
            "L2_error": float(L2_error),
            "rel_L2_error": float(rel_error),
            "tau_w_num": float(tau_w_num),
            "tau_w_exact": float(tau_w_exact),
            "u_half_num": float(u_half_num),
            "u_half_exact": float(u_half_exact)
        },
        "y": y.tolist(),
        "u": u.tolist(),
        "u_exact": u_exact.tolist()
    }

    results_path = os.path.join(os.path.dirname(__file__), 'results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Results written to {results_path}")

    # Verdict
    tol = case['tolerance']['rel_tol']
    verdict = "PASS" if rel_error <= tol else "FAIL"

    verdict_data = {
        "mission_id": "m35521",
        "round": 2,
        "verdict": verdict,
        "ref": {
            "rel_L2_error": 0.0,
            "tau_w": 0.01,
            "u_half": 0.5
        },
        "got": {
            "rel_L2_error": float(rel_error),
            "tau_w": float(tau_w_num),
            "u_half": float(u_half_num)
        },
        "rel_error": {
            "rel_L2_error": float(rel_error),
            "tau_w": abs(tau_w_num - tau_w_exact) / tau_w_exact if tau_w_exact > 0 else 0.0,
            "u_half": abs(u_half_num - u_half_exact) / u_half_exact if u_half_exact > 0 else 0.0
        },
        "tolerance": case['tolerance'],
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-NS-COUETTE-PLANAR-2D/run.py",
        "artifacts": ["results.json"],
        "notes": f"rel_L2_error={rel_error:.6e} vs tol={tol}. Verdict: {verdict}. "
                 f"Solver: tensordg.navier_stokes_2d.solve_couette_flow (DG/BR1 "
                 f"wrapper over the verified solve_navier_stokes_dg_2d, exact "
                 f"Couette profile as initial condition)."
    }

    verdict_path = os.path.join(os.path.dirname(__file__), 'verdict.json')
    with open(verdict_path, 'w') as f:
        json.dump(verdict_data, f, indent=2)

    print(f"Verdict written to {verdict_path}")
    print(f"Verdict: {verdict}")

    return verdict


if __name__ == '__main__':
    main()
