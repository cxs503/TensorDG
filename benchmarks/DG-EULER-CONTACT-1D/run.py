#!/usr/bin/env python3
"""Benchmark: 1D Euler contact discontinuity (DG-EULER-CONTACT-1D).

Runs the modal DG/HLLC/SSP-RK3 solver on a pure contact discontinuity
and compares the cell-averaged primitive fields against the exact
piecewise-constant Riemann solution.

Usage
-----
    PYTHONPATH=. python3 benchmarks/DG-EULER-CONTACT-1D/run.py

Outputs
-------
    benchmarks/DG-EULER-CONTACT-1D/results.json   – raw numbers
    benchmarks/DG-EULER-CONTACT-1D/verdict.json    – PASS/FAIL
    benchmarks/DG-EULER-CONTACT-1D/fig_contact.png – rho profile vs exact
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

# ------------------------------------------------------------------ imports
BASE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE))

from tensordg.euler_dg_1d import solve_euler_dg_1d
from tensordg.euler_1d import GAMMA, primitive_fields

# ------------------------------------------------------------------ config
CASE_FILE = BASE / "benchmarks" / "DG-EULER-CONTACT-1D" / "case.json"
OUT_DIR = BASE / "benchmarks" / "DG-EULER-CONTACT-1D"
OUT_DIR.mkdir(parents=True, exist_ok=True)

with open(CASE_FILE) as f:
    CASE = json.load(f)

PARAMS = CASE["params"]
TOL = CASE["tolerance"]["rel_tol"]

# ------------------------------------------------------------------ exact
def exact_solution(x: np.ndarray) -> dict:
    """Piecewise-constant exact Riemann state at time t=final_time.

    Contact position: x_c = diaphragm + u * final_time
    """
    x = np.asarray(x, dtype=np.float64)
    diaphragm = PARAMS["diaphragm"]
    final_time = PARAMS["final_time"]
    u_contact = PARAMS["left_state"][1]  # u is continuous
    x_c = diaphragm + u_contact * final_time

    rho = np.where(x < x_c, PARAMS["left_state"][0], PARAMS["right_state"][0])
    u = np.full_like(x, u_contact)
    p = np.full_like(x, PARAMS["left_state"][2])
    return {"density": rho, "velocity": u, "pressure": p}


# ------------------------------------------------------------------ run
def run_benchmark() -> dict:
    start = time.perf_counter()

    x, coeff, meta = solve_euler_dg_1d(
        left_state=tuple(PARAMS["left_state"]),
        right_state=tuple(PARAMS["right_state"]),
        ncells=PARAMS["ncells"],
        degree=PARAMS["degree"],
        final_time=PARAMS["final_time"],
        diaphragm=PARAMS["diaphragm"],
        domain=tuple(PARAMS["domain"]),
        cfl=PARAMS["cfl"],
        device="cpu",
        dtype=torch.float64,
        limiter=None,
        positivity="scale",
    )

    # Extract cell-averaged conservative variables (k=0 mode)
    cons = coeff[:, 0, :].detach().cpu().numpy()  # (ncells, 3)
    x_np = x.detach().cpu().numpy()

    # Convert to primitive variables
    rho_num = cons[:, 0]
    u_num = cons[:, 1] / rho_num
    p_num = (GAMMA - 1.0) * (cons[:, 2] - 0.5 * cons[:, 1] ** 2 / rho_num)

    # Exact solution at cell centers
    exact = exact_solution(x_np)
    rho_ex = exact["density"]
    u_ex = exact["velocity"]
    p_ex = exact["pressure"]

    # L2 errors (relative)
    def rel_l2(num, ex):
        diff = num - ex
        return np.sqrt(np.mean(diff ** 2)) / max(abs(np.mean(ex)), 1e-30)

    err_rho = rel_l2(rho_num, rho_ex)
    err_u = rel_l2(u_num, u_ex)
    err_p = rel_l2(p_num, p_ex)

    wall_time = time.perf_counter() - start

    results = {
        "ncells": PARAMS["ncells"],
        "degree": PARAMS["degree"],
        "final_time": PARAMS["final_time"],
        "steps": meta["steps"],
        "wall_time_s": wall_time,
        "errors": {
            "density": {"rel_l2": float(err_rho)},
            "velocity": {"rel_l2": float(err_u)},
            "pressure": {"rel_l2": float(err_p)},
        },
        "max_rel_l2": float(max(err_rho, err_u, err_p)),
        "tolerance": TOL,
        "verdict": "PASS" if max(err_rho, err_u, err_p) <= TOL else "FAIL",
    }

    # Save results
    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Save verdict
    verdict = {
        "mission_id": "m31012",
        "round": 1,
        "verdict": results["verdict"],
        "ref": {
            "density_left": PARAMS["left_state"][0],
            "density_right": PARAMS["right_state"][0],
            "velocity": PARAMS["left_state"][1],
            "pressure": PARAMS["left_state"][2],
        },
        "got": {
            "density_rel_l2": float(err_rho),
            "velocity_rel_l2": float(err_u),
            "pressure_rel_l2": float(err_p),
        },
        "rel_error": {
            "density": float(err_rho),
            "velocity": float(err_u),
            "pressure": float(err_p),
        },
        "tolerance": {"rel_tol": TOL, "quantity": "max relative L2 error"},
        "repro_cmd": f"PYTHONPATH=. python3 benchmarks/DG-EULER-CONTACT-1D/run.py",
        "artifacts": ["results.json", "verdict.json", "fig_contact.png"],
        "notes": f"Contact position x_c = {PARAMS['diaphragm'] + PARAMS['left_state'][1] * PARAMS['final_time']:.4f}. "
                 f"Max rel L2 error = {results['max_rel_l2']:.6f} vs tol {TOL}.",
    }
    with open(OUT_DIR / "verdict.json", "w") as f:
        json.dump(verdict, f, indent=2)

    # Plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 1, figsize=(8, 4))
        ax.plot(x_np, rho_num, "b-o", markersize=3, label="DG rho (num)", alpha=0.7)
        ax.plot(x_np, rho_ex, "r--", linewidth=2, label="Exact rho")
        ax.axvline(x=PARAMS["diaphragm"] + PARAMS["left_state"][1] * PARAMS["final_time"],
                   color="gray", linestyle=":", label="Contact (exact)")
        ax.set_xlabel("x")
        ax.set_ylabel("Density")
        ax.set_title(f"1D Euler Contact Discontinuity (P{PARAMS['degree']}, N={PARAMS['ncells']})")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT_DIR / "fig_contact.png", dpi=150)
        plt.close(fig)
    except Exception as e:
        print(f"Warning: plot failed: {e}", file=sys.stderr)

    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run_benchmark()
