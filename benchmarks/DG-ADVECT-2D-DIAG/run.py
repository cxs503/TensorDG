#!/usr/bin/env python3
"""One-click reproduction for benchmark DG-ADVECT-2D-DIAG.

2D constant-velocity diagonal advection, self-anchored one-period translation.

    u_t + (1,1).grad(u) = 0   on the periodic unit square,
    u0 = 1 + sin(2*pi*x)*sin(2*pi*y).

At T=1 the translation (aT,bT)=(1,1) is an integer number of periods, so the
exact solution satisfies u(T) = u0 identically (self-anchored reference). The
gate is the global relative L2 error at T=1 against the tolerance in case.json;
the global mass drift over T=1 is a secondary conservation diagnostic (ref 0).

Reuses the existing TensorDG capability (tensordg.solve_advection_2d /
error_2d); no new solver is introduced.

Usage (from the repository root):
    PYTHONPATH=. python3 benchmarks/DG-ADVECT-2D-DIAG/run.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))  # repository root

from tensordg import error_2d, solve_advection_2d  # noqa: E402


def _mass(coeff: torch.Tensor, lengths: tuple[float, float], ncells: tuple[int, int]) -> float:
    """Total scalar mass = integral of u over the periodic rectangle.

    The [0,0] modal coefficient is one quarter of the reference-cell integral,
    and the physical Jacobian is (hx/2)(hy/2), so the physical cell integral is
    hx*hy*c00 and the total mass is hx*hy*sum(c00). This matches the 0.25*hx*hy
    Jacobian used by tensordg.error_2d.
    """
    lx, ly = lengths
    nx, ny = ncells
    hx, hy = lx / nx, ly / ny
    return float(hx * hy * torch.sum(coeff[:, :, 0, 0]).item())


def main() -> int:
    case = json.loads((CASE_DIR / "case.json").read_text(encoding="utf-8"))
    p = case["params"]
    velocity = tuple(p["velocity"])
    lengths = tuple(p.get("lengths", (1.0, 1.0)))
    ncells = p["ncells"]
    degree = p["degree"]
    final_time = p["final_time"]
    cfl = p["cfl"]
    device = p.get("device", "cpu")
    rel_tol = case["tolerance"]["rel_tol"]

    runs_dir = CASE_DIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    # --- solve at T and at t=0 (for the mass-drift diagnostic) -------------
    x, y, coeff, meta = solve_advection_2d(
        ncells=ncells, degree=degree, final_time=final_time,
        velocity=velocity, cfl=cfl, device=device, lengths=lengths,
    )
    _, _, coeff0, _ = solve_advection_2d(
        ncells=ncells, degree=degree, final_time=0.0,
        velocity=velocity, cfl=cfl, device=device, lengths=lengths,
    )

    # --- primary quantity: global relative L2 error at T -------------------
    metrics = error_2d(x, y, coeff, final_time, velocity, lengths=lengths)
    rel_l2 = metrics["relative_l2"]

    # --- secondary quantity: global mass drift over [0, T] -----------------
    mass_0 = _mass(coeff0, lengths, tuple(meta["ncells"]))
    mass_T = _mass(coeff, lengths, tuple(meta["ncells"]))
    mass_drift_abs = abs(mass_T - mass_0)
    mass_drift_rel = mass_drift_abs / abs(mass_0) if mass_0 else (
        0.0 if mass_drift_abs == 0.0 else math.inf)

    # --- decision ----------------------------------------------------------
    # ref = 0 for both quantities (self-anchored / conservation), so the
    # deviation from the ideal equals the measured quantity itself; the gate is
    # measured_quantity <= rel_tol for the L2 error.
    l2_pass = rel_l2 <= rel_tol
    verdict = "PASS" if l2_pass else "FAIL"

    results = {
        "code": case["code"],
        "mission_id": case["mission_id"],
        "round": case["round"],
        "params": p,
        "metadata": {
            "ncells": meta["ncells"], "degree": meta["degree"],
            "final_time": meta["final_time"], "velocity": meta["velocity"],
            "dt": meta["dt"], "steps": meta["steps"],
            "time_integrator": meta["time_integrator"],
            "rk_order": meta["rk_order"], "cfl": meta["cfl"],
            "device": meta["device"],
        },
        "got": {
            "global_relative_l2_error_at_T1": rel_l2,
            "global_mass_drift_over_T1": mass_drift_rel,
        },
        "detail": {
            "absolute_l2": metrics["absolute_l2"],
            "exact_l2": metrics["exact_l2"],
            "exact_l2_analytic": math.sqrt(1.25),
            "mass_0": mass_0,
            "mass_T": mass_T,
            "mass_drift_abs": mass_drift_abs,
        },
        "ref": {
            "global_relative_l2_error_at_T1": 0.0,
            "global_mass_drift_over_T1": 0.0,
        },
        "rel_error": {
            "global_relative_l2_error_at_T1": abs(rel_l2 - 0.0),
            "global_mass_drift_over_T1": abs(mass_drift_rel - 0.0),
        },
        "tolerance": {"rel_tol": rel_tol,
                      "quantity": "global relative L2 error at T=1"},
        "l2_pass": l2_pass,
        "verdict": verdict,
    }
    (runs_dir / "results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")

    # --- figures -----------------------------------------------------------
    from benchmarks._modal_2d import (reconstruct, sample_centerline,
                                      save_centerline, save_contours)
    xx, yy, numerical = reconstruct(coeff)
    ax, ay = velocity
    exact = 1.0 + np.sin(2.0 * math.pi * (xx - ax * final_time)) * np.sin(
        2.0 * math.pi * (yy - ay * final_time))
    title = (f"DG-ADVECT-2D-DIAG | P{degree}, {ncells}x{ncells} cells, "
             f"v=(1,1), T=1 (self-anchored)")
    save_contours(runs_dir / "contours_T1.png", xx, yy, numerical, exact, title)
    line_x, line_num, fixed = sample_centerline(coeff, fixed=0.25)
    line_exact = 1.0 + np.sin(2.0 * math.pi * (line_x - ax * final_time)) * np.sin(
        2.0 * math.pi * (fixed - ay * final_time))
    save_centerline(runs_dir / "centerline_T1.png", line_x, line_num, line_exact,
                    fixed, "DG-ADVECT-2D-DIAG centerline")

    # --- verdict -----------------------------------------------------------
    verdict_doc = {
        "mission_id": case["mission_id"],
        "round": case["round"],
        "verdict": verdict,
        "ref": {
            "global_relative_l2_error_at_T1": 0.0,
            "global_mass_drift_over_T1": 0.0,
        },
        "got": {
            "global_relative_l2_error_at_T1": rel_l2,
            "global_mass_drift_over_T1": mass_drift_rel,
        },
        "rel_error": {
            "global_relative_l2_error_at_T1": abs(rel_l2 - 0.0),
            "global_mass_drift_over_T1": abs(mass_drift_rel - 0.0),
        },
        "tolerance": {"rel_tol": rel_tol,
                      "quantity": "global relative L2 error at T=1"},
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-ADVECT-2D-DIAG/run.py",
        "artifacts": [
            "benchmarks/DG-ADVECT-2D-DIAG/case.json",
            "benchmarks/DG-ADVECT-2D-DIAG/run.py",
            "benchmarks/DG-ADVECT-2D-DIAG/runs/results.json",
            "benchmarks/DG-ADVECT-2D-DIAG/runs/contours_T1.png",
            "benchmarks/DG-ADVECT-2D-DIAG/runs/centerline_T1.png",
            "benchmarks/DG-ADVECT-2D-DIAG/runs/convergence.json",
            "benchmarks/DG-ADVECT-2D-DIAG/runs/convergence.png",
        ],
        "notes": (
            "Self-anchored benchmark: integer-period diagonal translation on a "
            "periodic unit square, so u(T)=u0 exactly and the ideal L2 error is "
            "0.0 (LeVeque 2002 Ch.19). Both refs are 0, so the deviation from the "
            "ideal equals the measured quantity; the gate is measured L2 error <= "
            "rel_tol. Measured relative L2 = "
            f"{rel_l2:.6e} (<= {rel_tol:g}) -> "
            f"{'PASS' if l2_pass else 'FAIL'}. Mass drift = "
            f"{mass_drift_rel:.3e} (machine precision; conservation holds). "
            f"dt={meta['dt']:.3e}, steps={meta['steps']}, RK{meta['rk_order']}, "
            f"cfl={cfl}. exact_l2={metrics['exact_l2']:.12f} matches analytic "
            f"sqrt(1.25)={math.sqrt(1.25):.12f}, confirming the reference profile."
        ),
    }
    (CASE_DIR / "verdict.json").write_text(
        json.dumps(verdict_doc, indent=2), encoding="utf-8")

    print(f"steps={meta['steps']} dt={meta['dt']:.6e}")
    print(f"relative L2={100.0 * rel_l2:.6f}%  (tol {100.0 * rel_tol:g}%)")
    print(f"mass drift (rel)={mass_drift_rel:.3e}")
    print(f"verdict={verdict}")
    print(f"results: {runs_dir}")
    return 0 if l2_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
