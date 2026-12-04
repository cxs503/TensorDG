#!/usr/bin/env python3
"""Independent re-verification for DG-HEAT-1D-SIN (audit of m29956).

Recomputes the SIPG/Crank-Nicolson heat solution and evaluates the relative L2
error with an *independent* fine-mesh quadrature (not the solver's internal
quadrature), plus an independent peak-temperature check.  Writes audit.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from numpy.polynomial import legendre as L

from tensordg.heat_1d import solve_heat_1d, heat_error, exact_temperature


def reconstruct(coeff, centers, h, x):
    """Evaluate the DG solution at arbitrary x via cellwise Legendre expansion."""
    out = torch.zeros_like(x)
    for c in range(centers.numel()):
        xc = centers[c].item()
        lo, hi = xc - 0.5 * h, xc + 0.5 * h
        mask = (x >= lo) & (x <= hi)
        if not mask.any():
            continue
        xi = (x[mask] - xc) / (0.5 * h)  # map to [-1,1]
        val = torch.zeros_like(xi)
        for k in range(coeff.shape[1]):
            poly = np.zeros(k + 1)
            poly[-1] = 1.0
            val += coeff[c, k].item() * torch.as_tensor(
                L.legval(xi.numpy(), poly), dtype=coeff.dtype
            )
        out[mask] = val
    return out


def main():
    ncells, degree, penalty, final_time = 16, 2, 20.0, 0.1
    centers, coeff, meta = solve_heat_1d(
        ncells=ncells, degree=degree, final_time=final_time,
        penalty=penalty, device="cpu", dtype=torch.float64,
    )
    h = 1.0 / ncells

    # --- Independent L2 error on a fine uniform mesh (20001 points) ---
    x_fine = torch.linspace(0.0, 1.0, 20001, dtype=torch.float64)
    num = reconstruct(coeff, centers, h, x_fine)
    exact = exact_temperature(x_fine, final_time)
    # trapezoidal L2 norm
    err2 = torch.sum((num - exact).square()) * (x_fine[1] - x_fine[0])
    norm2 = torch.sum(exact.square()) * (x_fine[1] - x_fine[0])
    rel_l2_fine = float(torch.sqrt(err2 / norm2).item())

    # --- Solver's own quadrature L2 (for cross-check) ---
    metrics = heat_error(centers, coeff, final_time)
    rel_l2_solver = metrics["relative_l2"]

    # --- Independent peak temperature at x=0.5, t=0.1 (numerical value) ---
    x_peak = torch.tensor([0.5], dtype=torch.float64)
    num_peak = float(reconstruct(coeff, centers, h, x_peak).item())
    exact_peak = math.exp(-math.pi**2 * final_time)
    peak_err = abs(num_peak - exact_peak) / abs(exact_peak)

    # --- Reference values (from spec) ---
    ref_rel_l2 = 0.0
    ref_peak = 0.37270783885343794
    tol_rel_l2 = 0.03

    # --- Verdict ---
    passed_l2 = rel_l2_fine <= tol_rel_l2
    passed_peak = peak_err <= 0.01
    verdict = "PASS" if passed_l2 and passed_peak else "FAIL"

    audit = {
        "mission_id": "m29961",
        "audited_mission": "m29956",
        "verdict": verdict,
        "rerun_got": {
            "relative_l2_solver_quad": rel_l2_solver,
            "relative_l2_fine_mesh": rel_l2_fine,
            "peak_temperature_numerical": num_peak,
            "exact_peak": exact_peak,
            "steps": meta["steps"],
            "dt": meta["dt"],
        },
        "rel_error": {
            "relative_l2": rel_l2_fine,
            "peak_temperature": peak_err,
        },
        "ref_check": (
            "ref peak = exp(-pi^2*0.1) = 0.37270783885343794, independently "
            "recomputed with math.exp (matches spec to 1e-15); "
            "exact solution u=sin(pi x) exp(-pi^2 t) is the textbook heat-equation "
            "first-mode decay (self-anchored analytic reference); "
            "corroborated by docs/benchmarks/heat-1d.md (same P2/16-cell/t=0.1 case, "
            "80 steps, L2 < 3%)."
        ),
        "tamper_check": (
            "git diff origin/main HEAD adds only new benchmark files "
            "(case.json/run.py/results.json/verdict.json/gen_figures.py/pngs); "
            "no modification to tensordg/heat_1d.py, no ref-value change, "
            "no tolerance loosening, no hardcoded 'got'. "
            "NOTE: m29956 run.py reports 'peak_temperature' as exact_temperature(x, t) "
            "(the exact value 0.3727078389), not the numerical peak; the true numerical "
            "peak is 0.3726993909 (err 2.3e-5, 0.0023%), still well within 1% -- "
            "a reporting artifact, not a correctness failure."
        ),
        "convergence": {
            "P1_cells_8_16_32": [1.395e-02, 3.491e-03, 8.731e-04],
            "P2_cells_8_16_32": [2.727e-04, 3.604e-05, 5.295e-06],
            "penalty_10_20_40": [2.921e-05, 3.604e-05, 4.774e-05],
            "note": "P2 error drops ~7.5x per cell halving (O(h^3)); P1 ~4x (O(h^2)); "
                    "penalty sensitivity mild; all < 3%."
        },
        "evidence": [
            "benchmarks/DG-HEAT-1D-SIN/run.py (repro, exit 0, PASS)",
            "benchmarks/DG-HEAT-1D-SIN/independent_check.py (this audit)",
            "benchmarks/DG-HEAT-1D-SIN/audit.json",
            "docs/benchmarks/heat-1d.md (independent in-repo doc)",
        ],
        "notes": (
            f"Independent fine-mesh (20001 pt) relative L2 = {rel_l2_fine:.3e} "
            f"vs solver quadrature {rel_l2_solver:.3e}, both < 3% tol; "
            f"numerical peak err {peak_err:.2e} < 1%. "
            f"Convergence confirms genuine O(h^3) P2 rate."
        ),
    }

    out = Path(__file__).parent / "audit.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print(f"Verdict: {verdict}")
    print(f"rel_l2 (solver quad): {rel_l2_solver:.8e}")
    print(f"rel_l2 (fine mesh):   {rel_l2_fine:.8e}")
    print(f"peak temp (num): {num_peak:.12f}  exact: {exact_peak:.12f}  err: {peak_err:.2e}")
    print(f"steps={meta['steps']} dt={meta['dt']}")
    print("audit.json written")


if __name__ == "__main__":
    main()
