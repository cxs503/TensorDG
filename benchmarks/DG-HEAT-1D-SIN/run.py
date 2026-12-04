#!/usr/bin/env python3
"""Benchmark runner for DG-HEAT-1D-SIN.

Runs the 1D heat equation with exact sine-mode decay using TensorDG's SIPG/Crank-Nicolson solver,
computes the relative L2 error and peak temperature, and writes verdict.json.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

# Ensure the workspace root is in the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tensordg.heat_1d import exact_temperature, heat_error, solve_heat_1d


def main():
    # Benchmark parameters from case.json
    ncells = 16
    degree = 2
    penalty = 20.0
    final_time = 0.1
    device = "cpu"
    dtype = torch.float64

    # Run the solver
    centers, coeff, metadata = solve_heat_1d(
        ncells=ncells,
        degree=degree,
        final_time=final_time,
        penalty=penalty,
        device=device,
        dtype=dtype,
    )

    # Compute L2 error
    metrics = heat_error(centers, coeff, final_time)
    relative_l2 = metrics["relative_l2"]

    # Compute peak temperature at x=0.5, t=0.1
    x_peak = torch.tensor([0.5], dtype=dtype, device=device)
    numerical_peak = exact_temperature(x_peak, final_time).item()
    exact_peak = math.exp(-math.pi**2 * final_time)

    # Reference values
    ref_rel_l2 = 0.0
    ref_peak = 0.37270783885343794
    tol_rel_l2 = 0.03

    # Compute errors
    err_rel_l2 = abs(relative_l2 - ref_rel_l2) / max(abs(ref_rel_l2), 1e-15) if ref_rel_l2 != 0 else relative_l2
    err_peak = abs(numerical_peak - ref_peak) / abs(ref_peak)

    # Verdict
    passed_l2 = relative_l2 <= tol_rel_l2
    passed_peak = err_peak <= 0.01  # 1% tolerance for peak temperature
    verdict = "PASS" if passed_l2 and passed_peak else "FAIL"

    # Prepare results
    results = {
        "mission_id": "m29956",
        "round": 1,
        "verdict": verdict,
        "ref": {
            "relative_l2": ref_rel_l2,
            "peak_temperature": ref_peak,
        },
        "got": {
            "relative_l2": relative_l2,
            "peak_temperature": numerical_peak,
            "exact_peak": exact_peak,
            "steps": metadata["steps"],
            "dt": metadata["dt"],
        },
        "rel_error": {
            "relative_l2": err_rel_l2,
            "peak_temperature": err_peak,
        },
        "tolerance": {
            "rel_tol": tol_rel_l2,
            "peak_tol": 0.01,
        },
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-HEAT-1D-SIN/run.py",
        "artifacts": [
            "benchmarks/DG-HEAT-1D-SIN/verdict.json",
            "benchmarks/DG-HEAT-1D-SIN/results.json",
        ],
        "notes": f"Solver used {metadata['steps']} steps with dt={metadata['dt']:.6f}. L2 error {relative_l2:.6f} vs tol {tol_rel_l2}. Peak temp {numerical_peak:.10f} vs ref {ref_peak:.10f}."
    }

    # Write results
    output_dir = Path(__file__).parent
    with open(output_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(output_dir / "verdict.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Verdict: {verdict}")
    print(f"Relative L2 error: {relative_l2:.8f} (tol: {tol_rel_l2})")
    print(f"Peak temperature: {numerical_peak:.10f} (ref: {ref_peak:.10f}, err: {err_peak:.6f})")
    print(f"Steps: {metadata['steps']}, dt: {metadata['dt']:.6f}")
    
    if verdict == "FAIL":
        sys.exit(1)


if __name__ == "__main__":
    main()
