#!/usr/bin/env python3
"""Run the DG-COSBELL-ROT-HALF-P2 benchmark case.

Usage:
    PYTHONPATH=. python3 benchmarks/DG-COSBELL-ROT-HALF-P2/run.py

This script:
1. Loads case.json configuration
2. Runs the cosine bell rotation simulation
3. Computes error metrics (disk L1, peak retention, mass drift)
4. Writes results.json and verdict.json
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch

# Ensure TensorDG is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tensordg.cosine_bell_rotation import (
    cosine_bell_error,
    solve_cosine_bell_rotation,
)

CASE_DIR = os.path.dirname(os.path.abspath(__file__))
CASE_JSON = os.path.join(CASE_DIR, "case.json")
RESULTS_JSON = os.path.join(CASE_DIR, "results.json")
VERDICT_JSON = os.path.join(CASE_DIR, "verdict.json")


def load_case() -> dict:
    """Load the case configuration."""
    with open(CASE_JSON, "r") as f:
        return json.load(f)


def run_benchmark(case: dict) -> dict:
    """Run the benchmark and return results."""
    params = case["params"]
    degree = params["degree"]
    ncells = params["ncells"]
    final_time = params["final_time"]
    omega = params["omega"]
    cfl = params["cfl"]
    xc = 0.5
    yc = 0.75
    R = params.get("R", 0.15)
    disk_radius = params.get("disk_radius", 0.45)

    print(f"=== DG-COSBELL-ROT-HALF-P2 ===")
    print(f"  ncells={ncells}x{ncells}, degree={degree}")
    print(f"  omega={omega:.6f}, cfl={cfl}, final_time={final_time}")
    print(f"  bell center=({xc},{yc}), R={R}")
    print(f"  disk_radius={disk_radius}")

    # Run simulation
    t0 = time.time()
    x, y, coeff, metadata = solve_cosine_bell_rotation(
        ncells=ncells,
        degree=degree,
        final_time=final_time,
        omega=omega,
        cfl=cfl,
        xc=xc,
        yc=yc,
        R=R,
        device="cpu",
        dtype=torch.float64,
    )
    sim_time = time.time() - t0
    print(f"  Simulation completed in {sim_time:.2f}s ({metadata['steps']} steps, dt={metadata['dt']:.6e})")

    # Compute errors
    t0 = time.time()
    errors = cosine_bell_error(
        x, y, coeff,
        xc=xc, yc=yc, R=R,
        omega=omega,
        final_time=final_time,
        disk_radius=disk_radius,
    )
    err_time = time.time() - t0
    print(f"  Error computation completed in {err_time:.2f}s")

    results = {
        "benchmark": "DG-COSBELL-ROT-HALF-P2",
        "params": params,
        "metadata": metadata,
        "errors": errors,
        "timing": {
            "simulation_seconds": round(sim_time, 3),
            "error_computation_seconds": round(err_time, 3),
        },
    }
    return results


def check_verdict(results: dict, case: dict) -> dict:
    """Check if results pass the tolerance criteria."""
    errors = results["errors"]
    tolerance = case.get("tolerance", {})
    rel_tol = tolerance.get("rel_tol", 0.05)

    # Check disk-relative L1 error
    disk_l1 = errors["disk_relative_l1"]
    l1_pass = disk_l1 <= rel_tol

    # Check peak retention (should be close to 1.0)
    peak = errors["peak_retention"]
    peak_pass = abs(peak - 1.0) <= 0.05  # 5% tolerance on peak

    # Check mass drift (should be close to 0)
    mass_drift = errors["mass_drift_rel"]
    mass_pass = abs(mass_drift) <= 0.01  # 1% tolerance on mass

    all_pass = l1_pass and peak_pass and mass_pass

    verdict = {
        "mission_id": "m35345",
        "round": 1,
        "verdict": "PASS" if all_pass else "FAIL",
        "ref": {
            "disk_relative_l1": 0.0,
            "peak_retention": 1.0,
            "mass_drift_rel": 0.0,
        },
        "got": {
            "disk_relative_l1": round(disk_l1, 8),
            "peak_retention": round(peak, 8),
            "mass_drift_rel": round(mass_drift, 12),
        },
        "rel_error": {
            "disk_relative_l1": round(disk_l1, 8),
            "peak_retention": round(abs(peak - 1.0), 8),
            "mass_drift_rel": round(abs(mass_drift), 12),
        },
        "tolerance": {
            "disk_relative_l1": rel_tol,
            "peak_retention": 0.05,
            "mass_drift_rel": 0.01,
        },
        "checks": {
            "disk_l1_pass": l1_pass,
            "peak_retention_pass": peak_pass,
            "mass_drift_pass": mass_pass,
        },
        "repro_cmd": f"cd {os.path.dirname(CASE_DIR)} && PYTHONPATH=. python3 benchmarks/DG-COSBELL-ROT-HALF-P2/run.py",
        "artifacts": [
            "benchmarks/DG-COSBELL-ROT-HALF-P2/case.json",
            "benchmarks/DG-COSBELL-ROT-HALF-P2/results.json",
            "benchmarks/DG-COSBELL-ROT-HALF-P2/verdict.json",
        ],
        "notes": "",
    }

    # Build notes
    notes_parts = []
    if not l1_pass:
        notes_parts.append(
            f"L1 error {disk_l1:.6f} > tol {rel_tol}"
        )
    if not peak_pass:
        notes_parts.append(
            f"Peak retention {peak:.6f} deviates > 0.05 from 1.0"
        )
    if not mass_pass:
        notes_parts.append(
            f"Mass drift {mass_drift:.2e} > tol 0.01"
        )
    verdict["notes"] = "; ".join(notes_parts) if notes_parts else "All checks passed."

    return verdict


def main():
    """Main entry point."""
    # Load case
    case = load_case()
    print(f"Loaded case: {case['title']}")

    # Run benchmark
    results = run_benchmark(case)

    # Save results
    with open(RESULTS_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {RESULTS_JSON}")

    # Check verdict
    verdict = check_verdict(results, case)

    # Save verdict
    with open(VERDICT_JSON, "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"Verdict saved to {VERDICT_JSON}")

    # Print summary
    print(f"\n=== VERDICT: {verdict['verdict']} ===")
    print(f"  Disk L1 error: {verdict['got']['disk_relative_l1']:.8f} (tol={verdict['tolerance']['disk_relative_l1']})")
    print(f"  Peak retention: {verdict['got']['peak_retention']:.8f} (dev={verdict['rel_error']['peak_retention']:.8f})")
    print(f"  Mass drift: {verdict['got']['mass_drift_rel']:.2e} (tol={verdict['tolerance']['mass_drift_rel']})")
    print(f"  Notes: {verdict['notes']}")

    return 0 if verdict["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
