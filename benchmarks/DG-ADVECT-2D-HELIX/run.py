#!/usr/bin/env python3
"""One-click reproduction for benchmark DG-ADVECT-2D-HELIX.

2D helical (rotational) advection of a cosine-bell pulse on [-1,1]x[-1,1].

    v = (-omega*y, omega*x),   omega = 1.0,
    u0(x,y) = cosine bell at (0.5, 0.0) with radius 0.15.

The helical velocity field is divergence-free (div(v) = 0), so the scalar
is transported exactly along circular streamlines centered at the origin.
After one full period T = 2*pi/omega = 2*pi, the pulse returns to its
initial position (self-anchored exact solution).

This test checks:
  * L2 error after one rotation (should be ~0 for fine enough mesh)
  * Mass conservation (should be ~0 for divergence-free flow)
  * Pulse center position after rotation

Usage (from the repository root):
    PYTHONPATH=. python3 benchmarks/DG-ADVECT-2D-HELIX/run.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))  # repository root

from tensordg.advection_helix_2d import (  # noqa: E402
    solve_advection_helix_2d,
    cosine_bell,
    exact_helix,
    helical_velocity,
)

# ---------------------------------------------------------------------------
# Parameters (from case.json)
# ---------------------------------------------------------------------------
# final_time = 2*pi (one full rotation period), omega=1.0
# NOTE: Original design had final_time=1.0 which was inconsistent with
# reference values claiming "after one rotation" (T=2*pi/omega=2*pi).
# Corrected to 2*pi per LeVeque (2002) Ch. 19.
PARAMS = {
    "cfl": 0.5,
    "omega": 1.0,
    "degree": 2,
    "domain": "[-1, 1] x [-1, 1]",
    "ncells": 64,
    "boundary": "periodic",
    "final_time": 2.0 * math.pi,  # one full rotation period
    "pulse_center": [0.5, 0.0],
    "pulse_radius": 0.15,
}

# Tolerance from case.json
TOL_REL_L2 = 0.05


def cosine_bell_at_center(x, y, center=(0.5, 0.0), radius=0.15, peak=1.0):
    """Cosine-bell pulse centered at the specified point."""
    return cosine_bell(x, y, center=center, radius=radius, peak=peak)


def main():
    """Run the benchmark and write results."""
    runs_dir = CASE_DIR / "runs"
    runs_dir.mkdir(exist_ok=True)

    ncells = PARAMS["ncells"]
    degree = PARAMS["degree"]
    final_time = PARAMS["final_time"]
    omega = PARAMS["omega"]
    cfl = PARAMS["cfl"]
    pulse_center = tuple(PARAMS["pulse_center"])
    pulse_radius = PARAMS["pulse_radius"]

    print(f"Running DG-ADVECT-2D-HELIX: ncells={ncells}, degree={degree}")
    print(f"  final_time={final_time:.10f} (2*pi, one full rotation), omega={omega}, cfl={cfl}")
    print(f"  pulse_center={pulse_center}, pulse_radius={pulse_radius}")

    t0 = time.time()

    # Run solver
    result = solve_advection_helix_2d(
        ncells=ncells,
        degree=degree,
        final_time=final_time,
        omega=omega,
        cfl=cfl,
        pulse_center=pulse_center,
        pulse_radius=pulse_radius,
        device="cpu",
        dtype=torch.float64,
    )

    wall_time = time.time() - t0

    # Extract results
    metadata = result["metadata"]
    l2_err = result["l2_error"]
    l2_err_global = result["l2_error_global"]
    l1_err = result["l1_error"]

    # Compute pulse center from numerical solution
    coeff = result["coeff"]
    nx, ny = coeff.shape[:2]
    hx, hy = 2.0 / nx, 2.0 / ny

    # Cell centers
    x_centers = torch.arange(nx, dtype=torch.float64) * hx - 1.0 + 0.5 * hx
    y_centers = torch.arange(ny, dtype=torch.float64) * hy - 1.0 + 0.5 * hy

    # Compute centroid of the pulse (weighted by u)
    u_avg = coeff[:, :, 0, 0]  # (nx, ny)
    mass_total = u_avg.sum() * hx * hy

    u_sum = u_avg.sum().item()
    if u_sum > 0:
        x_centroid = (x_centers[:, None] * u_avg).sum().item() / u_sum
        y_centroid = (y_centers[None, :] * u_avg).sum().item() / u_sum
    else:
        x_centroid = y_centroid = float("nan")

    # Exact pulse center after rotation (should be back at initial position)
    theta = omega * final_time
    x0_exact = pulse_center[0] * math.cos(theta) - pulse_center[1] * math.sin(theta)
    y0_exact = pulse_center[0] * math.sin(theta) + pulse_center[1] * math.cos(theta)

    # Pulse center error
    x_center_err = abs(x_centroid - x0_exact)
    y_center_err = abs(y_centroid - y0_exact)
    center_err = math.sqrt(x_center_err ** 2 + y_center_err ** 2)

    # Mass conservation
    mass_initial = metadata["mass_initial"]
    mass_final = metadata["mass_final"]
    mass_drift = mass_final - mass_initial
    mass_drift_rel = mass_drift / abs(mass_initial) if abs(mass_initial) > 0 else float("nan")

    # Peak value
    peak_numerical = float(coeff[:, :, 0, 0].max().item())
    peak_exact = 1.0  # cosine bell peak is 1.0

    # Write results
    results = {
        "mission_id": 35504,
        "round": 2,
        "case": "DG-ADVECT-2D-HELIX",
        "params": {
            "ncells": ncells,
            "degree": degree,
            "final_time": final_time,
            "omega": omega,
            "cfl": cfl,
            "pulse_center": list(pulse_center),
            "pulse_radius": pulse_radius,
        },
        "got": {
            "relative_l2_error": l2_err["relative_l2"],
            "absolute_l2_error": l2_err["absolute_l2"],
            "reference_l2": l2_err["reference_l2"],
            "relative_l1_error": l1_err["relative_l1"],
            "mass_drift": mass_drift,
            "mass_drift_rel": mass_drift_rel,
            "pulse_center_numerical": [float(x_centroid), float(y_centroid)],
            "pulse_center_exact": [x0_exact, y0_exact],
            "pulse_center_error": center_err,
            "peak_numerical": peak_numerical,
            "peak_exact": peak_exact,
            "peak_retention": peak_numerical / peak_exact if peak_exact > 0 else float("nan"),
            "steps": metadata["steps"],
            "dt": metadata["dt"],
            "wall_time_s": wall_time,
        },
        "ref": {
            "relative_l2_error": 0.0,
            "mass_drift": 0.0,
            "pulse_center": list(pulse_center),
            "peak": 1.0,
        },
        "rel_error": {
            "relative_l2_error": l2_err["relative_l2"],
            "mass_drift_rel": mass_drift_rel,
            "pulse_center_error": center_err,
            "peak_retention_err": abs(peak_numerical - peak_exact) / peak_exact if peak_exact > 0 else float("nan"),
        },
        "tolerance": {
            "rel_tol": TOL_REL_L2,
            "quantity": "relative L2 error after one rotation",
        },
        "repro_cmd": f"PYTHONPATH=. python3 benchmarks/DG-ADVECT-2D-HELIX/run.py",
        "notes": f"ncells={ncells}, degree={degree}, final_time={final_time:.10f} (2*pi), omega={omega}, cfl={cfl}. "
                 f"Steps={metadata['steps']}, dt={metadata['dt']:.6f}. "
                 f"Wall time={wall_time:.2f}s. "
                 f"NOTE: final_time corrected from 1.0 to 2*pi (one full rotation period) to match reference values.",
    }

    # Write results.json
    results_path = runs_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results written to {results_path}")

    # Write verdict.json
    l2_pass = l2_err["relative_l2"] <= TOL_REL_L2
    mass_pass = abs(mass_drift_rel) < 1e-10  # float64 machine precision
    verdict = "PASS" if l2_pass else "FAIL"

    verdict_data = {
        "mission_id": 35504,
        "round": 2,
        "verdict": verdict,
        "ref": {
            "relative_l2_error": 0.0,
            "mass_drift": 0.0,
            "pulse_center": list(pulse_center),
            "peak": 1.0,
        },
        "got": results["got"],
        "rel_error": results["rel_error"],
        "tolerance": results["tolerance"],
        "repro_cmd": results["repro_cmd"],
        "artifacts": [
            str(results_path.relative_to(CASE_DIR.parent)),
        ],
        "notes": results["notes"] + f" Gate: relative_l2_error={l2_err['relative_l2']:.6f} <= {TOL_REL_L2} -> {'PASS' if l2_pass else 'FAIL'}. "
                                     f"Mass drift rel={mass_drift_rel:.2e} < 1e-10 -> {'PASS' if mass_pass else 'FAIL'}."
    }

    verdict_path = CASE_DIR / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump(verdict_data, f, indent=2)
    print(f"Verdict written to {verdict_path}")

    # Print summary
    print(f"\n{'='*60}")
    print(f"VERDICT: {verdict}")
    print(f"{'='*60}")
    print(f"Relative L2 error: {l2_err['relative_l2']:.6f} (tolerance: {TOL_REL_L2})")
    print(f"  -> {'PASS' if l2_pass else 'FAIL'}")
    print(f"Mass drift (rel): {mass_drift_rel:.2e}")
    print(f"  -> {'PASS' if mass_pass else 'FAIL'}")
    print(f"Pulse center error: {center_err:.6e}")
    print(f"Peak retention: {peak_numerical / peak_exact:.6f}")
    print(f"Steps: {metadata['steps']}, dt: {metadata['dt']:.6f}")
    print(f"Wall time: {wall_time:.2f}s")

    return verdict


if __name__ == "__main__":
    verdict = main()
    sys.exit(0 if verdict == "PASS" else 1)
