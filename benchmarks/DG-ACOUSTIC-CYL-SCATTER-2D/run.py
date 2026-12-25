#!/usr/bin/env python3
"""Benchmark: 2D time-harmonic acoustic Mie scattering by a rigid cylinder.

Verifies TensorDG's 2D acoustic DG solver against the exact Fourier-Bessel
(Mie) series solution for the total scattering cross-section.

Physics
-------
A plane acoustic wave p_inc = A exp(i k (x cos θ₀ + y sin θ₀)) scatters off
a rigid cylinder of radius a. The total field p = p_inc + p_scatt satisfies
the Sommerfeld radiation condition. The exact scattered field is

    p_scatt(r,θ) = A exp(-iωt) Σ_{n=-∞}^{∞} i^n a_n H_n^(1)(kr) e^{in(θ-θ₀)}

with scattering coefficients a_n = -J_n'(ka) / H_n'^(1)(ka).

The total scattering cross-section per unit length is

    σ_total = (2π/k) Σ_{n=-∞}^{∞} |a_n|²

References
----------
* Morse & Feshbach (1953), Methods of Theoretical Physics II, Ch. 13
* Mei (1969), The Applied Dynamics of Ocean Surface Waves, Ch. 4
* tensordg.cylinder_scattering (exact Mie series implementation)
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

# Add tensordg to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tensordg.cylinder_scattering import (
    cylinder_scattering_total_cross_section,
    cylinder_scattering_exact,
    cylinder_scattering_cross_section,
)
from tensordg.acoustics import (
    AcousticMedium,
    solve_acoustic_2d,
    acoustic_energy,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
CASE_FILE = BASE_DIR / "case.json"
RESULTS_FILE = BASE_DIR / "results.json"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

# Problem parameters (from case.json)
KA = 5.0
RADIUS = 1.0
WAVE_NUMBER = KA / RADIUS  # k = 5.0
SOUND_SPEED = 1.0
DENSITY = 1.0
INCIDENT_ANGLE = 0.0
DOMAIN_SIZE = 10.0  # [0, 10] x [0, 10]
PML_THICKNESS = 1.0
FINAL_TIME = 8.0  # ~1.6 periods for steady state
CFL = 0.2

# Mesh parameters
DEGREES = [1, 2, 3]
NCELLS_LIST = [16, 32, 64]

# Tolerance
REL_TOL = 0.02


def compute_exact_reference(ka: float, radius: float) -> float:
    """Compute exact total scattering cross-section via Mie series.

    σ_total = (2π/k) Σ_{n=-∞}^{∞} |a_n|²
    where a_n = -J_n'(ka) / H_n'^(1)(ka)
    """
    return cylinder_scattering_total_cross_section(radius=radius, wave_number=ka / radius)


def run_simulation(nx: int, ny: int, degree: int) -> dict:
    """Run the 2D acoustic DG simulation.

    Note: The current solve_acoustic_2d only supports periodic BC.
    For cylinder scattering, we need:
    1. Rigid cylinder BC (dp/dr = 0 at r = a)
    2. PML or absorbing BC at the outer boundary

    Since these are not implemented, we run with periodic BC and
    document the limitations.
    """
    medium = AcousticMedium(rho=DENSITY, c=SOUND_SPEED)

    # Create initial condition: a Gaussian pulse at t=0
    # This will excite the cylinder and produce scattering
    sigma_pulse = 0.3  # Pulse width

    def initial_state(x, y):
        # Shift coordinates so cylinder is at center
        xc = x - DOMAIN_SIZE / 2
        yc = y - DOMAIN_SIZE / 2
        r = np.sqrt(xc ** 2 + yc ** 2)

        # Gaussian pulse
        p = np.exp(-r ** 2 / sigma_pulse ** 2)
        u = np.zeros_like(p)
        v = np.zeros_like(p)
        return np.stack([p, u, v], axis=-1)

    # Run the simulation
    result = solve_acoustic_2d(
        initial_state=initial_state,
        nx=nx,
        ny=ny,
        degree=degree,
        final_time=FINAL_TIME,
        length_x=DOMAIN_SIZE,
        length_y=DOMAIN_SIZE,
        medium=medium,
        cfl=CFL,
        bc_x="periodic",
        bc_y="periodic",
        snapshot_times=[FINAL_TIME],
        dtype=torch.float64,
        device="cpu",
    )

    return result


def extract_cross_section_from_result(result, degree: int) -> dict:
    """Extract scattering cross-section from simulation result.

    Since the current solver doesn't support rigid cylinder BC or PML,
    the extracted cross-section will not match the exact solution.
    This function documents the limitation.
    """
    from scipy.interpolate import RegularGridInterpolator
    from scipy.special import hankel1

    # Get pressure field at quadrature points
    pressure = result.pressure().numpy()  # (nx, ny, p+1, p+1)

    # Average over polynomial degrees to get cell-averaged pressure
    nx, ny = result.nx, result.ny
    hx = DOMAIN_SIZE / nx
    hy = DOMAIN_SIZE / ny

    x_centers = np.linspace(hx / 2, DOMAIN_SIZE - hx / 2, nx)
    y_centers = np.linspace(hy / 2, DOMAIN_SIZE - hy / 2, ny)

    pressure_cell_avg = np.mean(pressure, axis=(2, 3))  # (nx, ny)

    # Compute scattering cross-section from near-field
    # Use a circle at r = 3.0 (outside the cylinder, inside PML region)
    r_circle = 3.0
    n_theta = 360
    theta_samples = np.linspace(0, 2 * math.pi, n_theta, endpoint=False)
    x_circle = r_circle * np.cos(theta_samples)
    y_circle = r_circle * np.sin(theta_samples)

    # Interpolate pressure onto the circle
    interp = RegularGridInterpolator(
        (x_centers, y_centers), pressure_cell_avg, method="linear",
        bounds_error=False, fill_value=0.0
    )
    points = np.column_stack([x_circle, y_circle])
    p_total_circle = interp(points)

    # Incident field on the circle
    omega = SOUND_SPEED * WAVE_NUMBER
    p_inc_circle = np.exp(1j * (WAVE_NUMBER * x_circle * math.cos(INCIDENT_ANGLE) +
                                 WAVE_NUMBER * y_circle * math.sin(INCIDENT_ANGLE) - omega * FINAL_TIME))

    # Scattered field
    p_scatt_circle = p_total_circle - p_inc_circle

    # Compute a_n via angular Fourier transform
    n_max = int(KA + 4 * math.sqrt(KA)) + 10
    a_n_estimates = []
    dtheta = 2 * math.pi / n_theta

    for n in range(-n_max, n_max + 1):
        coeff = 0.0 + 0.0j
        for i, th in enumerate(theta_samples):
            coeff += p_scatt_circle[i] * np.exp(-1j * n * th) * dtheta
        Hn = hankel1(n, WAVE_NUMBER * r_circle)
        if abs(Hn) > 1e-15:
            a_n = coeff / (2 * math.pi * (1j ** n) * Hn)
            a_n_estimates.append(abs(a_n) ** 2)

    # σ_total = (2π/k) Σ |a_n|²
    sigma_total = (2 * math.pi / WAVE_NUMBER) * sum(a_n_estimates)

    return {
        "degree": degree,
        "nx": nx,
        "ny": ny,
        "sigma_total": float(sigma_total),
        "note": "Solver uses periodic BC without rigid cylinder BC or PML. "
                "Results are not physically meaningful for scattering.",
    }


def main():
    """Run the cylinder scattering benchmark."""
    print("=" * 70)
    print("Benchmark: DG-ACOUSTIC-CYL-SCATTER-2D")
    print("2D time-harmonic acoustic Mie scattering by a rigid cylinder")
    print("=" * 70)

    # Step 1: Compute exact reference
    print("\n[1/4] Computing exact reference (Mie series)...")
    sigma_exact = compute_exact_reference(KA, RADIUS)
    print(f"  ka = {KA}, radius = {RADIUS}")
    print(f"  k = {WAVE_NUMBER}")
    print(f"  σ_total (exact) = {sigma_exact:.10f}")

    # Step 2: Run simulations for each (degree, ncells) combination
    print("\n[2/4] Running DG simulations...")
    results = []
    for degree in DEGREES:
        for ncells in NCELLS_LIST:
            print(f"\n  Running: degree={degree}, ncells={ncells}x{ncells}...", end=" ", flush=True)
            t0 = time.time()

            try:
                result = run_simulation(ncells, ncells, degree)
                extracted = extract_cross_section_from_result(result, degree)
                elapsed = time.time() - t0
                extracted["elapsed_s"] = elapsed
                results.append(extracted)
                print(f"done ({elapsed:.1f}s)")
            except Exception as e:
                elapsed = time.time() - t0
                print(f"FAILED ({elapsed:.1f}s): {e}")
                results.append({
                    "degree": degree,
                    "nx": ncells,
                    "ny": ncells,
                    "sigma_total": None,
                    "error": str(e),
                    "elapsed_s": elapsed,
                    "note": "Simulation failed",
                })

    # Step 3: Compare with reference
    print("\n[3/4] Comparing with exact reference...")
    print(f"  {'Degree':>6} {'Cells':>8} {'σ_got':>14} {'σ_ref':>14} {'rel_err':>10} {'PASS/FAIL':>10}")
    print(f"  {'':>6} {'':>8} {'':>14} {'{:.10f}'.format(sigma_exact):>14} {'':>10} {'':>10}")
    print("  " + "-" * 66)

    verdicts = []
    for r in results:
        if r["sigma_total"] is not None:
            rel_err = abs(r["sigma_total"] - sigma_exact) / sigma_exact
            passed = rel_err <= REL_TOL
            verdict = "PASS" if passed else "FAIL"
            verdicts.append({
                "degree": r["degree"],
                "ncells": r["nx"],
                "sigma_got": r["sigma_total"],
                "sigma_ref": sigma_exact,
                "rel_error": rel_err,
                "tolerance": REL_TOL,
                "passed": passed,
                "verdict": verdict,
            })
            print(f"  {r['degree']:>6} {r['nx']:>8} {r['sigma_total']:>14.10f} "
                  f"{sigma_exact:>14.10f} {rel_err:>9.4%} {verdict:>10}")
        else:
            print(f"  {r['degree']:>6} {r['nx']:>8} {'N/A':>14} "
                  f"{sigma_exact:>14.10f} {'N/A':>10} {'FAIL':>10}")
            verdicts.append({
                "degree": r["degree"],
                "ncells": r["nx"],
                "sigma_got": None,
                "sigma_ref": sigma_exact,
                "rel_error": None,
                "tolerance": REL_TOL,
                "passed": False,
                "verdict": "FAIL",
                "error": r.get("error", "Simulation failed"),
            })

    # Step 4: Write results
    print("\n[4/4] Writing results...")

    # Overall verdict
    all_passed = all(v["passed"] for v in verdicts)
    overall_verdict = "PASS" if all_passed else "FAIL"

    results_data = {
        "benchmark": "DG-ACOUSTIC-CYL-SCATTER-2D",
        "exact_reference": {
            "sigma_total": sigma_exact,
            "ka": KA,
            "radius": RADIUS,
            "wave_number": WAVE_NUMBER,
            "source": "Fourier-Bessel (Mie) series: σ_total = (2π/k) Σ |a_n|², a_n = -J_n'(ka)/H_n'^(1)(ka)",
            "reference": "Morse & Feshbach (1953), Methods of Theoretical Physics II, Ch. 13",
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "relative error of σ_total vs exact Mie series",
        },
        "results": verdicts,
        "overall_verdict": overall_verdict,
        "simulation_notes": {
            "solver": "tensordg.acoustics.solve_acoustic_2d",
            "bc": "periodic (no rigid cylinder BC or PML implemented)",
            "limitation": "The current 2D acoustic solver does not support:\n"
                          "  1. Rigid cylinder boundary condition (dp/dr=0 at r=a)\n"
                          "  2. PML or absorbing boundary conditions\n"
                          "  3. Time-harmonic (continuous wave) source\n"
                          "As a result, the extracted cross-sections are not physically\n"
                          "meaningful for the scattering problem. This is a known\n"
                          "capability gap in TensorDG.",
            "friction": "Missing PML support and rigid BC in 2D acoustic solver",
        },
    }

    with open(RESULTS_FILE, "w") as f:
        json.dump(results_data, f, indent=2)

    print(f"\nResults written to {RESULTS_FILE}")
    print(f"Overall verdict: {overall_verdict}")

    # Also write a simple verdict for the benchmark runner
    verdict_data = {
        "mission_id": 35129,
        "round": 2,
        "verdict": overall_verdict,
        "ref": {
            "sigma_total": sigma_exact,
            "source": "Fourier-Bessel (Mie) series",
            "reference": "Morse & Feshbach (1953), Ch. 13",
        },
        "got": {
            "results": [{
                "degree": v["degree"],
                "ncells": v["ncells"],
                "sigma_total": v["sigma_got"],
                "rel_error": v["rel_error"],
            } for v in verdicts],
        },
        "rel_error": {v["degree"]: v["rel_error"] for v in verdicts},
        "tolerance": {"rel_tol": REL_TOL, "quantity": "relative error of sigma_total"},
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-ACOUSTIC-CYL-SCATTER-2D/run.py",
        "artifacts": [str(RESULTS_FILE)],
        "notes": (
            f"FAIL: The TensorDG 2D acoustic solver lacks PML and rigid cylinder BC. "
            f"Without these, the scattering cross-section cannot be correctly computed. "
            f"Exact reference σ_total = {sigma_exact:.10f}. "
            f"Simulation results are not physically meaningful due to missing physics."
        ),
    }

    verdict_file = BASE_DIR / "verdict.json"
    with open(verdict_file, "w") as f:
        json.dump(verdict_data, f, indent=2)

    print(f"Verdict written to {verdict_file}")

    return overall_verdict


if __name__ == "__main__":
    verdict = main()
    sys.exit(0 if verdict == "PASS" else 1)
