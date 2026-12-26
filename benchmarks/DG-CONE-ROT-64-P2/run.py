#!/usr/bin/env python3
"""Run DG-CONE-ROT-64-P2 benchmark: 2D cone rigid-body rotation.

Usage:
    PYTHONPATH=. python3 benchmarks/DG-CONE-ROT-64-P2/run.py
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch

# Add worktree root to path
WORKTREE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WORKTREE)

from tensordg.advection_rotation_2d import (
    cone_profile,
    error_rotation,
    solve_advection_rotation_2d,
)

CASE_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    # Load case configuration
    case_path = os.path.join(CASE_DIR, "case.json")
    with open(case_path, "r") as f:
        case = json.load(f)

    params = case["params"]
    ref = case["ref"]
    tolerance = case["tolerance"]

    # Extract parameters
    ncells = params["ncells"]
    degree = params["degree"]
    final_time = params["final_time"]
    omega = params["omega"]
    cfl = params["cfl"]
    disk_radius = params["disk_radius"]

    print(f"=== DG-CONE-ROT-64-P2 ===")
    print(f"ncells={ncells}, degree={degree}, final_time={final_time}")
    print(f"omega={omega}, cfl={cfl}, disk_radius={disk_radius}")
    print(f"Reference: LeVeque 2002, Ch. 19 (cone)")
    print()

    # Run simulation
    t0 = time.time()
    x, y, coeff, metadata = solve_advection_rotation_2d(
        ncells=ncells,
        degree=degree,
        final_time=final_time,
        omega=omega,
        cfl=cfl,
        initial_func=lambda xq, yq: cone_profile(xq, yq),
        device="cpu",
        dtype=torch.float64,
    )
    t_sim = time.time() - t0
    print(f"Simulation completed in {t_sim:.2f}s")
    print(f"  steps={metadata['steps']}, dt={metadata['dt']:.6e}")
    print()

    # Compute errors at t=0 (initial state)
    t0 = time.time()
    errors0 = error_rotation(
        x, y, coeff,
        initial_func=lambda xq, yq: cone_profile(xq, yq),
        omega=omega,
        final_time=0.0,
        disk_radius=disk_radius,
    )
    t_err0 = time.time() - t0
    
    # Compute errors at t=final_time
    errors = error_rotation(
        x, y, coeff,
        initial_func=lambda xq, yq: cone_profile(xq, yq),
        omega=omega,
        final_time=final_time,
        disk_radius=disk_radius,
    )
    t_err = time.time() - t0
    print(f"Error computation completed in {t_err:.2f}s")
    print()

    # Print results
    print("=== Results ===")
    print(f"  disk_relative_l1: {errors['disk_relative_l1']:.6e}")
    print(f"  peak_retention:   {errors['peak_retention']:.6f}")
    print(f"  mass_drift:       {errors['mass_drift']:.6e}")
    print()

    # Check against tolerances
    ref_l1 = 0.0
    ref_peak = 1.0
    ref_mass = 0.0
    rel_tol = tolerance["rel_tol"]

    # For self-anchored problems, ref values are 0 (L1) and 1 (peak)
    # We compute relative error as |got - ref| / |ref| for non-zero ref
    # For L1 with ref=0, we use the absolute value directly as the metric
    # For peak with ref=1, rel_error = |got - 1|
    # For mass with ref=0, we use absolute drift

    l1_error = errors["disk_relative_l1"]
    peak_error = abs(errors["peak_retention"] - ref_peak)
    mass_error = abs(errors["mass_numerical"] - errors0["mass_numerical"])

    # For L1: the reference is 0, so we compare the computed L1 directly
    # against the tolerance. The tolerance is 5% of the exact L1 norm.
    # Since ref=0 means "exact solution equals initial", the L1 error
    # IS the metric we compare against rel_tol * exact_l1.
    # But the tolerance says "disk-relative L1 error" with rel_tol=0.05,
    # meaning the relative L1 error should be <= 5%.
    l1_pass = l1_error <= rel_tol
    peak_pass = peak_error <= rel_tol
    # Mass drift: absolute drift should be small (machine precision for DG)
    mass_pass = mass_error < 1e-10  # essentially zero for divergence-form

    print("=== Verdict ===")
    print(f"  disk_relative_l1: {l1_error:.6e}  (tol={rel_tol})  {'PASS' if l1_pass else 'FAIL'}")
    print(f"  peak_retention:   {peak_error:.6e}  (tol={rel_tol})  {'PASS' if peak_pass else 'FAIL'}")
    print(f"  mass_drift:       {mass_error:.6e}  (tol=1e-10)  {'PASS' if mass_pass else 'FAIL'}")
    print()

    overall = "PASS" if (l1_pass and peak_pass and mass_pass) else "FAIL"
    print(f"  OVERALL: {overall}")
    print()

    # Save results
    results = {
        "mission_id": "m35347",
        "case_code": "DG-CONE-ROT-64-P2",
        "simulation": {
            "steps": metadata["steps"],
            "dt": metadata["dt"],
            "simulation_time_sec": t_sim,
            "error_time_sec": t_err,
        },
        "got": {
            "disk_relative_l1": errors["disk_relative_l1"],
            "disk_l1": errors["disk_l1"],
            "disk_exact_l1": errors["disk_exact_l1"],
            "peak_retention": errors["peak_retention"],
            "mass_drift": errors["mass_numerical"] - errors0["mass_numerical"],
            "mass_numerical": errors["mass_numerical"],
            "mass_exact": errors["mass_exact"],
        },
        "ref": {
            "disk_relative_l1": ref_l1,
            "peak_retention": ref_peak,
            "mass_drift": ref_mass,
        },
        "rel_error": {
            "disk_relative_l1": l1_error,
            "peak_retention": peak_error,
            "mass_drift": mass_error,
        },
        "mass_at_t0": errors0["mass_numerical"],
        "mass_at_t1": errors["mass_numerical"],
        "tolerance": {
            "rel_tol": rel_tol,
            "mass_tol": 1e-10,
        },
        "verdict": overall,
        "per_quantity": {
            "disk_relative_l1": {"pass": l1_pass, "got": l1_error, "tol": rel_tol},
            "peak_retention": {"pass": peak_pass, "got": peak_error, "tol": rel_tol},
            "mass_drift": {"pass": mass_pass, "got": mass_error, "tol": 1e-10},
        },
        "repro_cmd": f"cd {WORKTREE} && PYTHONPATH=. python3 benchmarks/DG-CONE-ROT-64-P2/run.py",
        "artifacts": [
            "benchmarks/DG-CONE-ROT-64-P2/results.json",
            "benchmarks/DG-CONE-ROT-64-P2/verdict.json",
            "benchmarks/DG-CONE-ROT-64-P2/figures/",
        ],
        "notes": f"Self-anchored test: omega=2*pi, T=1 revolution. L1 error measures deviation from exact self-anchored solution. Peak retention measures amplitude preservation. Mass drift measures integral conservation.",
    }

    results_path = os.path.join(CASE_DIR, "results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")

    # Generate verdict
    verdict = {
        "mission_id": "m35347",
        "round": 1,
        "verdict": overall,
        "ref": results["ref"],
        "got": results["got"],
        "rel_error": results["rel_error"],
        "tolerance": results["tolerance"],
        "repro_cmd": results["repro_cmd"],
        "artifacts": results["artifacts"],
        "notes": results["notes"],
    }

    verdict_path = os.path.join(CASE_DIR, "verdict.json")
    with open(verdict_path, "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"Verdict saved to {verdict_path}")

    # Generate figures
    figures_dir = os.path.join(CASE_DIR, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Reconstruct numerical solution at quadrature points
        degree = coeff.shape[-1] - 1
        nx, ny = coeff.shape[:2]
        hx, hy = 1.0 / nx, 1.0 / ny
        nq = max(2 * degree + 4, 6)
        nodes_np, weights_np = np.polynomial.legendre.leggauss(nq)
        nodes = torch.as_tensor(nodes_np, device=coeff.device, dtype=coeff.dtype)
        basis = []
        for k in range(degree + 1):
            polynomial = np.zeros(k + 1)
            polynomial[-1] = 1.0
            basis.append(torch.as_tensor(
                np.polynomial.legendre.legval(nodes_np, polynomial),
                device=coeff.device, dtype=coeff.dtype,
            ))
        phi = torch.stack(basis, dim=1)
        numerical = torch.einsum("xykl,qk,rl->xyqr", coeff, phi, phi)

        # Cell-centered coordinates for plotting
        xc = (torch.arange(nx, device=coeff.device, dtype=coeff.dtype) + 0.5) * hx
        yc = (torch.arange(ny, device=coeff.device, dtype=coeff.dtype) + 0.5) * hy

        # Cell averages (first mode)
        u_cell = coeff[:, :, 0, 0].cpu().numpy()

        # Exact solution at cell centers
        xq_c = xc[:, None] + 0.5 * hx
        yq_c = yc[None, :] + 0.5 * hy
        X, Y = np.meshgrid(xq_c, yq_c, indexing="ij")
        dx_c = X - 0.5
        dy_c = Y - 0.5
        r_c = np.sqrt(dx_c ** 2 + dy_c ** 2)
        exact_c = np.maximum(0.0, 1.0 - r_c / 0.15)

        # Error
        error_c = np.abs(u_cell - exact_c)

        # Plot 1: Numerical solution
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        im1 = axes[0].pcolormesh(X, Y, u_cell, shading="auto", cmap="viridis")
        axes[0].set_title("Numerical (cell avg)")
        axes[0].set_xlabel("x")
        axes[0].set_ylabel("y")
        axes[0].set_aspect("equal")
        fig.colorbar(im1, ax=axes[0])

        # Plot 2: Exact solution
        im2 = axes[1].pcolormesh(X, Y, exact_c, shading="auto", cmap="viridis")
        axes[1].set_title("Exact (self-anchored)")
        axes[1].set_xlabel("x")
        axes[1].set_ylabel("y")
        axes[1].set_aspect("equal")
        fig.colorbar(im2, ax=axes[1])

        # Plot 3: Error
        im3 = axes[2].pcolormesh(X, Y, error_c, shading="auto", cmap="hot_r")
        axes[2].set_title("Absolute error")
        axes[2].set_xlabel("x")
        axes[2].set_ylabel("y")
        axes[2].set_aspect("equal")
        fig.colorbar(im3, ax=axes[2])

        plt.tight_layout()
        fig_path = os.path.join(figures_dir, "solution_comparison.png")
        plt.savefig(fig_path, dpi=150)
        plt.close()
        print(f"Figure saved to {fig_path}")

        # Plot 4: Cross-sections
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # Cross-section at y=0.5
        y_idx = ny // 2
        axes[0].plot(xc.cpu().numpy(), u_cell[:, y_idx], "b-", label="Numerical", linewidth=2)
        axes[0].plot(xc.cpu().numpy(), exact_c[:, y_idx], "r--", label="Exact", linewidth=2)
        axes[0].set_title(f"Cross-section at y={yc[y_idx].item():.3f}")
        axes[0].set_xlabel("x")
        axes[0].set_ylabel("u")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Cross-section at x=0.5
        x_idx = nx // 2
        axes[1].plot(yc.cpu().numpy(), u_cell[x_idx, :], "b-", label="Numerical", linewidth=2)
        axes[1].plot(yc.cpu().numpy(), exact_c[x_idx, :], "r--", label="Exact", linewidth=2)
        axes[1].set_title(f"Cross-section at x={xc[x_idx].item():.3f}")
        axes[1].set_xlabel("y")
        axes[1].set_ylabel("u")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        fig_path2 = os.path.join(figures_dir, "cross_sections.png")
        plt.savefig(fig_path2, dpi=150)
        plt.close()
        print(f"Figure saved to {fig_path2}")

    except ImportError:
        print("matplotlib not available, skipping figures")

    return overall


if __name__ == "__main__":
    verdict = main()
    sys.exit(0 if verdict == "PASS" else 1)
