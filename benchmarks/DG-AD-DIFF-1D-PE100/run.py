#!/usr/bin/env python3
"""Benchmark runner for DG-AD-DIFF-1D-PE100.

Runs the 1D advection-diffusion steady-state case with Pe=100, 20 cells, P2,
on a boundary-layer-adapted (Shishkin-type) mesh, and compares the DG solution
against the exact exponential boundary layer.

The Pe=100 layer has thickness O(1/Pe)=0.01 at the outflow boundary x=1; a
uniform 20-cell mesh (h=0.05) leaves it under-resolved (relative L2 error
~29%, round-1 FAIL).  The case therefore uses the standard Shishkin grading
for singular-perturbation problems (Roos, Stynes & Tobiska, *Robust Numerical
Methods for Singularly Perturbed Differential Equations*, Ch. 1): 10 coarse
cells on [0, 1-sigma] where the solution is exponentially small, and 10 fine
cells of size ~2*sigma/20 on the O(eps) layer, with
sigma = min(1/2, C*eps*ln(N)), eps = 1/Pe, C = 2.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Ensure tensordg package is importable (worktree root)
_worktree_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_worktree_root))

from tensordg.advection_diffusion_1d import (
    solve_advection_diffusion_1d,
    advection_diffusion_error,
    exact_solution,
    sample_solution,
    boundary_layer_mesh,
)


def shishkin_edges(ncells: int, peclet: float, C: float = 2.0) -> list[float]:
    """Shishkin-type boundary-layer-adapted mesh (alias of the solver helper)."""
    return boundary_layer_mesh(ncells, peclet, C=C)


def _face_value(coeff: torch.Tensor, cell: int, side: int) -> float:
    """Evaluate the modal solution at a cell face (side=-1 left, +1 right)."""
    return float(
        sum(
            coeff[cell, k] * ((-1.0) ** k if side < 0 else 1.0)
            for k in range(coeff.shape[1])
        )
    )


def run_case(
    peclet: float = 100.0,
    ncells: int = 20,
    degree: int = 2,
    speed: float = 1.0,
    left_value: float = 0.0,
    right_value: float = 1.0,
    penalty: float = 20.0,
    mesh: str = "shishkin",
) -> dict:
    """Run the benchmark case and return results dict.

    ``mesh`` selects the cell distribution: ``"shishkin"`` (boundary-layer
    adapted, the benchmark configuration) or ``"uniform"`` (round-1 control).
    """
    t0 = time.time()

    if mesh == "shishkin":
        cell_edges = torch.tensor(
            shishkin_edges(ncells, peclet), dtype=torch.float64,
        )
    elif mesh == "uniform":
        cell_edges = None
    else:
        raise ValueError(f"unknown mesh: {mesh!r}")

    # Solve
    centers, coeff, meta = solve_advection_diffusion_1d(
        ncells=ncells,
        degree=degree,
        peclet=peclet,
        speed=speed,
        left_value=left_value,
        right_value=right_value,
        penalty=penalty,
        cell_edges=cell_edges,
    )

    # Compute L2 error
    err = advection_diffusion_error(
        centers, coeff, peclet=peclet,
        speed=speed, left_value=left_value, right_value=right_value,
        cell_edges=cell_edges,
    )

    # Sample solution for plotting
    x_num, u_num = sample_solution(centers, coeff, samples_per_cell=16, cell_edges=cell_edges)
    x_exact = x_num
    u_exact = exact_solution(x_exact, peclet, speed, left_value, right_value)

    # Pointwise max error
    max_err = float(torch.max(torch.abs(u_num - u_exact)).item())

    # Boundary values: evaluate the modal solution at the physical faces
    u_left_num = _face_value(coeff, 0, -1)
    u_right_num = _face_value(coeff, ncells - 1, +1)

    # Cell-size statistics for the adapted mesh
    widths = torch.diff(cell_edges) if cell_edges is not None else torch.full((ncells,), 1.0 / ncells)
    h_min = float(widths.min().item())
    h_max = float(widths.max().item())

    elapsed = time.time() - t0

    return {
        "meta": {
            "ncells": ncells,
            "degree": degree,
            "dofs": meta["dofs"],
            "h": meta["h"] if meta["h"] is not None else 1.0 / ncells,
            "h_min": h_min,
            "h_max": h_max,
            "mesh": mesh,
            "peclet": peclet,
            "speed": speed,
            "penalty": penalty,
            "elapsed_s": round(elapsed, 3),
        },
        "errors": {
            "absolute_l2": err["absolute_l2"],
            "exact_l2": err["exact_l2"],
            "relative_l2": err["relative_l2"],
            "max_pointwise": max_err,
        },
        "boundary": {
            "u_left_exact": left_value,
            "u_right_exact": right_value,
            "u_left_num": u_left_num,
            "u_right_num": u_right_num,
        },
        "solution": {
            "x": x_num.tolist(),
            "u_num": u_num.tolist(),
            "u_exact": u_exact.tolist(),
        },
    }


def main():
    output_dir = Path(__file__).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Benchmark: DG-AD-DIFF-1D-PE100")
    print("=" * 70)

    # Run case (boundary-layer-adapted mesh)
    results = run_case(
        peclet=100.0,
        ncells=20,
        degree=2,
        speed=1.0,
        left_value=0.0,
        right_value=1.0,
        penalty=20.0,
        mesh="shishkin",
    )

    meta = results["meta"]
    errors = results["errors"]

    print(f"\nConfiguration:")
    print(f"  Peclet number:    {meta['peclet']}")
    print(f"  Cells:            {meta['ncells']}")
    print(f"  Polynomial degree: P{meta['degree']}")
    print(f"  DOFs:             {meta['dofs']}")
    print(f"  Mesh:             {meta['mesh']} (h_min={meta['h_min']:.6f}, h_max={meta['h_max']:.6f})")
    print(f"  Scheme:           upwind DG + SIPG")

    print(f"\nResults:")
    print(f"  Absolute L2 error:  {errors['absolute_l2']:.6e}")
    print(f"  Exact L2 norm:      {errors['exact_l2']:.6e}")
    print(f"  Relative L2 error:  {errors['relative_l2']:.6e}")
    print(f"  Max pointwise err:  {errors['max_pointwise']:.6e}")
    print(f"  Wall time:          {meta['elapsed_s']:.3f} s")

    print(f"\nBoundary values:")
    print(f"  u(0) exact={results['boundary']['u_left_exact']}, num={results['boundary']['u_left_num']:.6e}")
    print(f"  u(1) exact={results['boundary']['u_right_exact']}, num={results['boundary']['u_right_num']:.6e}")

    # Verdict
    rel_tol = 0.02
    rel_err = errors["relative_l2"]
    passed = rel_err <= rel_tol
    verdict = "PASS" if passed else "FAIL"

    print(f"\nVerdict: {verdict}")
    print(f"  Relative L2 error: {rel_err:.6e}")
    print(f"  Tolerance:         {rel_tol}")
    print(f"  Pass:              {passed}")

    # Write results.json
    results_path = output_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults written to: {results_path}")

    # Write verdict.json
    verdict_data = {
        "mission_id": "m30535",
        "round": 2,
        "verdict": verdict,
        "ref": {
            "unit": "relative",
            "value": 0.0,
            "source": "Exact solution u(x) = (exp(Pe*x) - 1) / (exp(Pe) - 1)",
            "locator": "Standard advection-diffusion textbook",
            "quantity": "L2_error_u",
        },
        "got": {
            "absolute_l2": errors["absolute_l2"],
            "exact_l2": errors["exact_l2"],
            "relative_l2": errors["relative_l2"],
            "max_pointwise": errors["max_pointwise"],
        },
        "rel_error": {
            "L2_error_u": errors["relative_l2"],
        },
        "tolerance": {
            "rel_tol": rel_tol,
            "quantity": "L2_error_u",
        },
        "repro_cmd": "python benchmarks/DG-AD-DIFF-1D-PE100/run.py",
        "artifacts": [
            str(results_path.relative_to(output_dir.parent.parent)),
        ],
        "notes": (
            f"Pe={meta['peclet']}, {meta['ncells']} cells, P{meta['degree']}, "
            f"upwind DG + SIPG, penalty={meta['penalty']}, "
            f"mesh={meta['mesh']} (h_min={meta['h_min']:.6f}, h_max={meta['h_max']:.6f}). "
            f"Wall time: {meta['elapsed_s']}s. "
            f"Boundary values u(0)={results['boundary']['u_left_num']:.3e}, "
            f"u(1)={results['boundary']['u_right_num']:.3e}."
        ),
    }

    verdict_path = output_dir / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump(verdict_data, f, indent=2)
    print(f"Verdict written to: {verdict_path}")

    # Generate plots
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Solution comparison
        x = np.array(results["solution"]["x"])
        u_num = np.array(results["solution"]["u_num"])
        u_exact = np.array(results["solution"]["u_exact"])

        ax1.plot(x, u_exact, "k-", linewidth=2, label="Exact")
        ax1.plot(x, u_num, "r--", linewidth=2, label=f"DG P{meta['degree']}, {meta['ncells']} cells ({meta['mesh']})")
        ax1.set_xlabel("x", fontsize=12)
        ax1.set_ylabel("u(x)", fontsize=12)
        ax1.set_title(f"Solution Profile (Pe={meta['peclet']})", fontsize=14)
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=11)

        # Error distribution
        error = np.abs(u_num - u_exact)
        ax2.semilogy(x, error + 1e-16, "b-", linewidth=1.5)
        ax2.set_xlabel("x", fontsize=12)
        ax2.set_ylabel("|u_h - u_exact|", fontsize=12)
        ax2.set_title("Pointwise Error Distribution", fontsize=14)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = output_dir / "solution_comparison.png"
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Plot written to: {plot_path}")

        # Add plot to verdict artifacts
        verdict_data["artifacts"].append(str(plot_path.relative_to(output_dir.parent.parent)))
        with open(verdict_path, "w") as f:
            json.dump(verdict_data, f, indent=2)

    except Exception as e:
        print(f"Plot generation skipped: {e}")

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
