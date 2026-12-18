#!/usr/bin/env python3
"""Benchmark runner for DG-ADVECT-2D-FLOWER.

Runs a 2D rigid-body rotation of a 6-petal flower profile using TensorDG's
DGAdvection2D solver and computes L2 error and mass conservation error at T=1.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

# Ensure TensorDG is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tensordg.advection_2d_var import DGAdvection2D, solid_body_rotation


def flower_profile(x, y, t=0.0):
    """LeVeque 6-petal flower profile.
    
    u = 0.5 * (1 + cos(pi * r / 0.5)) * (1 + 0.5 * cos(6 * theta))
    for r <= 0.5, else 0.
    r = sqrt((x-0.5)^2 + (y-0.5)^2)
    theta = atan2(y-0.5, x-0.5)
    """
    del t
    x0, y0 = 0.5, 0.5
    r = torch.sqrt((x - x0) ** 2 + (y - y0) ** 2)
    theta = torch.atan2(y - y0, x - x0)
    # Use torch.where for conditional
    mask = r <= 0.5
    u = torch.where(
        mask,
        0.5 * (1.0 + torch.cos(math.pi * r / 0.5)) * (1.0 + 0.5 * torch.cos(6.0 * theta)),
        0.0
    )
    return u


def exact_solution(x, y, t):
    """Exact solution at time t under solid-body rotation.
    
    The profile rotates rigidly. We compute the pre-rotated coordinates.
    """
    omega = 2.0 * math.pi
    x0, y0 = 0.5, 0.5
    theta = omega * t
    c, s = math.cos(theta), math.sin(theta)
    # Inverse rotation: (x', y') = R(-theta) * (x - x0, y - y0) + (x0, y0)
    xs = x0 + c * (x - x0) + s * (y - y0)
    ys = y0 - s * (x - x0) + c * (y - y0)
    return flower_profile(xs, ys, 0.0)


def main():
    parser = argparse.ArgumentParser(description="Run DG-ADVECT-2D-FLOWER benchmark")
    parser.add_argument("--cells", type=int, default=100, help="Number of cells per direction")
    parser.add_argument("--degree", type=int, default=2, help="Polynomial degree")
    parser.add_argument("--cfl", type=float, default=0.5, help="CFL number")
    parser.add_argument("--t", type=float, default=1.0, help="Final time")
    parser.add_argument("--json", type=str, default="results.json", help="Output JSON file")
    args = parser.parse_args()

    print(f"Running DG-ADVECT-2D-FLOWER: cells={args.cells}, degree={args.degree}, cfl={args.cfl}, t_end={args.t}")

    # Initialize solver
    solver = DGAdvection2D(
        degree=args.degree,
        ncells=args.cells,
        device="cpu",
        dtype=torch.float64
    )

    # Velocity field
    velocity = solid_body_rotation(omega=2.0 * math.pi, center=(0.5, 0.5))

    # Project initial condition
    coeff = solver.project(flower_profile, t=0.0)

    # Solve
    result = solver.solve(
        coeff,
        velocity,
        final_time=args.t,
        cfl=args.cfl,
        record_mass=True
    )

    final_coeff = result["coeff"]
    meta = result["meta"]

    # Compute errors
    l2_err = solver.l2_error(final_coeff, exact_solution, t=args.t)
    mass_err = {
        "absolute": meta["mass_drift_abs"],
        "relative": meta["mass_drift_rel"]
    }

    # Print results
    print(f"Relative L2 Error: {l2_err['relative_l2']:.6e}")
    print(f"Mass Drift (abs): {mass_err['absolute']:.6e}")
    print(f"Mass Drift (rel): {mass_err['relative']:.6e}")

    # Save results
    results = {
        "case": "DG-ADVECT-2D-FLOWER",
        "params": {
            "cells": args.cells,
            "degree": args.degree,
            "cfl": args.cfl,
            "t_end": args.t
        },
        "results": {
            "relative_l2_error": l2_err["relative_l2"],
            "absolute_l2_error": l2_err["absolute_l2"],
            "reference_l2_error": l2_err["reference_l2"],
            "mass_drift_abs": mass_err["absolute"],
            "mass_drift_rel": mass_err["relative"]
        },
        "meta": meta
    }

    output_path = Path(args.json)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to {output_path}")

    return results


if __name__ == "__main__":
    main()
