#!/usr/bin/env python3
"""DG-ADVECT-1D-CONSERVE benchmark runner.

Runs 1D periodic linear advection on TensorDG and computes:
  - mass_error: absolute mass conservation error
  - L2_rel_err: relative L2 error after one full period

Usage:
    python benchmarks/DG-ADVECT-1D-CONSERVE/run.py [--grid N] [--P deg] [--CFL c] [--T t]
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

# Ensure the work tree's tensordg is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tensordg.advection_1d import solve_advection, l2_error, _sine


def compute_mass(centers: torch.Tensor, coeff: torch.Tensor, h: float,
                 degree: int, device: torch.device, dtype: torch.dtype) -> float:
    """Compute integral of u_h over [0,1] using Gauss-Legendre quadrature."""
    nq = max(2 * degree + 3, 4)
    xq_np, wq_np = np.polynomial.legendre.leggauss(nq)
    xq = torch.as_tensor(xq_np, device=device, dtype=dtype)
    wq = torch.as_tensor(wq_np, device=device, dtype=dtype)

    # Build Legendre basis at quadrature points
    phi_vals = []
    for k in range(degree + 1):
        c_leg = np.zeros(k + 1)
        c_leg[-1] = 1.0
        phi_vals.append(torch.as_tensor(
            np.polynomial.legendre.legval(xq_np, c_leg),
            device=device, dtype=dtype))
    phi = torch.stack(phi_vals, dim=1)  # [nq, degree+1]

    mass = 0.0
    for c in range(centers.numel()):
        uh = coeff[c] @ phi.T  # [nq]
        mass += 0.5 * h * torch.sum(wq * uh)
    return float(mass)


def compute_l2_norm_u0(centers: torch.Tensor, h: float,
                       degree: int, device: torch.device, dtype: torch.dtype) -> float:
    """Compute ||u(0)||_2 = sqrt(integral sin^2(2*pi*x) dx) = sqrt(0.5)."""
    # Analytic: integral_0^1 sin^2(2*pi*x) dx = 0.5
    return math.sqrt(0.5)


def run_benchmark(ncells: int = 200, degree: int = 2, final_time: float = 1.0,
                  speed: float = 1.0, cfl: float = 0.5,
                  output_dir: str = None):
    """Run the DG-ADVECT-1D-CONSERVE benchmark."""
    dev = torch.device("cpu")
    dtype = torch.float64

    # Solve
    centers, coeff, meta = solve_advection(
        ncells=ncells, degree=degree, final_time=final_time,
        speed=speed, cfl=cfl, device=str(dev), dtype=dtype)

    h = 1.0 / ncells
    degree = coeff.shape[1] - 1

    # Mass at T=1
    mass_T1 = compute_mass(centers, coeff, h, degree, dev, dtype)

    # Mass at T=0: integral of sin(2*pi*x) over [0,1] = 0 exactly
    mass_T0 = 0.0

    # Absolute mass error
    mass_error = abs(mass_T1 - mass_T0)

    # L2 error
    l2_abs = l2_error(centers, coeff, final_time=final_time, speed=speed)

    # L2 norm of u(0)
    norm_u0 = compute_l2_norm_u0(centers, h, degree, dev, dtype)

    # Relative L2 error
    l2_rel = l2_abs / norm_u0 if norm_u0 > 0 else float("nan")

    # Build results
    results = {
        "ncells": ncells,
        "degree": degree,
        "final_time": final_time,
        "speed": speed,
        "cfl": cfl,
        "dt": meta["dt"],
        "steps": meta["steps"],
        "mass_T0": mass_T0,
        "mass_T1": mass_T1,
        "mass_error": mass_error,
        "l2_abs": l2_abs,
        "norm_u0": norm_u0,
        "l2_rel": l2_rel,
    }

    # Write results.json
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "results.json"), "w") as f:
            json.dump(results, f, indent=2)

    # Print summary
    print(f"=== DG-ADVECT-1D-CONSERVE Benchmark Results ===")
    print(f"  ncells={ncells}, P={degree}, T={final_time}, speed={speed}, CFL={cfl}")
    print(f"  dt={meta['dt']:.6e}, steps={meta['steps']}")
    print(f"  mass_T0 = {mass_T0:.15e}")
    print(f"  mass_T1 = {mass_T1:.15e}")
    print(f"  mass_error (abs) = {mass_error:.15e}")
    print(f"  L2_abs = {l2_abs:.15e}")
    print(f"  ||u(0)||_2 = {norm_u0:.15e}")
    print(f"  L2_rel_err = {l2_rel:.15e}")

    return results


def main():
    parser = argparse.ArgumentParser(description="DG-ADVECT-1D-CONSERVE benchmark")
    parser.add_argument("--grid", type=int, default=200, help="Number of cells")
    parser.add_argument("--P", type=int, default=2, help="Polynomial degree")
    parser.add_argument("--CFL", type=float, default=0.5, help="CFL number")
    parser.add_argument("--T", type=float, default=1.0, help="Final time")
    parser.add_argument("--output", type=str, default=None, help="Output directory")
    args = parser.parse_args()

    results = run_benchmark(
        ncells=args.grid, degree=args.P, final_time=args.T,
        speed=1.0, cfl=args.CFL, output_dir=args.output)

    return results


if __name__ == "__main__":
    main()
