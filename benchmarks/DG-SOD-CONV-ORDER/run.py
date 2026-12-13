"""1D Sod shock tube convergence-order ladder for TensorDG modal solver.

Measures design-order convergence (EOC = p+1) in smooth regions for P1-P3.
Uses a highly refined numerical solution as reference.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

# Ensure tensordg is importable
# When run from stage_dir, the working directory is the root of the stage_dir.
# The benchmarks directory is benchmarks/DG-SOD-CONV-ORDER/run.py
# So the parent of the parent is the root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from tensordg.euler_dg_1d import solve_euler_dg_1d
from tensordg.euler_1d import solve_riemann

# Global reference solution
_ref_x = None
_ref_u = None


def get_reference_solution(x: torch.Tensor, t: float, ncells_ref: int = 8000) -> torch.Tensor:
    """Get reference solution using a highly refined numerical solver."""
    global _ref_x, _ref_u
    
    # Compute reference solution if not already computed
    if _ref_x is None or t != _ref_x.t:
        # Solve with very fine mesh and accurate wave speeds
        x_ref, fields_ref, meta_ref = solve_riemann(
            left_state=(1.0, 0.0, 1.0),
            right_state=(0.125, 0.0, 0.1),
            ncells=ncells_ref,
            final_time=t,
            diaphragm=0.5,
            domain=(0.0, 1.0),
            cfl=0.4,
            flux="hllc",
            hllc_wave_speed="toro_iter",
            device=x.device,
            dtype=x.dtype,
        )
        _ref_x = x_ref
        _ref_u = fields_ref["conservative"]
    
    # Interpolate to the target grid
    # Since the reference solution is on a uniform grid, we can use linear interpolation
    u_ref = _ref_u
    
    # Find the indices of the target points in the reference grid
    indices = torch.searchsorted(_ref_x, x)
    indices = torch.clamp(indices, 0, len(_ref_x) - 1)
    
    # Use the value at the nearest point
    u_target = u_ref[indices]
    
    return u_target


def evaluate_at_cell_centers(coeff: torch.Tensor, degree: int) -> torch.Tensor:
    """Evaluate the DG polynomial at cell centers (x=0 in reference element).
    
    For Legendre basis:
    P_0(0) = 1
    P_1(0) = 0
    P_2(0) = -0.5
    P_3(0) = 0
    """
    values = coeff[:, 0:1].clone()  # Start with cell average
    if degree >= 2:
        values += coeff[:, 2:3] * (-0.5)
    # P_1(0) = 0, P_3(0) = 0, so no contribution from modes 1 and 3
    return values


def compute_smooth_region_error(x: torch.Tensor, u_num: torch.Tensor, t: float, smooth_regions: list) -> float:
    """Compute relative L2 error in smooth regions."""
    u_exact = get_reference_solution(x, t)
    
    total_error = 0.0
    total_mass = 0.0
    
    for region in smooth_regions:
        mask = (x >= region[0]) & (x <= region[1])
        if mask.sum() == 0:
            continue
        
        x_region = x[mask]
        u_num_region = u_num[mask]
        u_exact_region = u_exact[mask]
        
        # Relative error per cell
        error = torch.sqrt(torch.sum((u_num_region - u_exact_region) ** 2))
        norm = torch.sqrt(torch.sum(u_exact_region ** 2))
        
        if norm > 0:
            total_error += (error / norm) ** 2
            total_mass += mask.sum().item()
    
    return math.sqrt(total_error / total_mass) if total_mass > 0 else float('inf')


def run_benchmark(degrees: list, ncells_list: list, final_time: float, cfl: float, device: str = "cpu"):
    """Run the convergence-order ladder."""
    results = {}
    
    for p in degrees:
        results[str(p)] = {"ncells": [], "errors": [], "eoc": None}
        
        for ncells in ncells_list:
            print(f"Running P{p}, ncells={ncells}...")
            
            # Run DG solver
            x, coeff, meta = solve_euler_dg_1d(
                left_state=(1.0, 0.0, 1.0),
                right_state=(0.125, 0.0, 0.1),
                ncells=ncells,
                degree=p,
                final_time=final_time,
                cfl=cfl,
                device=device,
                positivity="scale",
                limiter=None,
            )
            
            # Evaluate at cell centers
            u_num = evaluate_at_cell_centers(coeff, p)
            
            # Compute error in smooth regions
            # Smooth regions are chosen to avoid waves at t=0.2
            # Left star: 0.2634 < x < 0.6796
            # Right star: 0.6796 < x < 0.8196
            # Right state: x > 0.8196
            smooth_regions = [(0.3, 0.6), (0.85, 1.0)]
            error = compute_smooth_region_error(x, u_num, final_time, smooth_regions)
            
            results[str(p)]["ncells"].append(ncells)
            results[str(p)]["errors"].append(error)
            print(f"  Error: {error:.6e}")
        
        # Compute EOC
        errors = results[str(p)]["errors"]
        ncells = results[str(p)]["ncells"]
        if len(errors) >= 2:
            # Linear regression on log-log scale
            log_h = np.log([1.0 / n for n in ncells])
            log_e = np.log(errors)
            slope = np.polyfit(log_h, log_e, 1)[0]
            results[str(p)]["eoc"] = float(slope)
            print(f"  EOC: {slope:.4f} (expected {p+1})")
    
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degrees", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--ncells", type=int, nargs="+", default=[100, 200, 400, 800])
    parser.add_argument("--final-time", type=float, default=0.2)
    parser.add_argument("--cfl", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--json", type=str, default="benchmarks/DG-SOD-CONV-ORDER/results.json")
    args = parser.parse_args()
    
    results = run_benchmark(args.degrees, args.ncells, args.final_time, args.cfl, args.device)
    
    # Save results
    output_path = Path(args.json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to {output_path}")
    
    # Check pass/fail
    all_pass = True
    for p in args.degrees:
        eoc = results[str(p)]["eoc"]
        expected = p + 1
        if eoc is not None:
            if abs(eoc - expected) > 0.2:
                all_pass = False
                print(f"FAIL: P{p} EOC={eoc:.4f} (expected {expected})")
            else:
                print(f"PASS: P{p} EOC={eoc:.4f} (expected {expected})")
    
    return 0 if all_pass else 1


if __name__ == "__main__":
    exit(main())
