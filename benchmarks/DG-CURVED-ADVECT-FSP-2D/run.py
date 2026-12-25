#!/usr/bin/env python3
"""Benchmark runner for DG-CURVED-ADVECT-FSP-2D.

Runs 2D scalar linear advection on a warped periodic mesh for degrees 1-3
and mesh sizes 8, 16, 32. Computes L2 errors and FSP residuals.
"""
import json
import math
import os
import sys

import numpy as np

# Add the worktree root to the path so we can import tensordg
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tensordg.curved_geometry import (
    warped_periodic_mesh,
    CurvedAdvection,
)

def exact_solution(x, y, final_time, velocity):
    """Exact solution: 1 + sin(2*pi*(x - ax*t)) * sin(2*pi*(y - ay*t))."""
    ax, ay = velocity
    return 1.0 + np.sin(2.0 * math.pi * (x - ax * final_time)) * \
                     np.sin(2.0 * math.pi * (y - ay * final_time))

def run_benchmark():
    """Run the full benchmark suite."""
    # All cases to run
    cases = [
        (1, 8), (1, 16), (1, 32),
        (2, 16), (2, 32),
        (3, 32),
    ]
    
    velocity = (1.0, 1.0)
    final_time = 1.0
    cfl = 0.5
    amplitude = 0.06
    
    results = []
    
    for p, nx in cases:
        ny = nx  # square mesh
        print(f"Running P{p} on {nx}x{ny} mesh...")
        
        # Create the warped periodic mesh
        mesh = warped_periodic_mesh(nx, ny, degree=p, amplitude=amplitude)
        
        # Define velocity function (constant)
        def vel_func(x, y):
            return np.full_like(x, velocity[0]), np.full_like(y, velocity[1])
        
        # Create the advection solver
        solver = CurvedAdvection(mesh, degree=p, velocity=vel_func, cfl=cfl)
        
        # Initialize with the exact solution at t=0
        # The initial condition is 1 + sin(2*pi*x) * sin(2*pi*y)
        def init_func(x, y):
            return 1.0 + np.sin(2.0 * math.pi * x) * np.sin(2.0 * math.pi * y)
        
        U0 = solver.project(init_func)
        
        # Compute stable dt
        dt = solver.stable_dt()
        print(f"  dt = {dt:.6e}, steps = {int(math.ceil(final_time / dt))}")
        
        # Evolve
        U_final, dt_used, nsteps = solver.evolve(U0, final_time, dt)
        
        # Compute L2 error
        def exact_at_T(x, y):
            return exact_solution(x, y, final_time, velocity)
        
        l2_num, l2_den, l2_rel = solver.l2_error(U_final, exact_at_T)
        print(f"  L2 rel error = {l2_rel:.6e}")
        
        # Compute FSP residual
        fsp = solver.free_stream_defect(u0=1.0, steps=200)
        print(f"  FSP u_t_operator = {fsp['u_t_operator']:.6e}")
        
        results.append({
            "degree": p,
            "ncells": nx,
            "l2_relative": l2_rel,
            "l2_absolute": l2_num,
            "fsp_u_t_operator": fsp['u_t_operator'],
            "fsp_u_t_exact": fsp['u_t_exact'],
            "fsp_drift": fsp['drift'],
            "nsteps": nsteps,
            "dt": dt_used
        })
    
    # Compute EOC (Order of Convergence) for each degree
    eoc_results = []
    for p in [1, 2]:  # Only P1 and P2 need EOC
        # Get errors for this degree
        errors = [r for r in results if r['degree'] == p]
        if len(errors) >= 2:
            # Sort by ncells
            errors.sort(key=lambda x: x['ncells'])
            # Compute EOC between finest two meshes
            h1 = 1.0 / errors[-2]['ncells']
            h2 = 1.0 / errors[-1]['ncells']
            e1 = errors[-2]['l2_relative']
            e2 = errors[-1]['l2_relative']
            if e2 > 0 and e1 > 0:
                eoc = math.log(e1 / e2) / math.log(h2 / h1)
            else:
                eoc = float('nan')
            eoc_results.append({
                "degree": p,
                "eoc": eoc,
                "expected_eoc": p + 1
            })
    
    output = {
        "benchmark": "DG-CURVED-ADVECT-FSP-2D",
        "parameters": {
            "velocity": velocity,
            "final_time": final_time,
            "cfl": cfl,
            "amplitude": amplitude
        },
        "results": results,
        "eoc": eoc_results
    }
    
    # Save results
    output_dir = os.path.dirname(os.path.abspath(__file__))
    results_path = os.path.join(output_dir, "results.json")
    with open(results_path, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\nResults saved to {results_path}")
    return output

if __name__ == "__main__":
    run_benchmark()
