#!/usr/bin/env python3
"""Convergence study for DG-ADVECT-2D-HELIX."""
import math, sys, time
import torch
sys.path.insert(0, '.')
from tensordg.advection_helix_2d import solve_advection_helix_2d

ncells_list = [32, 64, 128]
degree = 2
final_time = 2.0 * math.pi
omega = 1.0
cfl = 0.5

print(f"Convergence study: DG-ADVECT-2D-HELIX, degree={degree}, final_time={final_time:.4f} (2*pi)")
header = f"{'ncells':>8}  {'steps':>8}  {'dt':>10}  {'L2_rel':>10}  {'L1_rel':>10}  {'peak_ret':>10}  {'mass_drift_rel':>16}"
print(header)
print("-" * 80)

for n in ncells_list:
    t0 = time.time()
    result = solve_advection_helix_2d(
        ncells=n, degree=degree, final_time=final_time,
        omega=omega, cfl=cfl, pulse_center=(0.5, 0.0), pulse_radius=0.15,
        device='cpu', dtype=torch.float64
    )
    wall = time.time() - t0
    m = result['metadata']
    l2 = result['l2_error']
    l1 = result['l1_error']
    peak = float(result['coeff'][:, :, 0, 0].max().item())
    print(f"{n:>8}  {m['steps']:>8}  {m['dt']:>10.6f}  {l2['relative_l2']:>10.6f}  {l1['relative_l1']:>10.6f}  {peak/1.0:>10.6f}  {m['mass_drift_rel']:>16.2e}")
