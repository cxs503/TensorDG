#!/usr/bin/env python3
"""Test: does a per-step TVB limiter reduce the square's L2 error?

Apply the TVB limiter (from tensordg.limiters) after each RK4 step and
compare the L2 error against the no-limiter baseline. If the limiter does
not reduce the error below 5%, it is not a viable fix.
"""
import math, sys
from pathlib import Path
import torch
REPO = Path("/root/tp-agent/work/m30763")
sys.path.insert(0, str(REPO))
from tensordg.advection_2d_var import (
    DGAdvection2D, rotated_profile, solid_body_rotation)
from tensordg.limiters import apply_tvb_limiter

OMEGA = 2.0 * math.pi
CENTER = (0.5, 0.5)
T = 0.25
NC = 50
P = 2

def square_profile(x, y, t=0.0):
    x0, y0 = 0.5, 0.75
    half = 0.15
    return torch.where(
        (torch.abs(x - x0) <= half) & (torch.abs(y - y0) <= half),
        torch.ones_like(x), torch.zeros_like(x))

solver = DGAdvection2D(degree=P, ncells=NC, dtype=torch.float64)
coeff0 = solver.project(square_profile)
vel = solid_body_rotation(OMEGA, CENTER)
exact = rotated_profile(square_profile, OMEA if False else OMEGA, CENTER)

# --- baseline (no limiter) ---
out = solver.solve(coeff0, vel, final_time=T, cfl=0.5)
e_base = solver.l2_error(out["coeff"], exact, T, radius=0.45, center=CENTER)
peak_base = solver.peak(out["coeff"])
print(f"baseline (no limiter): relL2={e_base['relative_l2']:.6e} peak_cell={peak_base[0]:.4f}")

# --- with TVB limiter per step ---
# Re-implement the RK4 loop with limiter applied after each full step.
import copy
coeff = coeff0.clone()
duration = T
ax_max = ay_max = OMEGA * 0.5  # approx; use estimate
from tensordg.advection_2d_var import estimate_max_components
ax_max, ay_max = estimate_max_components(vel, times=[0.0, T/2, T])
rate = (2*P+1) * (ax_max/solver.hx + ay_max/solver.hy)
steps = math.ceil(duration * rate / 0.5)
dt = duration / steps
hx = solver.hx
for n in range(steps):
    t = n * dt
    k1 = solver.rhs(coeff, vel, t)
    k2 = solver.rhs(coeff + 0.5*dt*k1, vel, t+0.5*dt)
    k3 = solver.rhs(coeff + 0.5*dt*k2, vel, t+0.5*dt)
    k4 = solver.rhs(coeff + dt*k3, vel, t+dt)
    coeff = coeff + (dt/6.0)*(k1+2*k2+2*k3+k4)
    # apply TVB limiter: reshape (nx,ny,kl,lm) -> (nx*ny, (p+1)^2, 1)
    c4 = coeff
    cflat = c4.reshape(-1, (P+1)**2, 1)
    cflat = apply_tvb_limiter(cflat, hx, tvb_constant=1.0, periodic=True)
    coeff = cflat.reshape(solver.nx, solver.ny, P+1, P+1)
e_lim = solver.l2_error(coeff, exact, T, radius=0.45, center=CENTER)
peak_lim = solver.peak(coeff)
print(f"TVB limiter (per step):  relL2={e_lim['relative_l2']:.6e} peak_cell={peak_lim[0]:.4f}")
print(f"improvement: {e_base['relative_l2']/e_lim['relative_l2']:.3f}x")
