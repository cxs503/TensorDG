#!/usr/bin/env python3
import math, sys
from pathlib import Path
import torch
REPO = Path("/root/tp-agent/work/m30763")
sys.path.insert(0, str(REPO))
from tensordg.advection_2d_var import (
    DGAdvection2D, rotated_profile, solid_body_rotation, estimate_max_components)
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
coeff = solver.project(square_profile)
vel = solid_body_rotation(OMEGA, CENTER)
exact = rotated_profile(square_profile, OMEGA, CENTER)
ax_max, ay_max = estimate_max_components(vel, times=[0.0, T/2, T])
rate = (2*P+1) * (ax_max/solver.hx + ay_max/solver.hy)
steps = math.ceil(T * rate / 0.5)
dt = T / steps
hx = solver.hx
for n in range(steps):
    t = n * dt
    k1 = solver.rhs(coeff, vel, t)
    k2 = solver.rhs(coeff + 0.5*dt*k1, vel, t+0.5*dt)
    k3 = solver.rhs(coeff + 0.5*dt*k2, vel, t+0.5*dt)
    k4 = solver.rhs(coeff + dt*k3, vel, t+dt)
    coeff = coeff + (dt/6.0)*(k1+2*k2+2*k3+k4)
    cflat = coeff.reshape(-1, (P+1)**2, 1)
    cflat = apply_tvb_limiter(cflat, hx, tvb_constant=1.0, periodic=True)
    coeff = cflat.reshape(solver.nx, solver.ny, P+1, P+1)
e = solver.l2_error(coeff, exact, T, radius=0.45, center=CENTER)
pk = solver.peak(coeff)
print(f"TVB per-step: relL2={e['relative_l2']:.6e} peak_cell={pk[0]:.4f} peak_nodal={pk[1]:.4f}")
