"""Measure the transient decay rate for mode sin(pi x) sin(pi y) with periodic BCs.

Exact: u(x,y,t) = sin(pi x) sin(pi y) exp(-2 pi^2 t).
Decay factor at time t: exp(-2 pi^2 t). At t=0.1: exp(-1.9739) = 0.1389.
"""
import numpy as np
import torch
from tensordg.transient_diffusion_2d import solve_transient_diffusion_2d
from tensordg.poisson_2d_bc import assemble_poisson_2d_bc

t_final = 0.1
exact_decay = np.exp(-2*np.pi**2 * t_final)
print(f"Exact decay factor at t={t_final}: {exact_decay:.6f}")

# Run the transient solver with a fine time grid.
times = np.linspace(0, t_final, 101)
x, y, u = solve_transient_diffusion_2d(
    initial_temperature=lambda a, b: torch.sin(np.pi*a)*torch.sin(np.pi*b),
    times=times, ncells=32, degree=2,
    bc={"left":"periodic","right":"periodic","bottom":"periodic","top":"periodic"},
    theta=0.5,
)
# The field is modal coefficients (ntime, nx, ny, modes, modes).
# The cell-mean (i=0,j=0) of the whole field approximates the L2 mean.
# For the mode sin(pi x) sin(pi y), the L2 norm is 0.5 (over the unit square).
# Compute the L2 norm of the field at each time via the modal coefficients.
# L2 norm^2 = sum over cells of sum_{i,j} M[i,j] u[i,j]^2 where M is the mass matrix.
# For the modal basis, the L2 norm^2 = sum_cells sum_{i,j} (hx*hy/((2i+1)(2j+1))) u[i,j]^2.
nx = ny = 32
hx = hy = 1.0/nx
modes = 3
u = u.numpy()
idx = np.arange(modes)
mgrid = hx*hy/np.outer(2*idx+1, 2*idx+1)
sq = (u**2) * mgrid[None,None,None]
norms = np.sqrt(sq.sum(axis=(1,2,3,4)))
# The initial L2 norm of sin(pi x) sin(pi y) is 0.5.
decay = norms[-1]/norms[0]
print(f"Numerical decay factor at t={t_final}: {decay:.6f}")
print(f"Ratio (num/exact): {decay/exact_decay:.4f}")
# Implied eigenvalue
lam_num = -np.log(decay)/t_final
print(f"Implied numerical eigenvalue: {lam_num:.4f}  (exact 2*pi^2 = {2*np.pi**2:.4f})")
