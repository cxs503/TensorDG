"""Compare the solver's initial[0,0] (cell-mean) with the analytical cell-mean."""
import numpy as np
import torch
from tensordg.transient_diffusion_2d import solve_transient_diffusion_2d

ncells, degree = 32, 2
times = np.array([0.0, 0.01])

x_t, y_t, u_t = solve_transient_diffusion_2d(
    initial_temperature=lambda a,b: torch.sin(np.pi*a)*torch.sin(np.pi*b),
    times=times, ncells=ncells, degree=degree,
    bc={"left":"periodic","right":"periodic","bottom":"periodic","top":"periodic"},
    theta=0.5,
)
u0 = u_t[0].numpy()
hx = hy = 1.0/ncells

# Analytical cell-mean of sin(pi x) sin(pi y) over a cell centered at (xc,yc):
# (4/pi^2) sin(pi xc) sin(pi yc) sin(pi hx/2) sin(pi hy/2)
print("Cell (ix,iy) | solver u[0,0] | analytical cell-mean | ratio")
for ix in (0, 4, 8, 16):
    for iy in (0, 4, 8, 16):
        xc = (ix+0.5)*hx
        yc = (iy+0.5)*hy
        analytic = (4/np.pi**2)*np.sin(np.pi*xc)*np.sin(np.pi*yc)*np.sin(np.pi*hx/2)*np.sin(np.pi*hy/2)
        solver = u0[ix,iy,0,0]
        print(f"  ({ix:2d},{iy:2d}) | {solver:+.6e} | {analytic:+.6e} | {solver/analytic if abs(analytic)>1e-30 else float('nan'):.4f}")

# Also check the (1,1) mode.
print("\nCell (ix,iy) | solver u[1,1] | expected ~ (2/pi^2)*sin(pi xc)*sin(pi yc) (rough)")
for ix in (0, 4, 8, 16):
    for iy in (0, 4, 8, 16):
        xc = (ix+0.5)*hx
        yc = (iy+0.5)*hy
        solver = u0[ix,iy,1,1]
        print(f"  ({ix:2d},{iy:2d}) | {solver:+.6e}")
