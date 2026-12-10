"""Check the solver's initial state L2 norm and the effective eigenvalue."""
import numpy as np
import torch
from tensordg.transient_diffusion_2d import solve_transient_diffusion_2d

ncells, degree = 32, 2
t_final = 0.1
times = np.linspace(0, t_final, 101)

x_t, y_t, u_t = solve_transient_diffusion_2d(
    initial_temperature=lambda a,b: torch.sin(np.pi*a)*torch.sin(np.pi*b),
    times=times, ncells=ncells, degree=degree,
    bc={"left":"periodic","right":"periodic","bottom":"periodic","top":"periodic"},
    theta=0.5,
)
u_t = u_t.numpy()
modes = degree+1
hx = hy = 1.0/ncells
mgrid = hx*hy/np.outer(2*np.arange(modes)+1, 2*np.arange(modes)+1)
norms = np.sqrt(((u_t**2)*mgrid[None,None,None]).sum(axis=(1,2,3,4)))
print(f"Solver initial L2 norm: {norms[0]:.6f}  (exact 0.5)")
print(f"Solver final L2 norm: {norms[-1]:.6f}")
print(f"Solver decay factor: {norms[-1]/norms[0]:.6f}")
print(f"Exact decay factor: {np.exp(-2*np.pi**2*t_final):.6f}")

# Check the modal content of the initial state.
# For sin(pi x) sin(pi y), only the (i=1,j=1) mode should be nonzero (in the limit).
u0 = u_t[0]
print(f"\nInitial state modal energy by (i,j):")
for i in range(modes):
    for j in range(modes):
        e = (mgrid[i,j]*u0[:,:,i,j]**2).sum()
        if e > 1e-12:
            print(f"  mode ({i},{j}): energy={e:.6e}")

# Check: what is the effective eigenvalue from the first few steps?
# For a single mode, the decay per step is G = (1-(1-theta)dt*lam)/(1+theta*dt*lam).
# So lam = (1/G - 1)/(dt*(theta + (1-theta)/G)) ... let me just fit.
dt = times[1]-times[0]
ratios = norms[1:]/norms[:-1]
lam_est = -np.log(ratios.mean())/dt
print(f"\nEffective eigenvalue (from decay ratios): {lam_est:.4f}  (exact {2*np.pi**2:.4f})")
