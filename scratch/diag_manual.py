"""Manually run the theta method and compare with the transient solver.

This isolates whether the bug is in the operator, the mass matrix, or the
time-integration loop.
"""
import numpy as np
import torch
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from tensordg.poisson_2d_bc import assemble_poisson_2d_bc
from tensordg.transient_diffusion_2d import solve_transient_diffusion_2d

ncells, degree, penalty = 32, 2, 20.0
t_final = 0.1
theta = 0.5
times = np.linspace(0, t_final, 101)
dt = times[1]-times[0]

# Assemble operator (sparse, like the solver).
A, load, grid, meta = assemble_poisson_2d_bc(
    ncells, degree, penalty,
    bc={"left":"periodic","right":"periodic","bottom":"periodic","top":"periodic"},
    forcing=lambda x,y: torch.zeros_like(x), sparse=True,
)
A = A.tocsc()
nx = ny = ncells
hx = hy = 1.0/nx
modes = degree+1
local = modes*modes
ndofs = nx*ny*local

# Mass matrix (diagonal, like _capacity_operator with capacity=1).
idx = np.arange(modes, dtype=float)
modal_norm = 1.0/(2*idx+1)
local_mass = hx*hy*modal_norm[:,None]*modal_norm
M = diags(np.tile(local_mass.ravel(), nx*ny).astype(float), format="csc")

# Project the initial condition sin(pi x) sin(pi y).
nq = max(2*degree+3, 6)
nodes_np, weights_np = np.polynomial.legendre.leggauss(nq)
vals = []
for k in range(degree+1):
    p = np.zeros(k+1); p[-1]=1.0
    vals.append(np.polynomial.legendre.legval(nodes_np, p))
phi = np.stack(vals,1)
x = np.asarray(grid["x"]); y = np.asarray(grid["y"])
u = np.zeros(ndofs)
for ix in range(nx):
    for iy in range(ny):
        xq = x[ix]+0.5*hx*nodes_np
        yq = y[iy]+0.5*hy*nodes_np
        X,Y = np.meshgrid(xq,yq,indexing="ij")
        mode = np.sin(np.pi*X)*np.sin(np.pi*Y)
        basis = np.zeros((len(nodes_np)**2, local))
        for a in range(len(nodes_np)):
            for b in range(len(nodes_np)):
                for i in range(modes):
                    for j in range(modes):
                        basis[a*len(nodes_np)+b, i*modes+j] = vals[i][a]*vals[j][b]
        rhs_local = (weights_np[:,None]*weights_np[None,:]).ravel() @ (basis*mode.ravel()[:,None])
        u[(ix*ny+iy)*local:(ix*ny+iy+1)*local] = rhs_local / local_mass.ravel()

# L2 norm helper.
def l2norm(v):
    m = np.tile(local_mass.ravel(), nx*ny)
    return np.sqrt((m*v**2).sum())

print(f"Initial L2 norm (manual projection): {l2norm(u):.6f}  (exact 0.5)")

# Manual theta method.
factor = splu((M + theta*dt*A).tocsc())
u_manual = u.copy()
for n in range(len(times)-1):
    u_manual = u_manual + factor.solve(dt*(0.0 - A@u_manual))
print(f"Manual theta decay factor: {l2norm(u_manual)/l2norm(u):.6f}")

# Transient solver.
x_t, y_t, u_t = solve_transient_diffusion_2d(
    initial_temperature=lambda a,b: torch.sin(np.pi*a)*torch.sin(np.pi*b),
    times=times, ncells=ncells, degree=degree,
    bc={"left":"periodic","right":"periodic","bottom":"periodic","top":"periodic"},
    theta=theta,
)
u_t = u_t.numpy()
mgrid = hx*hy/np.outer(2*np.arange(modes)+1, 2*np.arange(modes)+1)
norms = np.sqrt(((u_t**2)*mgrid[None,None,None]).sum(axis=(1,2,3,4)))
print(f"Solver decay factor: {norms[-1]/norms[0]:.6f}")
print(f"Exact decay factor: {np.exp(-2*np.pi**2*t_final):.6f}")

# Check: is the solver's initial state the same as my manual projection?
u_solver_init = u_t[0].reshape(-1)
print(f"Initial state match: {np.allclose(u_solver_init, u, atol=1e-10)}")
print(f"Max diff in initial state: {np.abs(u_solver_init-u).max():.3e}")
