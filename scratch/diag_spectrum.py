"""Check the operator's eigenvalue spectrum for different wavenumbers.

For a periodic DG method, the eigenvalue of -Delta for a mode with
wavenumber (kx, ky) should be kx^2 + ky^2.  We project several modes onto
the DG space and compute the Rayleigh quotient.
"""
import numpy as np
import torch
from tensordg.poisson_2d_bc import assemble_poisson_2d_bc

ncells, degree, penalty = 32, 2, 20.0
A, load, grid, meta = assemble_poisson_2d_bc(
    ncells, degree, penalty,
    bc={"left":"periodic","right":"periodic","bottom":"periodic","top":"periodic"},
    forcing=lambda x,y: torch.zeros_like(x), sparse=True,
)
A = A.toarray()
nx = ny = ncells
hx = hy = 1.0/nx
modes = degree+1
local = modes*modes
ndofs = nx*ny*local

# Mass matrix.
nq = max(2*degree+3, 6)
nodes_np, weights_np = np.polynomial.legendre.leggauss(nq)
vals = []
for k in range(degree+1):
    p = np.zeros(k+1); p[-1]=1.0
    vals.append(np.polynomial.legendre.legval(nodes_np, p))
phi = np.stack(vals,1)
m1 = (phi.T*weights_np)@phi
M_cell = np.kron(m1,m1)*(hx*hy/4.0)
M = np.kron(np.eye(nx*ny), M_cell)

x = np.asarray(grid["x"]); y = np.asarray(grid["y"])

def project_mode(kx, ky):
    """Project sin(kx*pi*x/kx_int) ... actually use sin(kx * x) * sin(ky * y) with integer kx,ky."""
    u = np.zeros(ndofs)
    for ix in range(nx):
        for iy in range(ny):
            xq = x[ix]+0.5*hx*nodes_np
            yq = y[iy]+0.5*hy*nodes_np
            X,Y = np.meshgrid(xq,yq,indexing="ij")
            mode = np.sin(kx*np.pi*X)*np.sin(ky*np.pi*Y)
            basis = np.zeros((len(nodes_np)**2, local))
            for a in range(len(nodes_np)):
                for b in range(len(nodes_np)):
                    for i in range(modes):
                        for j in range(modes):
                            basis[a*len(nodes_np)+b, i*modes+j] = vals[i][a]*vals[j][b]
            rhs_local = (weights_np[:,None]*weights_np[None,:]).ravel() @ (basis*mode.ravel()[:,None])
            u[(ix*ny+iy)*local:(ix*ny+iy+1)*local] = np.linalg.solve(M_cell, rhs_local)
    return u

# Test modes: (kx, ky) with exact eigenvalue = (kx*pi)^2 + (ky*pi)^2.
for kx, ky in [(1,1), (2,2), (4,4), (8,8), (16,16)]:
    u = project_mode(kx, ky)
    lam = (u@A@u)/(u@M@u)
    exact = (kx*np.pi)**2 + (ky*np.pi)**2
    print(f"mode ({kx:2d},{ky:2d}): numerical={lam:10.4f}  exact={exact:10.4f}  ratio={lam/exact:.4f}")
