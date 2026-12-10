"""Compare dense vs sparse operator eigenvalues for the periodic case."""
import numpy as np
import torch
from tensordg.poisson_2d_bc import assemble_poisson_2d_bc

def eig_sparse(ncells, degree, penalty=20.0):
    A, rhs, grid, meta = assemble_poisson_2d_bc(
        ncells=ncells, degree=degree, penalty=penalty,
        bc={"left":"periodic","right":"periodic","bottom":"periodic","top":"periodic"},
        forcing=lambda x,y: torch.zeros_like(x), sparse=True,
    )
    A = A.toarray()
    nx = ny = ncells
    hx = hy = 1.0/nx
    local = (degree+1)**2
    nq = max(2*degree+3, 6)
    nodes_np, weights_np = np.polynomial.legendre.leggauss(nq)
    vals = []
    for k in range(degree+1):
        p = np.zeros(k+1); p[-1]=1.0
        vals.append(np.polynomial.legendre.legval(nodes_np, p))
    phi = np.stack(vals,1)
    m1 = (phi.T*weights_np)@phi
    M = np.kron(np.eye(nx*ny), np.kron(m1,m1)*(hx*hy/4.0))
    # project mode
    x = np.asarray(grid["x"]); y = np.asarray(grid["y"])
    u = np.zeros(nx*ny*local)
    for ix in range(nx):
        for iy in range(ny):
            xq = x[ix]+0.5*hx*nodes_np
            yq = y[iy]+0.5*hy*nodes_np
            X,Y = np.meshgrid(xq,yq,indexing="ij")
            mode = np.sin(np.pi*X)*np.sin(np.pi*Y)
            basis = np.zeros((len(nodes_np)**2, local))
            for a in range(len(nodes_np)):
                for b in range(len(nodes_np)):
                    for i in range(degree+1):
                        for j in range(degree+1):
                            basis[a*len(nodes_np)+b, i*(degree+1)+j] = vals[i][a]*vals[j][b]
            rhs_local = (weights_np[:,None]*weights_np[None,:]).ravel() @ (basis*mode.ravel()[:,None])
            u[(ix*ny+iy)*local:(ix*ny+iy+1)*local] = np.linalg.solve(np.kron(m1,m1)*(hx*hy/4.0), rhs_local)
    lam = (u@A@u)/(u@M@u)
    return lam

for ncells in (8,16,32):
    lam = eig_sparse(ncells,2)
    print(f"ncells={ncells}: sparse eigenvalue = {lam:.6f} (exact {2*np.pi**2:.6f}, ratio {lam/(2*np.pi**2):.4f})")
