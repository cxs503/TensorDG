"""Diagnose the SIPG periodic eigenvalue for mode sin(pi x) sin(pi y).

Exact eigenvalue of -Delta for sin(pi x) sin(pi y) is 2*pi^2 = 19.7392.
We project the mode onto the DG modal basis, form the generalized eigenvalue
problem A u = lambda M u, and extract the eigenvalue closest to the exact one.
"""
import numpy as np
import torch
from tensordg.poisson_2d_bc import assemble_poisson_2d_bc

def eig_for_mode(ncells, degree, penalty=20.0):
    nx = ny = ncells
    local = (degree + 1) ** 2
    A, rhs, grid, meta = assemble_poisson_2d_bc(
        ncells=ncells, degree=degree, penalty=penalty,
        bc={"left": "periodic", "right": "periodic",
            "bottom": "periodic", "top": "periodic"},
        forcing=lambda x, y: torch.zeros_like(x),
    )
    A = A.numpy() if hasattr(A, "numpy") else np.asarray(A)
    # Build the mass matrix (same modal basis).
    # The mass matrix is block-diagonal with each block = kron(m1d, m1d) * hx*hy/4.
    # Reconstruct via the grid metadata.
    hx = 1.0 / nx
    hy = 1.0 / ny
    # Rebuild 1D mass/stiffness from Legendre.
    nq = max(2 * degree + 3, 6)
    nodes_np, weights_np = np.polynomial.legendre.leggauss(nq)
    vals, der = [], []
    for k in range(degree + 1):
        p = np.zeros(k + 1); p[-1] = 1.0
        d = np.polynomial.legendre.legder(p)
        vals.append(np.polynomial.legendre.legval(nodes_np, p))
        der.append(np.polynomial.legendre.legval(nodes_np, d) if len(d) else np.zeros_like(nodes_np))
    phi = np.stack(vals, 1)
    dphi = np.stack(der, 1)
    m1 = (phi.T * weights_np) @ phi
    M = np.kron(m1, m1) * (hx * hy / 4.0)
    # Project the mode sin(pi x) sin(pi y) onto the basis to get a test vector.
    # Build the full basis on each cell and evaluate the mode at quadrature points.
    x = np.asarray(grid["x"]); y = np.asarray(grid["y"])
    ndofs = nx * ny * local
    u = np.zeros(ndofs)
    for ix in range(nx):
        for iy in range(ny):
            xc = x[ix]; yc = y[iy]
            # quadrature points in this cell
            xq = xc + 0.5 * hx * nodes_np
            yq = yc + 0.5 * hy * nodes_np
            X, Y = np.meshgrid(xq, yq, indexing="ij")
            mode = np.sin(np.pi * X) * np.sin(np.pi * Y)
            # basis values at quadrature points
            px = np.polynomial.legendre.legval((2 * (X - xc) / hx - 1), np.stack(vals,1))
            py = np.polynomial.legendre.legval((2 * (Y - yc) / hy - 1), np.stack(vals,1))
            # project: u_k = int phi_k * mode / int phi_k^2  (use mass-weighted)
            # simpler: solve local mass projection
            basis = np.zeros((len(nodes_np)**2, local))
            for a in range(len(nodes_np)):
                for b in range(len(nodes_np)):
                    for i in range(degree+1):
                        for j in range(degree+1):
                            basis[a*len(nodes_np)+b, i*(degree+1)+j] = vals[i][a]*vals[j][b]
            rhs_local = (weights_np[:,None]*weights_np[None,:]).ravel() @ (basis * mode.ravel()[:,None])
            u[(ix*ny+iy)*local:(ix*ny+iy+1)*local] = np.linalg.solve(M, rhs_local)
    # Rayleigh quotient
    M_full = np.kron(np.eye(nx*ny), M)
    lam = (u @ A @ u) / (u @ M_full @ u)
    return lam, u

for ncells in (8, 16, 32):
    lam, u = eig_for_mode(ncells, 2)
    print(f"ncells={ncells}: numerical eigenvalue = {lam:.6f}  (exact 2*pi^2 = {2*np.pi**2:.6f}, ratio={lam/(2*np.pi**2):.4f})")
