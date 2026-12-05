"""Independent L2/mass computation, fully decoupled from tensordg error_3d/mass_3d.

Own tensor-product Gauss-Legendre evaluation of modal Legendre coefficients
vs the closed-form exact solution. Used to (a) cross-check the solver's
error pipeline on a small local config, and (b) audit the cluster rerun
checkpoint primary_coeff.pt.
"""
import json, math, sys
import numpy as np
import torch

def legendre_basis(points, degree):
    vals = []
    for k in range(degree + 1):
        c = np.zeros(k + 1); c[-1] = 1.0
        vals.append(np.polynomial.legendre.legval(points, c))
    return np.stack(vals, axis=-1)  # (n, degree+1)

def eval_modal(coeff, nq):
    """coeff: (nx,ny,nz,k,l,m) numpy. Returns (u on (nx*nq, ny*nq, nz*nq), grid)."""
    nx, ny, nz, nk, nl, nm = coeff.shape
    nodes, w = np.polynomial.legendre.leggauss(nq)
    phi = legendre_basis(nodes, nk - 1)  # (nq, nk)
    # tensor-product evaluation: u = sum_klm c_klm phi_k(xi) phi_l(eta) phi_m(zeta)
    u = np.einsum("xyzklm,qk->xyzqlm", coeff, phi)
    u = np.einsum("xyzqlm,rl->xyzqrm", u, phi)
    u = np.einsum("xyzqrm,sm->xyzqrs", u, phi)
    # layout is (x_cell,y_cell,z_cell,x_node,y_node,z_node); interleave cell/node
    u = u.transpose(0, 3, 1, 4, 2, 5).reshape(nx * nq, ny * nq, nz * nq)
    x = ((np.arange(nx)[:, None] + 0.5 + 0.5 * nodes[None, :]) / nx).ravel()
    y = ((np.arange(ny)[:, None] + 0.5 + 0.5 * nodes[None, :]) / ny).ravel()
    z = ((np.arange(nz)[:, None] + 0.5 + 0.5 * nodes[None, :]) / nz).ravel()
    return u, x, y, z, w

def exact(x, y, z, t, v):
    ax, ay, az = v
    return (1.0 + np.sin(2*np.pi*(x - ax*t)) * np.sin(2*np.pi*(y - ay*t))
            * np.sin(2*np.pi*(z - az*t)))

def l2_and_mass(coeff, t, v, nq=None):
    nx, ny, nz = coeff.shape[:3]
    degree = coeff.shape[-1] - 1
    nq = nq or max(2*degree + 4, 8)
    u, x, y, z, w = eval_modal(coeff, nq)
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
    ex = exact(xx, yy, zz, t, v)
    wx, wy, wz = np.tile(w, nx), np.tile(w, ny), np.tile(w, nz)
    w3 = wx[:,None,None]*wy[None,:,None]*wz[None,None,:]
    hx = 1.0/coeff.shape[0]; hy = 1.0/coeff.shape[1]; hz = 1.0/coeff.shape[2]
    cvol = hx*hy*hz/8.0
    err2 = cvol * np.einsum("ijk,ijk->", w3, (u - ex)**2)
    nrm2 = cvol * np.einsum("ijk,ijk->", w3, ex**2)
    mass = cvol * np.einsum("ijk,ijk->", w3, u)
    return (math.sqrt(err2), math.sqrt(nrm2), math.sqrt(err2)/math.sqrt(nrm2), mass)

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "local":
        # cross-check on P2 n=8 (local, ~15s)
        from tensordg import solve_advection_3d, error_3d, mass_3d
        v = (1.0, 0.5, 0.25)
        x, y, z, coeff, meta = solve_advection_3d(ncells=8, degree=2, final_time=1.0,
                                                  velocity=v, cfl=0.08, device="cpu")
        m = error_3d(x, y, z, coeff, 1.0, v)
        a, n, r, mass = l2_and_mass(coeff.numpy(), 1.0, v)
        print(f"solver error_3d : relL2={m['relative_l2']:.12e} exact_l2={m['exact_l2']:.12f} mass={mass_3d(coeff):.15f}")
        print(f"independent     : relL2={r:.12e} exact_l2={n:.12f} mass={mass:.15f}")
        print(f"diff relL2      : {abs(r - m['relative_l2']):.3e}")
        print(f"diff exact_l2   : {abs(n - m['exact_l2']):.3e}")
        print(f"steps={meta['steps']} dt={meta['dt']:.6e}")
    elif mode == "checkpoint":
        path = sys.argv[2]
        coeff = torch.load(path, weights_only=True).numpy()
        v = (1.0, 0.5, 0.25)
        a, n, r, mass = l2_and_mass(coeff, 1.0, v)
        print(f"checkpoint {path}: shape={coeff.shape}")
        print(f"independent relL2={r:.12e} exact_l2={n:.12f} mass={mass:.15f}")
