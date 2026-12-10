"""Diagnostic for DG-HEAT-2D-GAUSS: inspect numerical solution + eigenvalue."""
import numpy as np
import torch
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from tensordg.transient_diffusion_2d import solve_transient_diffusion_2d
from tensordg.poisson_2d import _operators
from tensordg.poisson_2d_bc import assemble_poisson_2d_bc

ncells = 32
degree = 2
sigma0 = 0.1
center = [0.5, 0.5]
final_time = 0.1
theta = 0.5

def exact_solution(x, y, t):
    r2 = (x - center[0])**2 + (y - center[1])**2
    sigma2 = sigma0**2 + 2*t
    return (sigma0**2 / sigma2) * torch.exp(-r2 / (2*sigma2))

def initial_temp(x, y):
    return exact_solution(x, y, 0.0)

times = np.array([0.0, final_time])
bc = {"left": "periodic", "right": "periodic", "bottom": "periodic", "top": "periodic"}

x, y, coeffs = solve_transient_diffusion_2d(
    initial_temperature=initial_temp, times=times, ncells=ncells, degree=degree,
    capacity=1.0, theta=theta, bc=bc, return_history_heat=False,
)
coeff_final = coeffs[-1]
hx = hy = 1.0/ncells
modes = degree+1

# Reconstruct field on a fine grid
nodes, weights, phi, *_ = _operators(degree, x.device, x.dtype)
nx = len(x)
# sample on a 200x200 grid
N = 200
xs = torch.linspace(0, 1, N, device=x.device, dtype=x.dtype)
ys = torch.linspace(0, 1, N, device=x.device, dtype=x.dtype)
X, Y = torch.meshgrid(xs, ys, indexing='ij')

# For each sample point, find cell and local coords, evaluate modal field
def eval_field(coeff, X, Y):
    out = torch.zeros_like(X)
    for ix in range(nx):
        for iy in range(nx):
            x0, x1 = ix*hx, (ix+1)*hx
            y0, y1 = iy*hy, (iy+1)*hy
            m = (X>=x0)&(X<x1)&(Y>=y0)&(Y<y1)
            if not m.any():
                continue
            xi = (X[m]-x0)/hx*2-1
            eta = (Y[m]-y0)/hy*2-1
            # evaluate Legendre modes
            vals = torch.zeros(xi.numel(), device=x.device, dtype=x.dtype)
            for k in range(modes):
                pk = torch.polynomial_legendre(k)
                vals = vals + coeff[ix,iy,k,0]*pk(xi)
            # do properly: sum over k,l
            vals = torch.zeros(xi.numel(), device=x.device, dtype=x.dtype)
            for k in range(modes):
                for l in range(modes):
                    vals = vals + coeff[ix,iy,k,l]*torch.polynomial_legendre(k)(xi)*torch.polynomial_legendre(l)(eta)
            out[m] = vals
    return out

# This is slow; instead compute L2 error via quadrature (fast path)
def l2_error(coeff, t):
    xq = x[:,None,None,None] + 0.5*hx*nodes[None,None,:,None]
    yq = y[None,:,None,None] + 0.5*hy*nodes[None,None,None,:]
    numerical = torch.einsum("xykl,ak,bl->xyab", coeff, phi, phi)
    reference = exact_solution(xq, yq, t)
    w2 = weights[None,None,:,None]*weights[None,None,None,:]
    scale = 0.25*hx*hy
    err2 = scale*torch.sum(w2*(numerical-reference)**2)
    ref2 = scale*torch.sum(w2*reference**2)
    return float(torch.sqrt(err2).item()), float(torch.sqrt(ref2).item())

abs_err, ref_norm = l2_error(coeff_final, final_time)
print(f"L2 abs_err={abs_err:.6f} ref_norm={ref_norm:.6f} rel={abs_err/ref_norm:.6f}")

# Numerical peak: evaluate at center via cell (16,16) local (0,0)
ixc = int(0.5/hx - 0.5)  # cell containing 0.5
# 0.5 is at the interface between cell 15 and 16 (hx=1/32, cell 15 = [15/32,16/32], cell16=[16/32,17/32])
# 0.5 = 16/32 exactly on the face. Use cell 16, local xi=-1
# Evaluate field at several points near center
def field_at(px, py):
    ix = min(int(px/hx), nx-1)
    iy = min(int(py/hy), nx-1)
    xi = (px-ix*hx)/hx*2-1
    eta = (py-iy*hy)/hy*2-1
    val = 0.0
    for k in range(modes):
        for l in range(modes):
            val += coeff_final[ix,iy,k,l].item()*float(np.polynomial.legendre.legval(xi, np.polynomial.legendre.legfit(np.arange(k+1), [0]*k+[1], k)[0]) if False else np.polynomial.legendre.Legendre(k)(xi))*float(np.polynomial.legendre.Legendre(l)(eta))
    return val

for (px,py) in [(0.5,0.5),(0.5+hx/2,0.5),(0.5,0.5+hy/2),(0.7,0.5),(0.5+0.2,0.5)]:
    print(f"  field({px:.4f},{py:.4f}) num={field_at(px,py):.6f} exact={float(exact_solution(torch.tensor(px,dtype=x.dtype),torch.tensor(py,dtype=x.dtype),final_time)):.6f}")

# ---- Eigenvalue for sin(pi x) sin(pi y) ----
# Assemble K and M for periodic BCs
forcing = lambda x,y: torch.zeros_like(x+y)
K, load, grid, meta = assemble_poisson_2d_bc(ncells, degree, 20.0, bc, forcing, sparse=True)
from tensordg.transient_diffusion_2d import _capacity_quadrature, _capacity_operator
quad = _capacity_quadrature(grid)
M, local_mass, blocks, samples = _capacity_operator(grid, 1.0, quad)

# Build the sin(pi x) sin(pi y) vector in modal basis: project onto each cell
# u(x,y) = sin(pi x) sin(pi y). In each cell, expand in Legendre.
# Use quadrature projection: coeff[ix,iy,k,l] = (hx*hy/4) sum_qr w_q w_r sin(pi xq) sin(pi yq) P_k(xi) P_l(eta)
xq = grid["x"][:,None,None,None] + 0.5*hx*nodes[None,None,:,None]
yq = grid["y"][None,:,None,None] + 0.5*hy*nodes[None,None,None,:]
uq = torch.sin(torch.pi*xq)*torch.sin(torch.pi*yq)
# project
proj = (hx*hy/4)*torch.einsum("xyqr,q,r,qk,rl->xykl", uq, weights, weights, phi, phi)
# mass matrix is diagonal: local_mass[ix,iy,k,l] = hx*hy/((2k+1)(2l+1))
u_vec = (proj/local_mass).reshape(-1)

# Solve K u = lambda M u  ->  generalized eigenvalue. Use the Rayleigh quotient:
# lambda = u^T K u / u^T M u
Ku = K @ u_vec.numpy()
Mu = M @ u_vec.numpy()
lam = float(u_vec.numpy() @ Ku / (u_vec.numpy() @ Mu))
print(f"\nEigenvalue sin(pi x)sin(pi y): numerical={lam:.6f} exact={2*np.pi**2:.6f} ratio={lam/(2*np.pi**2):.4f}")

# Also compute for a pure x-mode sin(pi x) (constant in y) to isolate x-direction
uq_x = torch.sin(torch.pi*xq)*torch.ones_like(yq)
proj_x = (hx*hy/4)*torch.einsum("xyqr,q,r,qk,rl->xykl", uq_x, weights, weights, phi, phi)
u_vec_x = (proj_x/local_mass).reshape(-1)
Ku_x = K @ u_vec_x.numpy()
Mu_x = M @ u_vec_x.numpy()
lam_x = float(u_vec_x.numpy() @ Ku_x / (u_vec_x.numpy() @ Mu_x))
print(f"Eigenvalue sin(pi x) only:    numerical={lam_x:.6f} exact={np.pi**2:.6f} ratio={lam_x/np.pi**2:.4f}")
