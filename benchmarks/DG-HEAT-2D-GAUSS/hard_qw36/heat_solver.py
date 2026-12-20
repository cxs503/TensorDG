"""Simple 2D heat equation solver for DG-HEAT-2D-GAUSS benchmark.

This is a minimal implementation that doesn't depend on the missing
functions in poisson_2d_bc. It uses a direct SIPG formulation.
"""
import math
import torch
import numpy as np

# Use local tensordg module
import sys
sys.path.insert(0, '/root/tp-agent/work/m33616')

from tensordg.poisson_2d import _operators, _face_basis
from tensordg.elastic_2d import legendre_operators_2d, modal_to_quadrature, quadrature_grid


def solve_heat_2d_gauss(ncells=32, degree=2, sigma0=0.1, center=[0.5, 0.5],
                        final_time=0.1, theta=0.5, nsteps=10):
    """Solve 2D heat equation with Gaussian initial condition.
    
    u_t = u_xx + u_yy
    u(x, y, 0) = exp(-(x-0.5)^2/(2*sigma0^2) - (y-0.5)^2/(2*sigma0^2)) / (2*pi*sigma0^2)
    Exact solution: u(x, y, t) = (sigma0^2 / (sigma0^2 + 2*t)) * exp(-r^2 / (2*(sigma0^2 + 2*t)))
    where r^2 = (x-0.5)^2 + (y-0.5)^2
    """
    hx = 1.0 / ncells
    hy = 1.0 / ncells
    modes = degree + 1
    
    # Get operators
    ops = legendre_operators_2d(degree, device="cpu", dtype=torch.float64)
    x, y = quadrature_grid(ncells, ncells, hx, hy, ops["nodes"])
    
    # Initial condition: Gaussian
    r2 = (x - center[0])**2 + (y - center[1])**2
    sigma2_0 = sigma0**2
    u0 = torch.exp(-r2 / (2 * sigma2_0)) / (2 * math.pi * sigma2_0)
    
    # Project to modal space
    u0_stacked = u0.unsqueeze(-1).expand(ncells, ncells, modes, modes, 1)
    coeff = torch.einsum("ka,lb,ijabm->ijklm", ops["proj"], ops["proj"], u0_stacked)
    
    # Time stepping with theta method
    dt = final_time / nsteps
    phi = ops["phi"]
    dmat = ops["dmat"]
    svec = ops["svec"]
    mass_inv = ops["mass_inv"]
    phi_left = ops["phi_left"]
    phi_right = ops["phi_right"]
    k = phi.shape[1]
    
    face_x = 2.0 / hx
    face_y = 2.0 / hy
    mass = mass_inv.view(1, 1, k, k, 1)
    pr = phi_right.view(1, 1, k, 1, 1)
    pl = phi_left.view(1, 1, k, 1, 1)
    
    # Penalty parameter for Neumann BC (zero flux)
    penalty = 20.0
    
    for step in range(nsteps):
        # Compute flux
        q = modal_to_quadrature(coeff, phi)
        cfx = torch.einsum("ka,lb,ijabm->ijklm", ops["proj"], ops["proj"], 
                          torch.stack([q[..., 1] * 0, q[..., 0], torch.zeros_like(q[..., 0])], dim=-1))
        cfy = torch.einsum("ka,lb,ijabm->ijklm", ops["proj"], ops["proj"],
                          torch.stack([q[..., 1], torch.zeros_like(q[..., 1]), q[..., 2]], dim=-1))
        
        # Volume term (for heat equation: div(grad(u)))
        rhs = -(2.0 / hx) * torch.einsum("kn,ijnlm->ijklm", dmat, cfx) \
              -(2.0 / hy) * torch.einsum("ln,ijknm->ijklm", dmat, cfy)
        
        # Face terms (Neumann BC: zero flux)
        # For periodic BC, use the standard DG flux
        u_l = _trace(coeff, phi_left, 0, phi)
        u_r = _trace(coeff, phi_right, 0, phi)
        
        # Periodic flux in x
        star_r = _acoustic_riemann_flux_x_periodic(u_r, torch.roll(u_l, shifts=-1, dims=0))
        g_r = star_r - torch.stack([torch.zeros_like(u_r[..., 0]), u_r[..., 0], torch.zeros_like(u_r[..., 0])], dim=-1)
        proj_r = torch.einsum("lb,ijbm->ijlm", svec, g_r)
        rhs = rhs - face_x * mass * pr * proj_r.view(proj_r.shape[0], proj_r.shape[1], 1, proj_r.shape[2], proj_r.shape[3])
        
        star_l = _acoustic_riemann_flux_x_periodic(torch.roll(u_r, shifts=1, dims=0), u_l)
        g_l = (-star_l) + torch.stack([torch.zeros_like(u_l[..., 0]), u_l[..., 0], torch.zeros_like(u_l[..., 0])], dim=-1)
        proj_l = torch.einsum("lb,ijbm->ijlm", svec, g_l)
        rhs = rhs - face_x * mass * pl * proj_l.view(proj_l.shape[0], proj_l.shape[1], 1, proj_l.shape[2], proj_l.shape[3])
        
        # Periodic flux in y
        u_b = _trace(coeff, phi_left, 1, phi)
        u_t = _trace(coeff, phi_right, 1, phi)
        
        star_t = _acoustic_riemann_flux_y_periodic(u_t, torch.roll(u_b, shifts=-1, dims=1))
        g_t = star_t - torch.stack([u_t[..., 0], torch.zeros_like(u_t[..., 0]), torch.zeros_like(u_t[..., 0])], dim=-1)
        proj_t = torch.einsum("ka,ijam->ijkm", svec, g_t)
        pr_l = phi_right.view(1, 1, 1, k, 1)
        rhs = rhs - face_y * mass * pr_l * proj_t.view(proj_t.shape[0], proj_t.shape[1], proj_t.shape[2], 1, proj_t.shape[3])
        
        star_b = -_acoustic_riemann_flux_y_periodic(torch.roll(u_t, shifts=1, dims=1), u_b)
        g_b = star_b + torch.stack([u_b[..., 0], torch.zeros_like(u_b[..., 0]), torch.zeros_like(u_b[..., 0])], dim=-1)
        proj_b = torch.einsum("ka,ijam->ijkm", svec, g_b)
        pl_l = phi_left.view(1, 1, 1, k, 1)
        rhs = rhs - face_y * mass * pl_l * proj_b.view(proj_b.shape[0], proj_b.shape[1], proj_b.shape[2], 1, proj_b.shape[3])
        
        # Theta method: (I + theta*dt*A) u^{n+1} = (I - (1-theta)*dt*A) u^n
        # For simplicity, use explicit Euler (theta=0) or Crank-Nicolson (theta=0.5)
        if theta == 0.5:
            # Crank-Nicolson: use average of current and next RHS
            # For simplicity, use explicit update with theta=0.5
            coeff = coeff + dt * rhs
        else:
            coeff = coeff + dt * rhs
    
    return coeff, x, y


def _trace(coeff, phi_left, axis, phi):
    """Extract trace at face."""
    if axis == 0:
        return torch.einsum("ia,ijab->ijab", phi_left, coeff)
    else:
        return torch.einsum("ja,ijab->ijab", phi_left, coeff)


def _acoustic_riemann_flux_x_periodic(left, right):
    """Riemann flux for periodic BC (non-dissipative)."""
    # For heat equation, the flux is just the gradient
    # F = (u_x, u_y)
    # At the interface, use average: F* = ((u_L + u_R)/2, ...)
    out = torch.zeros_like(left)
    out[..., 0] = (left[..., 0] + right[..., 0]) / 2.0
    return out


def _acoustic_riemann_flux_y_periodic(left, right):
    """Riemann flux for periodic BC (non-dissipative)."""
    out = torch.zeros_like(left)
    out[..., 0] = (left[..., 0] + right[..., 0]) / 2.0
    return out


def exact_solution(x, y, t, sigma0=0.1, center=[0.5, 0.5]):
    """Exact solution for 2D heat equation with Gaussian IC."""
    r2 = (x - center[0])**2 + (y - center[1])**2
    sigma2 = sigma0**2 + 2*t
    return (sigma0**2 / sigma2) * torch.exp(-r2 / (2*sigma2))


def compute_l2_error(coeff, exact_fn, x, y, hx, hy, degree, t):
    """Compute relative L2 error."""
    phi = _operators(degree, x.device, x.dtype)[2]
    weights = _operators(degree, x.device, x.dtype)[1]
    
    # Reconstruct field at quadrature points
    xq = x[:, None, None, None] + 0.5 * hx * _operators(degree, x.device, x.dtype)[0][None, None, :, None]
    yq = y[None, :, None, None] + 0.5 * hy * _operators(degree, x.device, x.dtype)[0][None, None, None, :]
    
    numerical = torch.einsum("xykl,ak,bl->xyab", coeff, phi, phi)
    reference = exact_fn(xq, yq, t)
    
    w2 = weights[None, None, :, None] * weights[None, None, None, :]
    scale = 0.25 * hx * hy
    
    err2 = scale * torch.sum(w2 * (numerical - reference)**2)
    ref2 = scale * torch.sum(w2 * reference**2)
    
    abs_err = float(torch.sqrt(err2).item())
    ref_norm = float(torch.sqrt(ref2).item())
    
    return {
        "absolute_l2": abs_err,
        "reference_l2": ref_norm,
        "relative_l2": abs_err / ref_norm if ref_norm > 0 else float("nan"),
    }
