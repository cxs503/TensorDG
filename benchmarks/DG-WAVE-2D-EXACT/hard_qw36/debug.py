#!/usr/bin/env python3
"""Full simulation for DG-WAVE-2D-EXACT (QW36 fix v6)."""
import sys
sys.path.insert(0, '/root/tp-agent/work/m33616')

import torch
import math
import numpy as np

from tensordg.elastic_2d import (
    _trace,
    legendre_operators_2d,
    modal_to_quadrature,
    quadrature_grid,
)
from tensordg.acoustics import (
    AcousticMedium,
    acoustic_flux_x, acoustic_flux_y,
    acoustic_riemann_flux_x, acoustic_riemann_flux_y,
    acoustic_sine_wave_exact,
)

_P, _U, _V = 0, 1, 2


def _acoustic_rhs_fixed(coeff, ops, medium, hx, hy, bc_x, bc_y, degree):
    """Fixed RHS for acoustic system with correct Dirichlet BCs."""
    phi, proj, dmat = ops["phi"], ops["proj"], ops["dmat"]
    svec, mass_inv = ops["svec"], ops["mass_inv"]
    phi_left, phi_right = ops["phi_left"], ops["phi_right"]
    k = phi.shape[1]

    q = modal_to_quadrature(coeff, phi)
    cfx = torch.einsum("ka,lb,ijabm->ijklm", ops["proj"], ops["proj"], acoustic_flux_x(q, medium))
    cfy = torch.einsum("ka,lb,ijabm->ijklm", ops["proj"], ops["proj"], acoustic_flux_y(q, medium))

    rhs = -(2.0 / hx) * torch.einsum("kn,ijnlm->ijklm", dmat, cfx) \
          -(2.0 / hy) * torch.einsum("ln,ijknm->ijklm", dmat, cfy)

    face_x, face_y = 2.0 / hx, 2.0 / hy
    mass = mass_inv.view(1, 1, k, k, 1)
    pr = phi_right.view(1, 1, k, 1, 1)
    pl = phi_left.view(1, 1, k, 1, 1)

    u_l = _trace(coeff, phi_left, 0, phi)
    u_r = _trace(coeff, phi_right, 0, phi)
    if bc_x == "dirichlet":
        g_l = acoustic_flux_x(u_l, medium)
        proj_l = torch.einsum("lb,ijbm->ijlm", svec, g_l)
        rhs = rhs - face_x * mass * pl * proj_l.view(proj_l.shape[0], proj_l.shape[1], 1, proj_l.shape[2], proj_l.shape[3])

        g_r = -acoustic_flux_x(u_r, medium)
        proj_r = torch.einsum("lb,ijbm->ijlm", svec, g_r)
        rhs = rhs - face_x * mass * pr * proj_r.view(proj_r.shape[0], proj_r.shape[1], 1, proj_r.shape[2], proj_r.shape[3])
    elif bc_x == "periodic":
        star_r = acoustic_riemann_flux_x(u_r, torch.roll(u_l, shifts=-1, dims=0), medium)
        g_r = star_r - acoustic_flux_x(u_r, medium)
        proj_r = torch.einsum("lb,ijbm->ijlm", svec, g_r)
        rhs = rhs - face_x * mass * pr * proj_r.view(proj_r.shape[0], proj_r.shape[1], 1, proj_r.shape[2], proj_r.shape[3])

        star_l = acoustic_riemann_flux_x(torch.roll(u_r, shifts=1, dims=0), u_l, medium)
        g_l = (-star_l) + acoustic_flux_x(u_l, medium)
        proj_l = torch.einsum("lb,ijbm->ijlm", svec, g_l)
        rhs = rhs - face_x * mass * pl * proj_l.view(proj_l.shape[0], proj_l.shape[1], 1, proj_l.shape[2], proj_l.shape[3])

    u_b = _trace(coeff, phi_left, 1, phi)
    u_t = _trace(coeff, phi_right, 1, phi)
    if bc_y == "dirichlet":
        g_b = acoustic_flux_y(u_b, medium)
        proj_b = torch.einsum("ka,ijam->ijkm", svec, g_b)
        pl_l = phi_left.view(1, 1, 1, k, 1)
        rhs = rhs - face_y * mass * pl_l * proj_b.view(proj_b.shape[0], proj_b.shape[1], proj_b.shape[2], 1, proj_b.shape[3])

        g_t = -acoustic_flux_y(u_t, medium)
        proj_t = torch.einsum("ka,ijam->ijkm", svec, g_t)
        pr_l = phi_right.view(1, 1, 1, k, 1)
        rhs = rhs - face_y * mass * pr_l * proj_t.view(proj_t.shape[0], proj_t.shape[1], proj_t.shape[2], 1, proj_t.shape[3])
    elif bc_y == "periodic":
        star_t = acoustic_riemann_flux_y(u_t, torch.roll(u_b, shifts=-1, dims=1), medium)
        g_t = star_t - acoustic_flux_y(u_t, medium)
        proj_t = torch.einsum("ka,ijam->ijkm", svec, g_t)
        pr_l = phi_right.view(1, 1, 1, k, 1)
        rhs = rhs - face_y * mass * pr_l * proj_t.view(proj_t.shape[0], proj_t.shape[1], proj_t.shape[2], 1, proj_t.shape[3])

        star_b = -acoustic_riemann_flux_y(torch.roll(u_t, shifts=1, dims=1), u_b, medium)
        g_b = star_b + acoustic_flux_y(u_b, medium)
        proj_b = torch.einsum("ka,ijam->ijkm", svec, g_b)
        pl_l = phi_left.view(1, 1, 1, k, 1)
        rhs = rhs - face_y * mass * pl_l * proj_b.view(proj_b.shape[0], proj_b.shape[1], proj_b.shape[2], 1, proj_b.shape[3])
    return rhs


def main():
    # Simple test: 8x8 cells, P2, Dirichlet BCs
    nx, ny = 8, 8
    degree = 2
    c = 1.0
    length_x, length_y = 1.0, 1.0
    medium = AcousticMedium(rho=1.0, c=c)
    
    ops = legendre_operators_2d(degree, device="cpu", dtype=torch.float64)
    hx, hy = length_x / nx, length_y / ny
    
    x, y = quadrature_grid(nx, ny, hx, hy, ops["nodes"])
    
    # Initial condition: sin(pi*x)*sin(pi*y)
    p0 = torch.sin(math.pi * x) * torch.sin(math.pi * y)
    z0 = torch.zeros_like(p0)
    u0 = torch.stack([p0, z0, z0], dim=-1)
    
    if u0.shape != (nx, ny, degree + 1, degree + 1, 3):
        u0 = u0.expand(nx, ny, degree + 1, degree + 1, 3)
    coeff = torch.einsum("ka,lb,ijabm->ijklm", ops["proj"], ops["proj"], u0)
    
    # Run simulation with CFL-limited dt
    final_time = 1.0 / math.sqrt(2.0)
    dt_max = 0.2 * min(hx, hy) / ((2.0 * degree + 1.0) * medium.c)
    n_steps = max(1, int(math.ceil(final_time / dt_max)))
    dt = final_time / n_steps
    print(f"dt={dt:.6e}, n_steps={n_steps}")
    
    w2 = torch.outer(ops["weights"], ops["weights"]).reshape(1, 1, ops["weights"].numel(), ops["weights"].numel())
    
    coeff = coeff.clone()
    for step in range(n_steps):
        rhs = _acoustic_rhs_fixed(coeff, ops, medium, hx, hy, "dirichlet", "dirichlet", degree)
        u1 = coeff + dt * rhs
        rhs1 = _acoustic_rhs_fixed(u1, ops, medium, hx, hy, "dirichlet", "dirichlet", degree)
        u2 = 0.75 * coeff + 0.25 * (u1 + dt * rhs1)
        rhs2 = _acoustic_rhs_fixed(u2, ops, medium, hx, hy, "dirichlet", "dirichlet", degree)
        coeff = coeff / 3.0 + (2.0 / 3.0) * (u2 + dt * rhs2)
        
        t = (step + 1) * dt
        if step % 50 == 0 or step == n_steps - 1:
            print(f"Step {step} (t={t:.6f}): coeff max={coeff.abs().max():.6e}")
            if torch.isnan(coeff).any() or torch.isinf(coeff).any():
                print("SOLUTION DIVERGED!")
                break
    
    if not (torch.isnan(coeff).any() or torch.isinf(coeff).any()):
        t = (step + 1) * dt
        exact = acoustic_sine_wave_exact(x, y, t, medium=medium)
        fields = modal_to_quadrature(coeff, ops["phi"])
        p_num = fields[..., _P]
        p_ex = exact[..., _P]
        
        diff = (p_num - p_ex) ** 2 * w2
        num = diff.sum()
        den = (p_ex ** 2 * w2).sum()
        l2_err = torch.sqrt(num / den.clamp_min(1e-300))
        print(f"\nFinal (t={t:.6f}): Relative L2 error: {l2_err:.6e}")


if __name__ == "__main__":
    main()
