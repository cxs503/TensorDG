"""Patched acoustic solver for DG-WAVE-2D-EXACT benchmark (v9 - strong penalty).

For Dirichlet BC p=0, use a strong penalty method:
g = ±η * p_int * e_P where η is a large penalty parameter.
"""
import math
from typing import Callable, Optional, Sequence

import numpy as np
import torch

# Use local tensordg module
import sys
sys.path.insert(0, '/root/tp-agent/work/m33616')

from tensordg.elastic_2d import (
    _trace,
    legendre_operators_2d,
    modal_to_quadrature,
    quadrature_grid,
)
from tensordg.acoustics import (
    AcousticMedium, Acoustic2DResult,
    acoustic_flux_x, acoustic_flux_y,
    acoustic_riemann_flux_x, acoustic_riemann_flux_y,
)

_P, _U, _V = 0, 1, 2

# Strong penalty parameter for Dirichlet BC
# η = α * (p+1)^2 * c / h with α = 100 for strong enforcement
PENALTY_FACTOR = 100.0


def _acoustic_rhs_fixed(coeff: torch.Tensor, ops, medium: AcousticMedium,
                        hx: float, hy: float, bc_x: str, bc_y: str,
                        degree: int):
    """Fixed RHS for acoustic system with correct Dirichlet BCs."""
    phi, proj, dmat = ops["phi"], ops["proj"], ops["dmat"]
    svec, mass_inv = ops["svec"], ops["mass_inv"]
    phi_left, phi_right = ops["phi_left"], ops["phi_right"]
    k = phi.shape[1]  # degree + 1

    q = modal_to_quadrature(coeff, phi)
    cfx = torch.einsum("ka,lb,ijabm->ijklm", ops["proj"], ops["proj"], acoustic_flux_x(q, medium))
    cfy = torch.einsum("ka,lb,ijabm->ijklm", ops["proj"], ops["proj"], acoustic_flux_y(q, medium))

    # ---- volume ------------------------------------------------------------
    rhs = -(2.0 / hx) * torch.einsum("kn,ijnlm->ijklm", dmat, cfx) \
          -(2.0 / hy) * torch.einsum("ln,ijknm->ijklm", dmat, cfy)

    face_x, face_y = 2.0 / hx, 2.0 / hy
    mass = mass_inv.view(1, 1, k, k, 1)
    pr = phi_right.view(1, 1, k, 1, 1)
    pl = phi_left.view(1, 1, k, 1, 1)

    # ---- x faces -----------------------------------------------------------
    u_l = _trace(coeff, phi_left, 0, phi)      # (nx, ny, nq_eta, 3)
    u_r = _trace(coeff, phi_right, 0, phi)
    if bc_x == "periodic":
        star_r = acoustic_riemann_flux_x(u_r, torch.roll(u_l, shifts=-1, dims=0), medium)
        g_r = star_r - acoustic_flux_x(u_r, medium)
        proj_r = torch.einsum("lb,ijbm->ijlm", svec, g_r)
        rhs = rhs - face_x * mass * pr * proj_r.view(proj_r.shape[0], proj_r.shape[1], 1, proj_r.shape[2], proj_r.shape[3])

        star_l = acoustic_riemann_flux_x(torch.roll(u_r, shifts=1, dims=0), u_l, medium)
        g_l = (-star_l) + acoustic_flux_x(u_l, medium)
        proj_l = torch.einsum("lb,ijbm->ijlm", svec, g_l)
        rhs = rhs - face_x * mass * pl * proj_l.view(proj_l.shape[0], proj_l.shape[1], 1, proj_l.shape[2], proj_l.shape[3])
    elif bc_x == "dirichlet":
        # Dirichlet BC: p=0 on boundaries using strong penalty.
        # η = α * (p+1)^2 * c / h
        eta_x = PENALTY_FACTOR * (degree + 1) ** 2 * medium.c / hx
        
        # Left face (n=-e_x): g = -η * p_int * e_P
        g_l = torch.zeros_like(u_l)
        g_l[..., _P] = -eta_x * u_l[..., _P]
        proj_l = torch.einsum("lb,ijbm->ijlm", svec, g_l)
        rhs = rhs - face_x * mass * pl * proj_l.view(proj_l.shape[0], proj_l.shape[1], 1, proj_l.shape[2], proj_l.shape[3])

        # Right face (n=+e_x): g = +η * p_int * e_P
        g_r = torch.zeros_like(u_r)
        g_r[..., _P] = eta_x * u_r[..., _P]
        proj_r = torch.einsum("lb,ijbm->ijlm", svec, g_r)
        rhs = rhs - face_x * mass * pr * proj_r.view(proj_r.shape[0], proj_r.shape[1], 1, proj_r.shape[2], proj_r.shape[3])
    else:
        raise ValueError(f"unsupported x boundary condition {bc_x!r}")

    # ---- y faces -----------------------------------------------------------
    u_b = _trace(coeff, phi_left, 1, phi)      # (nx, ny, nq_xi, 3)
    u_t = _trace(coeff, phi_right, 1, phi)
    if bc_y == "periodic":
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
    elif bc_y == "dirichlet":
        # Dirichlet BC: p=0 on boundaries using strong penalty.
        # η = α * (p+1)^2 * c / h
        eta_y = PENALTY_FACTOR * (degree + 1) ** 2 * medium.c / hy
        
        # Bottom face (n=-e_y): g = -η * p_int * e_P
        g_b = torch.zeros_like(u_b)
        g_b[..., _P] = -eta_y * u_b[..., _P]
        proj_b = torch.einsum("ka,ijam->ijkm", svec, g_b)
        pl_l = phi_left.view(1, 1, 1, k, 1)
        rhs = rhs - face_y * mass * pl_l * proj_b.view(proj_b.shape[0], proj_b.shape[1], proj_b.shape[2], 1, proj_b.shape[3])

        # Top face (n=+e_y): g = +η * p_int * e_P
        g_t = torch.zeros_like(u_t)
        g_t[..., _P] = eta_y * u_t[..., _P]
        proj_t = torch.einsum("ka,ijam->ijkm", svec, g_t)
        pr_l = phi_right.view(1, 1, 1, k, 1)
        rhs = rhs - face_y * mass * pr_l * proj_t.view(proj_t.shape[0], proj_t.shape[1], proj_t.shape[2], 1, proj_t.shape[3])
    else:
        raise ValueError(f"unsupported y boundary condition {bc_y!r}")
    return rhs


def solve_acoustic_2d_fixed(initial_state: Callable, *, nx: int = 16,
                            ny: Optional[int] = None, degree: int = 2,
                            final_time: float = 0.3, length_x: float = 2.0,
                            length_y: Optional[float] = None,
                            medium: Optional[AcousticMedium] = None,
                            cfl: float = 0.2, bc_x: str = "periodic",
                            bc_y: str = "periodic",
                            snapshot_times: Sequence[float] = (),
                            dtype=torch.float64, device="cpu") -> Acoustic2DResult:
    """Fixed version of solve_acoustic_2d with correct Dirichlet BCs."""
    if bc_x not in ("periodic", "dirichlet"):
        raise ValueError(f"bc_x must be one of ('periodic', 'dirichlet')")
    if bc_y not in ("periodic", "dirichlet"):
        raise ValueError(f"bc_y must be one of ('periodic', 'dirichlet')")
    ny = nx if ny is None else ny
    length_y = length_x if length_y is None else length_y
    if nx < 1 or ny < 1:
        raise ValueError("nx and ny must be positive")
    if cfl <= 0:
        raise ValueError("cfl must be positive")
    medium = medium or AcousticMedium()

    ops = legendre_operators_2d(degree, device=device, dtype=dtype)
    hx, hy = length_x / nx, length_y / ny

    x, y = quadrature_grid(nx, ny, hx, hy, ops["nodes"])
    u0 = initial_state(x, y)
    if not torch.is_tensor(u0):
        u0 = torch.as_tensor(np.asarray(u0), dtype=dtype, device=device)
    u0 = u0.to(dtype=dtype, device=device)
    if u0.shape != (nx, ny, degree + 1, degree + 1, 3):
        u0 = u0.expand(nx, ny, degree + 1, degree + 1, 3)
    coeff = torch.einsum("ka,lb,ijabm->ijklm", ops["proj"], ops["proj"], u0)

    # standard DG stability bound on the acoustic CFL number
    dt_max = cfl * min(hx, hy) / ((2.0 * degree + 1.0) * medium.c)
    n_steps = max(1, int(math.ceil(final_time / dt_max)))
    dt = final_time / n_steps

    def rhs(c):
        return _acoustic_rhs_fixed(c, ops, medium, hx, hy, bc_x, bc_y, degree)

    wanted = sorted({float(t) for t in snapshot_times} | {float(final_time)})
    snapshots = {}
    t = 0.0
    idx = 0
    if wanted and wanted[0] <= 1e-15:
        snapshots[wanted[0]] = coeff.clone()
        idx = 1
    for step in range(n_steps):
        # SSP-RK3 (Shu & Osher 1988)
        u1 = coeff + dt * rhs(coeff)
        u2 = 0.75 * coeff + 0.25 * (u1 + dt * rhs(u1))
        coeff = coeff / 3.0 + (2.0 / 3.0) * (u2 + dt * rhs(u2))
        t = (step + 1) * dt
        while idx < len(wanted) and t >= wanted[idx] - 1e-12:
            snapshots[wanted[idx]] = coeff.clone()
            idx += 1

    geometry = {"nx": nx, "ny": ny, "length_x": length_x, "length_y": length_y,
                "hx": hx, "hy": hy}
    return Acoustic2DResult(coeff, medium, ops, geometry, (dt, n_steps), bc_x,
                            bc_y, cfl, snapshots)
