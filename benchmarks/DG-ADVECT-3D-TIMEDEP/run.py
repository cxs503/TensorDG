"""Benchmark runner for DG-ADVECT-3D-TIMEDEP.

Runs a 3D cosine bell advected by a time-dependent uniform velocity on a
periodic unit cube for one period (T=1). Because the net displacement over
one period is zero, the exact solution satisfies u(T)=u(0) (self-anchored).
We compare the final modal coefficients to the initial ones to compute
relative L2 error, peak retention, and mass drift.
"""
from __future__ import annotations

import math
import json
import torch
import numpy as np

from tensordg.advection_3d import solve_advection_3d
from tensordg.reproducibility import environment_fingerprint, pinned_threads


def cosine_bell_3d(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """3D cosine bell centered at (0.5, 0.5, 0.5) with R=0.15."""
    r2 = (x - 0.5) ** 2 + (y - 0.5) ** 2 + (z - 0.5) ** 2
    R = 0.15
    mask = r2 <= R ** 2
    u = torch.zeros_like(x)
    if mask.any():
        r = torch.sqrt(r2[mask])
        u[mask] = 0.5 * (1.0 + torch.cos(math.pi * r / R))
    return u


def velocity_func(t: float) -> tuple[float, float, float]:
    """U(t) = (cos(2*pi*t), sin(2*pi*t), 0)."""
    return (math.cos(2.0 * math.pi * t), math.sin(2.0 * math.pi * t), 0.0)


def discrete_l2_norm(modal_u: torch.Tensor, hx: float, hy: float, hz: float, degree: int) -> float:
    """Compute discrete L2 norm of a modal field.
    
    For orthogonal Legendre basis on [-1,1], the L2 norm squared is:
    ||u||^2 = hx*hy*hz * sum_{k,l,m} (2k+1)(2l+1)(2m+1) * u_{klm}^2
    """
    weights = torch.tensor([(2 * k + 1) for k in range(degree + 1)], dtype=modal_u.dtype, device=modal_u.device)
    # Outer product of weights for k, l, m
    w = weights[:, None, None] * weights[None, :, None] * weights[None, None, :]
    norm_sq = (hx * hy * hz) * torch.sum(w * modal_u ** 2)
    return torch.sqrt(norm_sq).item()


def eval_cell_center(modal_u: torch.Tensor, degree: int) -> torch.Tensor:
    """Evaluate modal field at cell centers (reference coords xi=eta=zeta=0).
    
    P_0(0)=1, P_1(0)=0, P_2(0)=-0.5, P_3(0)=0, P_4(0)=0.375, etc.
    """
    p_vals = torch.zeros(degree + 1, dtype=modal_u.dtype, device=modal_u.device)
    for k in range(degree + 1):
        if k == 0:
            p_vals[k] = 1.0
        elif k == 1:
            p_vals[k] = 0.0
        elif k == 2:
            p_vals[k] = -0.5
        elif k == 3:
            p_vals[k] = 0.0
        elif k == 4:
            p_vals[k] = 0.375
        else:
            # General Legendre at 0: P_k(0) = 0 for odd k, (-1)^(k/2) * (k-1)!! / k!! for even k
            if k % 2 == 1:
                p_vals[k] = 0.0
            else:
                num = 1.0
                den = 1.0
                for i in range(1, k + 1, 2):
                    num *= (i - 1)
                    den *= i
                p_vals[k] = ((-1) ** (k // 2)) * num / den
    
    coeffs = torch.zeros(modal_u.shape[:3], dtype=modal_u.dtype, device=modal_u.device)
    for k in range(degree + 1):
        for l in range(degree + 1):
            for m in range(degree + 1):
                coeffs += modal_u[..., k, l, m] * p_vals[k] * p_vals[l] * p_vals[m]
    return coeffs


def main():
    # Parameters
    ncells = 32
    degree = 2
    cfl = 0.5
    final_time = 1.0
    device = "cpu"
    dtype = torch.float64
    
    hx = 1.0 / ncells
    hy = 1.0 / ncells
    hz = 1.0 / ncells
    
    print(f"Running DG-ADVECT-3D-TIMEDEP: {ncells}^3 cells, P{degree}, CFL={cfl}")
    
    # Run solver for u(T)
    with pinned_threads(1):
        x, y, z, uT, meta_T = solve_advection_3d(
            ncells=ncells,
            degree=degree,
            final_time=final_time,
            velocity=velocity_func,
            cfl=cfl,
            device=device,
            dtype=dtype,
            initial=cosine_bell_3d,
            time_integrator="rk4",
            start_time=0.0,
        )
        
    # Run solver for u(0) (final_time=0)
    _, _, _, u0, meta_0 = solve_advection_3d(
        ncells=ncells, degree=degree, final_time=0.0,
        velocity=velocity_func, cfl=cfl, device=device, dtype=dtype,
        initial=cosine_bell_3d, time_integrator="rk4", start_time=0.0,
    )
    
    # Compute metrics
    l2_err = discrete_l2_norm(uT - u0, hx, hy, hz, degree)
    l2_norm_u0 = discrete_l2_norm(u0, hx, hy, hz, degree)
    rel_l2_err = l2_err / l2_norm_u0 if l2_norm_u0 > 0 else 0.0
    
    # Peak retention
    u0_cc = eval_cell_center(u0, degree)
    uT_cc = eval_cell_center(uT, degree)
    peak_u0 = u0_cc.max().item()
    peak_uT = uT_cc.max().item()
    peak_retention = peak_uT / peak_u0 if peak_u0 > 0 else 0.0
    
    # Mass drift (cell average is mode [0,0,0])
    mass_u0 = (hx * hy * hz) * torch.sum(u0[..., 0, 0, 0]).item()
    mass_uT = (hx * hy * hz) * torch.sum(uT[..., 0, 0, 0]).item()
    mass_drift = abs(mass_uT - mass_u0) / abs(mass_u0) if abs(mass_u0) > 0 else 0.0
    
    results = {
        "rel_l2_error": rel_l2_err,
        "peak_retention": peak_retention,
        "mass_drift": mass_drift,
        "environment": environment_fingerprint(),
        "metadata_solver": meta_T
    }
    
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
