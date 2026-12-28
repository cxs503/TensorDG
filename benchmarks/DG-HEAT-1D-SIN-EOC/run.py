#!/usr/bin/env python3
"""DG-HEAT-1D-SIN-EOC: 1D heat equation sine-mode decay, DG+SIPG design-order convergence.

One-command reproduction (from repo root):
    PYTHONPATH=. python3 benchmarks/DG-HEAT-1D-SIN-EOC/run.py --P 1 2 3 --grids 16 32 64 128 --CFL 0.5 --T 0.1

Reused TensorDG capabilities (no re-implementation of the scheme):
  * tensordg.heat_1d._operators / _add_block -- SIPG local operators + block assembly
    (identical assembly to tensordg.heat_1d.solve_heat_1d)
  * tensordg.heat_1d.heat_error              -- L2 error vs exact sine-mode decay
  * tensordg.heat_1d.solve_heat_1d           -- library Crank-Nicolson solver, used as an
    independent cross-check of the assembled SIPG operator
  * tensordg.runge_kutta.RK3 / rk_step       -- Kutta (1901) 3-stage 3rd-order explicit RK

Scheme: SIPG (symmetric interior penalty, penalty=20 = library default) + explicit RK3.
Time step: dt = CFL*h^2 (diffusion Courant number, spec CFL=0.5), capped by the explicit
RK3 stability limit dt <= 0.9*z_stab/|lambda_max(M^-1 K)|, where z_stab is the
negative-real-axis stability bound of the RK3 stability polynomial R(z)=1+z+z^2/2+z^3/6
(computed numerically, ~2.51). The cap and the resulting effective CFL are recorded per
run in results.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))

from tensordg.heat_1d import (  # noqa: E402
    _add_block,
    _operators,
    heat_error,
    solve_heat_1d,
)
from tensordg.runge_kutta import RK3, rk_step  # noqa: E402


def rk3_stability_bound(n_scan: int = 20001, z_max: float = 10.0) -> float:
    """Largest a>0 with |R(-a)| <= 1 for the RK3 (Kutta 1901) stability polynomial."""
    a = np.linspace(0.0, z_max, n_scan)
    R = 1.0 - a + 0.5 * a**2 - a**3 / 6.0  # R(-a)
    over = np.nonzero(np.abs(R) > 1.0)[0]
    if over.size == 0:
        return z_max
    lo, hi = a[over[0] - 1], a[over[0]]
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        Rm = 1.0 - mid + 0.5 * mid**2 - mid**3 / 6.0
        if abs(Rm) > 1.0:
            hi = mid
        else:
            lo = mid
    return float(0.5 * (lo + hi))


def assemble_sipg(ncells: int, degree: int, penalty: float,
                  device: torch.device, dtype: torch.dtype):
    """Global SIPG mass/diffusion matrices.

    Assembly is line-for-line the same as tensordg.heat_1d.solve_heat_1d (volume
    stiffness/mass blocks + symmetric interior-penalty face blocks + boundary blocks),
    built on the library's _operators local operator factory.
    """
    h = 1.0 / ncells
    (nodes, weights, phi, mass, stiffness, phi_left, phi_right,
     dphi_left, dphi_right) = _operators(degree, device, dtype)
    modes = degree + 1
    ndofs = ncells * modes
    diffusion = torch.zeros((ndofs, ndofs), device=device, dtype=dtype)
    mass_matrix = torch.zeros_like(diffusion)
    local = torch.arange(modes, device=device)

    def dofs(cell):
        return cell * modes + local

    volume_diffusion = (2.0 / h) * stiffness
    volume_mass = 0.5 * h * mass
    for cell in range(ncells):
        idx = dofs(cell)
        _add_block(diffusion, idx, volume_diffusion)
        _add_block(mass_matrix, idx, volume_mass)

    jump = torch.cat((phi_right, -phi_left))
    average_derivative = 0.5 * (2.0 / h) * torch.cat((dphi_right, dphi_left))
    consistency = -torch.outer(jump, average_derivative)
    face = consistency + consistency.T + penalty * modes * modes / h * torch.outer(jump, jump)
    for cell in range(ncells - 1):
        idx = torch.cat((dofs(cell), dofs(cell + 1)))
        _add_block(diffusion, idx, face)

    for cell, endpoint, derivative_endpoint, outward in (
        (0, phi_left, dphi_left, -1.0),
        (ncells - 1, phi_right, dphi_right, 1.0),
    ):
        derivative = outward * (2.0 / h) * derivative_endpoint
        consistency_b = -torch.outer(endpoint, derivative)
        block = (consistency_b + consistency_b.T
                 + penalty * modes * modes / h * torch.outer(endpoint, endpoint))
        _add_block(diffusion, dofs(cell), block)
    return {
        "mass": mass_matrix, "diffusion": diffusion, "nodes": nodes,
        "weights": weights, "phi": phi, "h": h, "modes": modes,
    }


def solve_rk3(ncells: int, degree: int, T: float, cfl: float, penalty: float,
              z_stab: float, device: torch.device, dtype: torch.dtype) -> dict:
    """SIPG spatial operator + explicit RK3 time integration, u_t = u_xx, u(0,t)=u(1,t)=0."""
    op = assemble_sipg(ncells, degree, penalty, device, dtype)
    mass, diffusion = op["mass"], op["diffusion"]
    nodes, weights, phi, h, modes = op["nodes"], op["weights"], op["phi"], op["h"], op["modes"]
    centers = (torch.arange(ncells, device=device, dtype=dtype) + 0.5) * h

    # L2 projection of the exact initial data sin(pi*x) (same as solve_heat_1d)
    xq = centers[:, None] + 0.5 * h * nodes[None, :]
    initial = torch.sin(math.pi * xq)
    coeff = torch.empty((ncells, modes), device=device, dtype=dtype)
    for k in range(modes):
        coeff[:, k] = (2 * k + 1) * 0.5 * torch.sum(
            weights[None, :] * initial * phi[:, k][None, :], dim=1)
    state = coeff.reshape(-1)

    # stability cap from the spectral radius of M^-1 K
    eig = torch.linalg.eigvals(torch.linalg.solve(mass, diffusion))
    lam_max = float(torch.max(torch.abs(eig)).item())
    dt_spec = cfl * h * h
    dt_cap = 0.9 * z_stab / lam_max
    dt = min(dt_spec, dt_cap)
    steps = max(1, math.ceil(T / dt))
    dt = T / steps

    MinvK = torch.linalg.solve(mass, diffusion)

    def rhs(u: torch.Tensor) -> torch.Tensor:
        # u_t = u_xx  =>  M u' = -K u  (K = assembled SIPG diffusion operator)
        return -MinvK @ u

    t0 = time.time()
    for _ in range(steps):
        state = rk_step(rhs, state, dt, RK3)
    wall = time.time() - t0
    coeff = state.reshape(ncells, modes)
    return {
        "centers": centers, "coeff": coeff, "nodes": nodes, "phi": phi, "h": h,
        "dt": dt, "steps": steps, "dt_spec": dt_spec, "dt_cap": dt_cap,
        "lam_max": lam_max, "effective_cfl": dt / (h * h), "wall_s": wall,
    }


def sample_max(centers: torch.Tensor, coeff: torch.Tensor,
               nodes: torch.Tensor, phi: torch.Tensor, h: float) -> float:
    numerical = coeff @ phi.T
    return float(torch.max(torch.abs(numerical)).item())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--P", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--grids", type=int, nargs="+", default=[16, 32, 64, 128])
    ap.add_argument("--CFL", type=float, default=0.5)
    ap.add_argument("--T", type=float, default=0.1)
    ap.add_argument("--penalty", type=float, default=1.0)
    args = ap.parse_args()

    device = torch.device("cpu")
    dtype = torch.float64
    # LoongArch/flexiblas: the default 128-thread BLAS is ~40x slower than 8 threads
    # for these small dense matvecs (measured 1465us -> 37us per 384x384 matvec).
    torch.set_num_threads(8)
    z_stab = rk3_stability_bound()
    u_max_ref = math.exp(-math.pi ** 2 * args.T)

    runs: dict[str, dict] = {}
    for P in args.P:
        for n in args.grids:
            r = solve_rk3(n, P, args.T, args.CFL, args.penalty, z_stab, device, dtype)
            err = heat_error(r["centers"], r["coeff"], args.T)
            h = r["h"]
            x = r["centers"][:, None] + 0.5 * h * r["nodes"][None, :]
            u = r["coeff"] @ r["phi"].T
            runs[f"P{P}_n{n}"] = {
                "P": P, "ncells": n,
                "dt": r["dt"], "steps": r["steps"],
                "dt_spec": r["dt_spec"], "dt_cap": r["dt_cap"],
                "lam_max": r["lam_max"], "effective_cfl": r["effective_cfl"],
                "abs_l2": err["absolute_l2"], "rel_l2": err["relative_l2"],
                "u_max": float(torch.max(torch.abs(u)).item()),
                "wall_s": r["wall_s"],
                "profile": {"x": x.flatten().tolist(), "u": u.flatten().tolist()},
            }

    eoc: dict[str, dict] = {}
    for P in args.P:
        seq = [runs[f"P{P}_n{n}"]["abs_l2"] for n in args.grids]
        pairs = {}
        for i in range(len(seq) - 1):
            pairs[f"{args.grids[i]}to{args.grids[i + 1]}"] = math.log2(seq[i] / seq[i + 1])
        eoc[f"P{P}"] = pairs

    # independent cross-check: library Crank-Nicolson solver on the same SIPG operator
    cross: dict[str, dict] = {}
    for P, n in ((1, 128), (3, 128)):
        if f"P{P}_n{n}" not in runs:
            continue
        c2, k2, _ = solve_heat_1d(n, P, args.T, device="cpu", dtype=dtype)
        e2 = heat_error(c2, k2, args.T)
        cross[f"P{P}_n{n}"] = {
            "cn_abs_l2": e2["absolute_l2"],
            "rk3_abs_l2": runs[f"P{P}_n{n}"]["abs_l2"],
        }

    results = {
        "case": "DG-HEAT-1D-SIN-EOC",
        "params": {
            "P": args.P, "grids": args.grids, "CFL": args.CFL, "T": args.T,
            "penalty": args.penalty, "scheme": "SIPG + RK3 (Kutta 1901)",
            "boundary": "Dirichlet u=0 at x=0,1",
        },
        "ref": {
            "eoc_P1": 2.0,
            "eoc_design": {f"P{P}": float(P + 1) for P in args.P},
            "u_max": u_max_ref,
            "u_max_source": "exp(-pi^2*T), analytic sine-mode decay",
        },
        "rk3_stability_bound": z_stab,
        "runs": runs,
        "eoc": eoc,
        "crosscheck_cn": cross,
    }
    out = os.path.join(HERE, "results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({
        "eoc": eoc,
        "u_max_ref": u_max_ref,
        "u_max_P3_n128": runs.get("P3_n128", {}).get("u_max"),
        "results": out,
    }, indent=2))


if __name__ == "__main__":
    main()
