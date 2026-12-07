"""Run Taylor-Green Vortex benchmark: DG-TG-NS-2D-RE100.

The 2-D Taylor--Green vortex (Taylor & Green 1937) is an exact solution of the
*incompressible* Navier--Stokes equations:

    u(x, y, t) = -A cos(k x) sin(k y) exp(-2 nu k^2 t)
    v(x, y, t) =  A sin(k x) cos(k y) exp(-2 nu k^2 t)
    p(x, y, t) =  p0 - A^2/4 (cos(2k x) + cos(2k y)) exp(-4 nu k^2 t)

At low Mach number (A << c, here A = 0.1 with unit sound speed, M ~ 0.1) this
is an O(M^2) ~ 1 % approximation of the compressible Navier--Stokes solution,
so the compressible DG solver is expected to track it to well inside the 3 %
benchmark gate.

The DG state is *conservative* (rho, rho u, rho v, E), so the primitive
velocity and pressure must be recovered as

    u = (rho u) / rho,   v = (rho v) / rho,
    p = (gamma - 1) (E - 0.5 rho (u^2 + v^2)).

Round 1 (m30505) of this benchmark skipped that conversion and read the
conservative modes directly as ``u``/``p``, which reported a 117 % velocity
error and a 327 % pressure error off a solver that was actually tracking the
exact solution to < 0.1 % (see ``tests/test_ns_dg_2d.py``,
``test_taylor_green_vortex_reproduces_the_exact_solution``).  This revision
evaluates the solution at Gauss--Legendre quadrature points and converts
conservative -> primitive before comparing against the exact field.
"""
import json
import os
import sys

import numpy as np
import torch

# Add repo root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tensordg.ns_dg_2d import (
    legendre_operators,
    solve_taylor_green_dg_2d,
    taylor_green_exact,
)

CASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_FILE = os.path.join(CASE_DIR, "results.json")

# Calorically perfect gas, gamma = 1.4 (matches tensordg.euler_1d.GAMMA).
GAMMA = 1.4


def run():
    # Load case config
    with open(os.path.join(CASE_DIR, "case.json")) as f:
        case = json.load(f)

    params = case["params"]
    t = params["t"]
    Re = params["Re"]
    cells = tuple(params["cells"])
    degree = params["degree"]
    domain = ((0, 2 * np.pi), (0, 2 * np.pi))
    wavenumber = params.get("wavenumber", 1.0)
    amplitude = params.get("amplitude", 0.1)
    pressure = params.get("pressure", 1.0)
    temperature = params.get("temperature", 1.0)

    # Re = U L / nu with U = 1 (amplitude) and L = 2*pi (domain size).
    # nu = U L / Re = 2*pi / Re; mu = nu * rho with rho = p/T = 1.
    nu = 2 * np.pi / Re
    mu = nu * (pressure / temperature)

    print(f"Running TGV benchmark: Re={Re}, cells={cells}, degree={degree}, t={t}")
    print(f"Domain: {domain}, wavenumber: {wavenumber}, mu: {mu}")

    # Run the compressible NS DG solver (conservative state).
    x, y, coeff, metadata = solve_taylor_green_dg_2d(
        ncells=cells,
        degree=degree,
        final_time=t,
        amplitude=amplitude,
        wavenumber=wavenumber,
        mu=mu,
        pressure=pressure,
        temperature=temperature,
        domain=domain,
        device="cpu",
        dtype=torch.float64,
    )

    # --- Evaluate the DG solution at Gauss-Legendre quadrature points ---
    nx, ny = cells
    order = max(degree + 2, 3)
    nodes, weights, basis, derivative, signs = legendre_operators(
        degree, order, torch.device("cpu"), torch.float64
    )
    dx = 2 * np.pi / nx
    dy = 2 * np.pi / ny
    xc = (torch.arange(nx, dtype=torch.float64) + 0.5) * dx
    yc = (torch.arange(ny, dtype=torch.float64) + 0.5) * dy
    xq = xc[:, None, None, None] + 0.5 * dx * nodes[None, None, :, None]
    yq = yc[None, :, None, None] + 0.5 * dy * nodes[None, None, None, :]

    # Nodal values of the conservative state, then primitive recovery.
    nodal = torch.einsum("xyklv,ak,bl->xyabv", coeff, basis, basis)
    rho = nodal[..., 0].clamp_min(1e-12)
    u_num = nodal[..., 1] / rho
    v_num = nodal[..., 2] / rho
    p_num = (GAMMA - 1.0) * (nodal[..., 3] - 0.5 * rho * (u_num ** 2 + v_num ** 2))

    # --- Exact incompressible TGV solution at the same quadrature points ---
    exact = taylor_green_exact(
        xq, yq, t, amplitude, wavenumber, nu, pressure, temperature
    )
    u_ex = exact["velocity_x"]
    v_ex = exact["velocity_y"]
    p_ex = exact["pressure"]

    # --- Relative L2 errors (quadrature-weighted over the periodic domain) ---
    w2 = weights[None, None, :, None] * weights[None, None, None, :]

    def l2_rel_error(num, exact):
        diff = num - exact
        num_norm = torch.sqrt((w2 * diff ** 2).sum() * 0.25 * dx * dy)
        exact_norm = torch.sqrt((w2 * exact ** 2).sum() * 0.25 * dx * dy)
        return num_norm / exact_norm

    err_u = l2_rel_error(u_num, u_ex)
    err_v = l2_rel_error(v_num, v_ex)
    err_p = l2_rel_error(p_num, p_ex)

    print(f"L2 Error u: {err_u:.6e}")
    print(f"L2 Error v: {err_v:.6e}")
    print(f"L2 Error p: {err_p:.6e}")

    # Save results
    results = {
        "case": "DG-TG-NS-2D-RE100",
        "params": params,
        "errors": {
            "L2_error_u": float(err_u),
            "L2_error_v": float(err_v),
            "L2_error_p": float(err_p),
        },
        "metadata": {
            "cells": cells,
            "degree": degree,
            "time": t,
            "Re": Re,
            "mu": mu,
            "nu": nu,
            "steps": metadata["steps"],
            "dt": metadata["dt"],
            "diffusive_steps": metadata["diffusive_steps"],
        },
    }

    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to {RESULTS_FILE}")
    return results


if __name__ == "__main__":
    run()
