"""Run the Lamb-Oseen vortex benchmark: DG-LAMB-OOSEN-VORTEX.

The 2-D Lamb--Oseen point vortex (Lamb 1916; Oseen 1911) is the exact
self-similar solution of the *incompressible* Navier--Stokes equations for an
initial point vortex of circulation ``Gamma``:

    v_theta(r, t) = (Gamma / (2 pi r)) (1 - exp(-r^2 / (4 nu t)))
    v_r(r, t)     = 0

with kinematic viscosity ``nu = mu / rho0``.  The vortex core diffuses on the
length scale ``sqrt(4 nu t)`` and the tangential velocity relaxes toward the
Lamb--Oseen profile.

This benchmark drives the *compressible* DG/BR1 solver
(``tensordg.ns_dg_2d.solve_navier_stokes_dg_2d``) with the incompressible
Lamb--Oseen state as the initial condition and checks that the tangential
velocity at ``t = 1`` tracks the exact profile to within the 5 % gate.

Initial condition
-----------------
The state is initialised at a small time ``t0`` (a regularised point vortex,
core radius ``sqrt(4 nu t0)``) with the *centrifugal-balance* pressure

    p(r) = p_inf - int_r^inf v_theta(r')^2 / r' dr'

so that the initial state is in radial momentum balance and no spurious
centrifugal transient is introduced.  The pressure integral is evaluated in
closed form with the exponential integral ``E1``:

    int_r^inf v_theta^2/r' dr'
      = Gamma^2 / (32 pi^2 nu t0) * [ f(s)/s + 2 E1(s) - 2 E1(2 s) ],
      s = r^2 / (4 nu t0),  f(s) = 1 - 2 e^{-s} + e^{-2 s},

with the regular limit ``f(s)/s + 2 E1(s) - 2 E1(2 s) -> 2 ln 2`` as ``s -> 0``.

The DG state is conservative ``(rho, rho u, rho v, E)``; the primitive
velocity is recovered as ``u = (rho u)/rho``, ``v = (rho v)/rho`` and the
tangential / radial components about the vortex centre ``(xc, yc)`` are

    v_theta = (-u dy + v dx) / r,   v_r = (u dx + v dy) / r,
    dx = x - xc,  dy = y - yc,  r = sqrt(dx^2 + dy^2).
"""
import json
import math
import os
import sys

import numpy as np
import torch
from scipy.special import exp1

# Add repo root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tensordg.ns_dg_2d import legendre_operators, solve_navier_stokes_dg_2d

CASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_FILE = os.path.join(CASE_DIR, "results.json")

GAMMA_GAS = 1.4  # calorically perfect gas (matches tensordg.euler_1d.GAMMA)


def _centrifugal_pressure(r2, Gamma, nu, t0, p_inf):
    """Centrifugal-balance pressure of the Lamb--Oseen vortex at time ``t0``.

    Returns a torch tensor ``p`` with the same shape as ``r2``.
    """
    s = r2 / (4.0 * nu * t0)
    # Closed-form bracket: f(s)/s + 2 E1(s) - 2 E1(2 s), regular at s -> 0.
    s_np = s.detach().cpu().numpy()
    bracket = np.empty_like(s_np)
    small = s_np < 1e-6
    large = ~small
    if large.any():
        sl = s_np[large]
        f = 1.0 - 2.0 * np.exp(-sl) + np.exp(-2.0 * sl)
        bracket[large] = f / sl + 2.0 * exp1(sl) - 2.0 * exp1(2.0 * sl)
    if small.any():
        # Series: bracket = 2 ln 2 + O(s).  Use 2 ln 2 (error O(s) < 1e-6).
        bracket[small] = 2.0 * math.log(2.0)
    prefactor = Gamma ** 2 / (32.0 * math.pi ** 2 * nu * t0)
    p = p_inf - prefactor * torch.as_tensor(bracket, device=r2.device, dtype=r2.dtype)
    return p


def make_initial(Gamma, nu, t0, xc, yc, rho0, p_inf):
    """Return the incompressible Lamb--Oseen initial state at time ``t0``."""

    def initial(x, y):
        dx = x - xc
        dy = y - yc
        r2 = dx * dx + dy * dy
        r = torch.sqrt(r2)
        s = r2 / (4.0 * nu * t0)
        one_minus_exp = -torch.expm1(-s)
        vtheta = Gamma / (2.0 * torch.pi) * one_minus_exp / r.clamp_min(1e-12)
        p = _centrifugal_pressure(r2, Gamma, nu, t0, p_inf)
        u = -vtheta * dy / r.clamp_min(1e-12)
        v = vtheta * dx / r.clamp_min(1e-12)
        small = r < 1e-12
        u = torch.where(small, torch.zeros_like(u), u)
        v = torch.where(small, torch.zeros_like(v), v)
        vtheta = torch.where(small, torch.zeros_like(vtheta), vtheta)
        rho = torch.full_like(r, rho0)
        return rho, u, v, p

    return initial


def lamb_oseen_vtheta(r, Gamma, nu, t):
    """Exact Lamb--Oseen tangential velocity (regular at r = 0)."""
    r = torch.as_tensor(r, dtype=torch.float64)
    s = r ** 2 / (4.0 * nu * t)
    one_minus_exp = -torch.expm1(-s)
    vtheta = Gamma / (2.0 * torch.pi) * one_minus_exp / r.clamp_min(1e-12)
    return torch.where(r < 1e-12, torch.zeros_like(vtheta), vtheta)


def run(final_time_override=None, ncells_override=None):
    with open(os.path.join(CASE_DIR, "case.json")) as f:
        case = json.load(f)

    params = case["params"]
    mu = params["mu"]
    rho0 = params["rho0"]
    p0 = params["p0"]
    Gamma = params["Gamma"]
    degree = params["degree"]
    ncells = ncells_override if ncells_override is not None else params["ncells"]
    cfl = params["cfl"]
    prandtl = params["prandtl"]
    nu = mu / rho0
    xc, yc = params["vortex_center"]
    t0 = params["t0_init"]
    t_end = final_time_override if final_time_override is not None else params["final_time"]
    # The solver integrates from t=0; the initial condition is the state at
    # absolute time t0, so the integration DURATION is (t_end - t0) and the
    # final state lands at absolute time t0 + (t_end - t0) = t_end.
    final_time = t_end - t0
    if final_time <= 0.0:
        raise ValueError("t_end must exceed t0_init")

    domain = (tuple(params["domain"][0]), tuple(params["domain"][1]))
    print(f"Running Lamb-Oseen vortex benchmark: cells={ncells}, degree={degree}, "
          f"t={final_time}, mu={mu}, nu={nu}, Gamma={Gamma}")
    print(f"Domain: {domain}, vortex centre: ({xc}, {yc}), init t0={t0}")

    initial = make_initial(Gamma, nu, t0, xc, yc, rho0, p0)

    x, y, coeff, metadata = solve_navier_stokes_dg_2d(
        initial,
        ncells=ncells,
        degree=degree,
        domain=domain,
        final_time=final_time,
        cfl=cfl,
        mu=mu,
        prandtl=prandtl,
        periodic=(True, True),
        device="cpu",
        dtype=torch.float64,
    )

    nx = ny = ncells
    x0, x1 = domain[0]
    y0, y1 = domain[1]
    dx = (x1 - x0) / nx
    dy = (y1 - y0) / ny

    # --- Evaluate the DG solution at Gauss-Legendre quadrature points ---
    order = max(degree + 2, 3)
    nodes, weights, basis, derivative, signs = legendre_operators(
        degree, order, torch.device("cpu"), torch.float64
    )
    XG = (torch.arange(nx, dtype=torch.float64) + 0.5)[:, None] * dx + 0.5 * dx * nodes[None, :]
    YG = (torch.arange(ny, dtype=torch.float64) + 0.5)[:, None] * dy + 0.5 * dy * nodes[None, :]
    # XG: (nx, qx), YG: (ny, qy)
    Xfull = XG[:, None, :, None]  # (nx, 1, qx, 1)
    Yfull = YG[None, :, None, :]  # (1, ny, 1, qy)

    nodal = torch.einsum("xyklv,ak,bl->xyabv", coeff, basis, basis)
    rho = nodal[..., 0].clamp_min(1e-12)
    u_num = nodal[..., 1] / rho
    v_num = nodal[..., 2] / rho

    # Tangential / radial components about the vortex centre.
    dxq = Xfull - xc
    dyq = Yfull - yc
    rq = torch.sqrt(dxq ** 2 + dyq ** 2)
    vtheta_num = (-u_num * dyq + v_num * dxq) / rq.clamp_min(1e-12)
    vr_num = (u_num * dxq + v_num * dyq) / rq.clamp_min(1e-12)

    # --- Exact Lamb-Oseen profile at the absolute final time t_end ---
    vtheta_ex = lamb_oseen_vtheta(rq, Gamma, nu, t_end)

    # --- L2 relative error of v_theta over the annulus 0.1 <= r <= 0.45 ---
    w2 = weights[None, None, :, None] * weights[None, None, None, :]
    mask = (rq >= 0.1) & (rq <= 0.45)
    diff = (vtheta_num - vtheta_ex) * mask
    num_norm = torch.sqrt((w2 * diff ** 2).sum() * 0.25 * dx * dy)
    exact_norm = torch.sqrt((w2 * (vtheta_ex * mask) ** 2).sum() * 0.25 * dx * dy)
    l2_rel_vtheta = num_norm / exact_norm

    # --- Point value v_theta(r=0.2) and circulation at r=0.4 (fine polar grid) ---
    def circle_mean(radius, n=720):
        theta = torch.as_tensor(np.linspace(0.0, 2.0 * math.pi, n, endpoint=False), dtype=torch.float64)
        px = xc + radius * torch.cos(theta)
        py = yc + radius * torch.sin(theta)
        # Evaluate the DG polynomial at arbitrary points.
        vals = _eval_dg(coeff, basis, px, py, domain, nx, ny, dx, dy)
        ddx = px - xc
        ddy = py - yc
        rr = torch.sqrt(ddx ** 2 + ddy ** 2)
        vt = (-vals[:, 1] * ddy + vals[:, 2] * ddx) / rr.clamp_min(1e-12)
        return float(vt.mean())

    vtheta_r02 = circle_mean(0.2)
    circulation_r04 = 2.0 * math.pi * 0.4 * circle_mean(0.4)

    # --- Radial velocity: max |v_r| and L2 norm over the whole domain ---
    vr_max = float(vr_num.abs().max())
    vr_l2 = float(torch.sqrt((w2 * vr_num ** 2).sum() * 0.25 * dx * dy))

    # --- Radial profile of v_theta along +x from the centre (for reporting) ---
    n_prof = 96
    r_prof = torch.linspace(0.0, 0.48, n_prof, dtype=torch.float64)
    px = xc + r_prof
    py = torch.full_like(r_prof, yc)
    vals = _eval_dg(coeff, basis, px, py, domain, nx, ny, dx, dy)
    ddx = px - xc
    ddy = py - yc
    rr = torch.sqrt(ddx ** 2 + ddy ** 2)
    vt_prof = (-vals[:, 1] * ddy + vals[:, 2] * ddx) / rr.clamp_min(1e-12)
    vt_prof = torch.where(rr < 1e-12, torch.zeros_like(vt_prof), vt_prof)
    radial_profile = {
        "r": [float(v) for v in r_prof.tolist()],
        "vtheta_num": [float(v) for v in vt_prof.tolist()],
    }

    # --- Reference values ---
    ref_vtheta_r02 = (Gamma / (2.0 * math.pi * 0.2)) * (1.0 - math.exp(-0.2 ** 2 / (4.0 * nu * t_end)))
    ref_circ_r04 = Gamma * (1.0 - math.exp(-0.4 ** 2 / (4.0 * nu * t_end)))

    results = {
        "case": "DG-LAMB-OOSEN-VORTEX",
        "params": params,
        "final_time_abs": t_end,
        "solver_duration": final_time,
        "errors": {
            "L2_rel_vtheta_annulus": float(l2_rel_vtheta),
            "vtheta_r02": abs(vtheta_r02 - ref_vtheta_r02) / abs(ref_vtheta_r02),
            "circulation_r04": abs(circulation_r04 - ref_circ_r04) / abs(ref_circ_r04),
            "vr_max": vr_max,
            "vr_l2": vr_l2,
        },
        "got": {
            "vtheta_r02": vtheta_r02,
            "circulation_r04": circulation_r04,
            "vr_max": vr_max,
            "vr_l2": vr_l2,
        },
        "radial_profile": radial_profile,
        "ref": {
            "vtheta_r02": ref_vtheta_r02,
            "circulation_r04": ref_circ_r04,
            "vr": 0.0,
        },
        "metadata": {
            "cells": [nx, ny],
            "degree": degree,
            "time_abs": t_end,
            "duration": final_time,
            "mu": mu,
            "nu": nu,
            "steps": metadata["steps"],
            "dt": metadata["dt"],
            "diffusive_steps": metadata.get("diffusive_steps"),
        },
    }

    # Persist the DG coefficient tensor so figures can be regenerated offline.
    torch.save(
        {
            "coeff": coeff.cpu(),
            "nx": nx, "ny": ny, "degree": degree,
            "domain": [list(domain[0]), list(domain[1])],
            "vortex_center": [xc, yc],
            "t_abs": t_end,
        },
        os.path.join(CASE_DIR, "state_final.pt"),
    )

    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)

    print(f"L2 rel error v_theta (annulus 0.1-0.45): {l2_rel_vtheta:.6e}")
    print(f"v_theta(r=0.2): got={vtheta_r02:.6f} ref={ref_vtheta_r02:.6f} "
          f"rel_err={results['errors']['vtheta_r02']:.4e}")
    print(f"circulation(r=0.4): got={circulation_r04:.6f} ref={ref_circ_r04:.6f} "
          f"rel_err={results['errors']['circulation_r04']:.4e}")
    print(f"v_r: max={vr_max:.6e} L2={vr_l2:.6e}")
    print(f"steps={metadata['steps']} dt={metadata['dt']:.6e}")
    print(f"Results saved to {RESULTS_FILE}")
    return results


def _eval_dg(coeff, basis, px, py, domain, nx, ny, dx, dy):
    """Evaluate the conservative DG state at arbitrary points (px, py).

    Returns a tensor of shape (n, 4) with the conservative variables.
    """
    x0, x1 = domain[0]
    y0, y1 = domain[1]
    ix = torch.clamp(((px - x0) / dx).long(), 0, nx - 1)
    iy = torch.clamp(((py - y0) / dy).long(), 0, ny - 1)
    xi = 2.0 * (px - (x0 + (ix.float() + 0.5) * dx)) / dx
    eta = 2.0 * (py - (y0 + (iy.float() + 0.5) * dy)) / dy
    # Legendre values at xi, eta (degree+1 modes).
    degree = coeff.shape[2] - 1
    k = torch.arange(degree + 1, dtype=torch.float64, device=px.device)
    # Use numpy legendre for arbitrary points.
    xi_np = xi.cpu().numpy()
    eta_np = eta.cpu().numpy()
    Pk = np.polynomial.legendre.legvander(xi_np, degree)  # (n, degree+1)
    Pl = np.polynomial.legendre.legvander(eta_np, degree)  # (n, degree+1)
    Pk_t = torch.as_tensor(Pk, device=px.device, dtype=torch.float64)
    Pl_t = torch.as_tensor(Pl, device=px.device, dtype=torch.float64)
    # coeff[ix, iy, k, l, v]
    c = coeff[ix, iy]  # (n, degree+1, degree+1, 4)
    # value_v = sum_{k,l} c[k,l,v] Pk[k] Pl[l]
    vals = torch.einsum("nklv,nk,nl->nv", c, Pk_t, Pl_t)
    return vals


if __name__ == "__main__":
    override = None
    ncells_ovr = None
    if len(sys.argv) > 1:
        override = float(sys.argv[1])
    if len(sys.argv) > 2:
        ncells_ovr = int(sys.argv[2])
    run(final_time_override=override, ncells_override=ncells_ovr)
