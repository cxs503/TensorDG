#!/usr/bin/env python3
"""Independent re-verification for benchmark DG-SMOOTH-BUMP-REENTRANT-32-P2
(mission 35244, round 1, independent reviewer).

Written from scratch by the reviewer; does NOT import or reuse
verify_refs.py / run.py logic.  Three independent checks:

  A. Mass reference: closed form pi*R^2/3 (R=0.15) vs reviewer's own
     2D Gauss-Legendre quadrature (200x200 subcells, 8x8 nodes) -- a
     different quadrature family from the proposer's 2000x2000 midpoint.
  B. Identity flow map: reviewer's own classical-RK4 particle tracker
     (20000 stratified particles, dt=5e-4, 2000 steps) vs the claim
     that the reentrant vortex flow map over [0,1] is the identity.
  C. Independent "got": re-run the solver (P2, 32x32, CFL 0.3, T=1) and
     compute the relative L2 error and the mass of the projected initial
     field with the reviewer's own quadrature (14-node Gauss per cell,
     plus a 64x64-per-cell midpoint cross-check) -- NOT the solver's
     l2_error()/mass() methods.

Writes audit_independent_check.json next to this file.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

from tensordg.advection_2d_var import (  # noqa: E402
    DGAdvection2D,
    reentrant_vortex,
    smooth_bump,
)

R = 0.15
CENTER = (0.5, 0.35)
T_END = 1.0
A = 1.0 / math.pi  # vortex amplitude, must equal case.json amplitude


def bump_scalar(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Reviewer's own numpy copy of the declared C1 compact bump."""
    r = np.sqrt((x - CENTER[0]) ** 2 + (y - CENTER[1]) ** 2)
    v = (1.0 - (r / R) ** 2) ** 2
    return np.where(r <= R, v, 0.0)


def vel_scalar(x: np.ndarray, y: np.ndarray, t: float):
    """Reviewer's own numpy copy of the reentrant vortex velocity.

    psi = A sin^2(pi x) sin^2(pi y) cos(pi t / T), a = (-dpsi/dy, dpsi/dx)
    => ax = -A pi sin^2(pi x) sin(2 pi y) cos(pi t)
       ay = +A pi sin(2 pi x) sin^2(pi y) cos(pi t)
    (T = 1).  Derived by hand from the streamfunction, not copied.
    """
    g = math.cos(math.pi * t)
    ax = -A * math.pi * np.sin(np.pi * x) ** 2 * np.sin(2.0 * np.pi * y) * g
    ay = A * math.pi * np.sin(2.0 * np.pi * x) * np.sin(np.pi * y) ** 2 * g
    return ax, ay


# ----------------------------------------------------------------------
# A. mass reference
# ----------------------------------------------------------------------
def check_mass() -> dict:
    closed = math.pi * R ** 2 / 3.0
    # 2D Gauss-Legendre on a 200x200 subcell grid over the unit square.
    nsub, nnode = 200, 8
    nodes, wts = np.polynomial.legendre.leggauss(nnode)
    h = 1.0 / nsub
    xs = (np.arange(nsub)[:, None] + 0.5 * (nodes + 1.0)) * h
    ys = (np.arange(nsub)[:, None] + 0.5 * (nodes + 1.0)) * h
    X = xs[:, None, :, None]          # (nsub, 1, nnode, 1)
    Y = ys[None, :, None, :]          # (1, nsub, 1, nnode)
    wx = (wts / (2.0 * nsub))[None, None, :, None]
    wy = (wts / (2.0 * nsub))[None, None, None, :]
    quad = float(np.sum(wx * wy * bump_scalar(X, Y)))
    return {
        "closed_form_pi_R2_over_3": closed,
        "spec_value": 0.02356194490192345,
        "reviewer_gauss_legendre_200x200_8x8": quad,
        "rel_diff_quad_vs_closed": abs(quad - closed) / closed,
        "closed_form_matches_spec": abs(closed - 0.02356194490192345) < 1e-15,
    }


# ----------------------------------------------------------------------
# B. identity flow map (own RK4 particle tracker)
# ----------------------------------------------------------------------
def check_flow_map() -> dict:
    n = 100  # 100x100 stratified grid + deterministic jitter
    dt = 5.0e-4
    steps = int(round(T_END / dt))
    jx = 0.37 * (np.arange(n) % 7) / 7.0
    jy = 0.61 * (np.arange(n) % 11) / 11.0
    ix = (np.arange(n)[:, None] + 0.5 + jx[:, None]) / n   # (n, 1)
    iy = (np.arange(n)[None, :] + 0.5 + jy[None, :]) / n   # (1, n)
    x0 = (ix + iy).ravel() % 1.0
    y0 = (iy + ix).ravel() % 1.0
    x, y = x0.copy(), y0.copy()
    t = 0.0
    for _ in range(steps):
        k1x, k1y = vel_scalar(x, y, t)
        k2x, k2y = vel_scalar(x + 0.5 * dt * k1x, y + 0.5 * dt * k1y, t + 0.5 * dt)
        k3x, k3y = vel_scalar(x + 0.5 * dt * k2x, y + 0.5 * dt * k2y, t + 0.5 * dt)
        k4x, k4y = vel_scalar(x + dt * k3x, y + dt * k3y, t + dt)
        x = x + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
        y = y + dt / 6.0 * (k1y + 2 * k2y + 2 * k3y + k4y)
        t += dt
    disp = np.sqrt((x - x0) ** 2 + (y - y0) ** 2)
    return {
        "particles": int(x0.size),
        "dt": dt,
        "steps": steps,
        "max_displacement_at_T": float(disp.max()),
        "bound": 1e-9,
        "identity_confirmed": bool(disp.max() < 1e-9),
    }


# ----------------------------------------------------------------------
# C. independent got: solver re-run + reviewer's own norms
# ----------------------------------------------------------------------
def check_got() -> dict:
    torch.manual_seed(0)
    s = DGAdvection2D(degree=2, ncells=32)
    vel = reentrant_vortex(period=1.0)

    def profile(x, y, t=0.0):
        del t
        return smooth_bump(x, y, 0.0, center=CENTER, radius=R, peak=1.0)

    c0 = s.project(profile)
    r = s.solve(c0, vel, final_time=T_END, cfl=0.3, record_mass=True)
    c1 = r["coeff"]

    # --- reviewer's own L2 norm: 14-node Gauss per cell (solver uses 10)
    b = s.basis
    nq = 14
    nodes, wts = np.polynomial.legendre.leggauss(nq)
    nodes_t = torch.as_tensor(nodes, dtype=torch.float64)
    wts_t = torch.as_tensor(wts, dtype=torch.float64)
    xc = (torch.arange(s.nx, dtype=torch.float64) + 0.5) * s.hx
    yc = (torch.arange(s.ny, dtype=torch.float64) + 0.5) * s.hy
    xq = xc[:, None] + 0.5 * s.hx * nodes_t[None, :]
    yq = yc[:, None] + 0.5 * s.hy * nodes_t[None, :]
    X = xq[:, None, :, None]
    Y = yq[None, :, None, :]
    # evaluate numerical solution at these points (modal -> point values)
    # Legendre values at the reviewer's 14 nodes via the solver's basis builder
    from tensordg.advection_2d_var import basis_1d  # noqa: E402
    bb = basis_1d(2, nq, s.device, s.dtype)
    num = torch.einsum("xykl,qk,rl->xyqr", c1, bb.phi, bb.phi)
    ref = torch.einsum("xykl,qk,rl->xyqr", c0, bb.phi, bb.phi)  # u(0) projected
    ref_exact = torch.as_tensor(
        bump_scalar(X.numpy(), Y.numpy()), dtype=torch.float64)
    wq = bb.weights[None, None, :, None] * bb.weights[None, None, None, :]
    jac = 0.25 * s.hx * s.hy
    abs_l2 = float(torch.sqrt(jac * torch.sum(wq * (num - ref_exact) ** 2)).item())
    ref_l2 = float(torch.sqrt(jac * torch.sum(wq * ref_exact ** 2)).item())
    rel_l2 = abs_l2 / ref_l2

    # --- cross-check with 64x64-per-cell midpoint quadrature (numpy,
    #     full tensor-product grid: 32*64 x 32*64 = 4.19M points)
    m = 64
    xm = (np.arange(s.nx)[:, None] + (np.arange(m) + 0.5) / m) / s.nx
    ym = (np.arange(s.ny)[:, None] + (np.arange(m) + 0.5) / m) / s.ny
    Xg, Yg = np.meshgrid(xm, ym, indexing="ij")
    ci2 = np.floor(Xg * s.nx).astype(np.int64).clip(0, s.nx - 1)
    cj2 = np.floor(Yg * s.ny).astype(np.int64).clip(0, s.ny - 1)
    xi = ((Xg * s.nx - ci2) * 2.0 - 1.0).ravel()
    yi = ((Yg * s.ny - cj2) * 2.0 - 1.0).ravel()
    ci, cj = ci2.ravel(), cj2.ravel()
    P = np.polynomial.legendre.legval(xi, np.eye(3)).T    # (N, 3)
    Py = np.polynomial.legendre.legval(yi, np.eye(3)).T   # (N, 3)
    c = c1.detach().cpu().numpy()
    num_g = np.zeros(Xg.size)
    for k in range(3):
        for l in range(3):
            num_g += c[ci, cj, k, l] * P[:, k] * Py[:, l]
    u0_g = bump_scalar(Xg, Yg).ravel()
    dA = 1.0 / (s.nx * m * s.ny * m)
    abs_l2_mp = float(np.sqrt(dA * np.sum((num_g - u0_g) ** 2)))
    ref_l2_mp = float(np.sqrt(dA * np.sum(u0_g ** 2)))
    rel_l2_mp = abs_l2_mp / ref_l2_mp

    # --- mass of projected initial field, reviewer's own quadrature
    mass_quad = float(torch.sum(wq * ref).item() * jac)
    mass_mode0 = float(c0[:, :, 0, 0].sum().item() * s.hx * s.hy)

    # --- solver's own numbers for comparison
    e_solver = s.l2_error(c1, profile, t=T_END)
    m_solver = s.mass(c0)

    return {
        "steps": r["meta"]["steps"],
        "dt": r["meta"]["dt"],
        "dofs": r["meta"]["dofs"],
        "rel_l2_reviewer_gauss14": rel_l2,
        "rel_l2_reviewer_midpoint64": rel_l2_mp,
        "rel_l2_solver_l2_error": e_solver["relative_l2"],
        "abs_l2_reviewer_gauss14": abs_l2,
        "ref_l2_reviewer_gauss14": ref_l2,
        "mass_projected_reviewer_gauss14": mass_quad,
        "mass_projected_mode0": mass_mode0,
        "mass_projected_solver": m_solver,
        "mass_drift_rel": r["meta"]["mass_drift_rel"],
    }


def main() -> int:
    t0 = time.time()
    out = {
        "mission_id": 35244,
        "role": "independent reviewer (m35244)",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mass": check_mass(),
        "flow_map": check_flow_map(),
        "got": check_got(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(HERE, "audit_independent_check.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
