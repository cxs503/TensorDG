#!/usr/bin/env python3
"""Independent L1-error cross-check for DG-EULER-1D-STRONG-SHOCK (m32382).

Re-runs the finest-mesh case (N=400, P2) through the solver, then computes
the relative L1 error of (rho,u,p) against an *independently* constructed
exact Riemann reference (fresh Newton star pressure + 8-point Gauss cell
averages, not reusing benchmarks/riemann_exact.py), and compares with the
value reported in results.json/verdict.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

BASE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE))

from tensordg.euler_dg_1d import solve_euler_dg_1d

GAMMA = 1.4
LEFT = (1.0, 0.0, 1000.0)
RIGHT = (1.0, 0.0, 0.01)
T = 0.012
DIAPHRAGM = 0.5
DOMAIN = (0.0, 1.0)
NCELLS = 400
DEGREE = 2
CFL = 0.5


# ---- independent exact Riemann (fresh implementation) ----
def f_p(p, state, gamma):
    rho, _, p0 = state
    a = np.sqrt(gamma * p0 / rho)
    if p > p0:
        A = 2.0 / ((gamma + 1.0) * rho)
        B = (gamma - 1.0) / (gamma + 1.0) * p0
        return (p - p0) * np.sqrt(A / (p + B))
    return 2.0 * a / (gamma - 1.0) * ((p / p0) ** ((gamma - 1.0) / (2 * gamma)) - 1.0)


def df_p(p, state, gamma):
    rho, _, p0 = state
    a = np.sqrt(gamma * p0 / rho)
    if p > p0:
        A = 2.0 / ((gamma + 1.0) * rho)
        B = (gamma - 1.0) / (gamma + 1.0) * p0
        root = np.sqrt(A / (p + B))
        return root * (1.0 - 0.5 * (p - p0) / (p + B))
    return 1.0 / (rho * a) * (p / p0) ** (-(gamma + 1.0) / (2 * gamma))


def star_pressure(left, right, gamma):
    rho_l, u_l, p_l = left
    rho_r, u_r, p_r = right
    a_l = np.sqrt(gamma * p_l / rho_l)
    a_r = np.sqrt(gamma * p_r / rho_r)
    p = max(0.5 * (p_l + p_r) - 0.125 * (u_r - u_l) * (rho_l + rho_r) * (a_l + a_r), 1e-12)
    for _ in range(200):
        f = f_p(p, left, gamma) + f_p(p, right, gamma) + (u_r - u_l)
        df = df_p(p, left, gamma) + df_p(p, right, gamma)
        p_new = p - f / df
        if p_new <= 0:
            p_new = 0.5 * p
        if abs(p_new - p) <= 1e-15 * max(1.0, p):
            return p_new
        p = p_new
    raise RuntimeError("no convergence")


def sample_exact(x, left, right, gamma):
    """Exact Riemann solution at points x (T=0.012, diaphragm=0.5)."""
    rho_l, u_l, p_l = left
    rho_r, u_r, p_r = right
    a_l = np.sqrt(gamma * p_l / rho_l)
    a_r = np.sqrt(gamma * p_r / rho_r)
    p_star, u_star = star_pressure(left, right, gamma), None
    # u_star
    u_star = 0.5 * (u_l + u_r) + 0.5 * (f_p(p_star, right, gamma) - f_p(p_star, left, gamma))
    s = (x - DIAPHRAGM) / T
    rho = np.empty_like(x)
    u = np.empty_like(x)
    p = np.empty_like(x)
    # left region (rarefaction since p_star < p_l)
    left_region = s <= u_star
    a_star = a_l * (p_star / p_l) ** ((gamma - 1.0) / (2 * gamma))
    initial = left_region & (s <= u_l - a_l)
    star = left_region & (s > u_star - a_star)
    fan = left_region & ~initial & ~star
    rho[star] = rho_l * (p_star / p_l) ** (1.0 / gamma)
    u[star] = u_star
    p[star] = p_star
    base = 2.0 / (gamma + 1.0) + (gamma - 1.0) / ((gamma + 1.0) * a_l) * (u_l - s[fan])
    rho[fan] = rho_l * base ** (2.0 / (gamma - 1.0))
    p[fan] = p_l * base ** (2.0 * gamma / (gamma - 1.0))
    u[fan] = 2.0 / (gamma + 1.0) * (a_l + 0.5 * (gamma - 1.0) * u_l + s[fan])
    rho[initial] = rho_l
    u[initial] = u_l
    p[initial] = p_l
    # right region (strong shock since p_star >> p_r)
    right_region = ~left_region
    ratio = p_star / p_r
    shock_speed = u_r + a_r * np.sqrt(
        (gamma + 1.0) / (2.0 * gamma) * ratio + (gamma - 1.0) / (2.0 * gamma))
    initial_r = right_region & (s >= shock_speed)
    star_r = right_region & ~initial_r
    rho_star_r = rho_r * ((ratio + (gamma - 1.0) / (gamma + 1.0))
                          / ((gamma - 1.0) / (gamma + 1.0) * ratio + 1.0))
    rho[star_r] = rho_star_r
    u[star_r] = u_star
    p[star_r] = p_star
    rho[initial_r] = rho_r
    u[initial_r] = u_r
    p[initial_r] = p_r
    return rho, u, p


def cell_avg_exact(ncells, left, right, gamma, qorder=8):
    """8-point Gauss cell averages of the exact solution (independent)."""
    dx = (DOMAIN[1] - DOMAIN[0]) / ncells
    centers = DOMAIN[0] + (np.arange(ncells) + 0.5) * dx
    nodes, weights = np.polynomial.legendre.leggauss(qorder)
    pts = centers[:, None] + 0.5 * dx * nodes[None, :]
    rho, u, p = sample_exact(pts.ravel(), left, right, gamma)
    rho = rho.reshape(ncells, qorder)
    u = u.reshape(ncells, qorder)
    p = p.reshape(ncells, qorder)
    return (0.5 * np.sum(rho * weights[None, :], axis=1),
            0.5 * np.sum(u * weights[None, :], axis=1),
            0.5 * np.sum(p * weights[None, :], axis=1))


def rel_l1(num, ex):
    return float(np.sum(np.abs(num - ex)) / np.sum(np.abs(ex)))


def main():
    # run the solver (finest mesh, P2)
    x, coeff, meta = solve_euler_dg_1d(
        left_state=LEFT, right_state=RIGHT,
        ncells=NCELLS, degree=DEGREE, final_time=T,
        diaphragm=DIAPHRAGM, domain=DOMAIN, cfl=CFL,
        device="cpu", dtype=torch.float64, limiter=None,
    )
    cons = coeff[:, 0, :].detach().cpu().numpy()
    rho_num = cons[:, 0]
    u_num = cons[:, 1] / rho_num
    p_num = (GAMMA - 1.0) * (cons[:, 2] - 0.5 * cons[:, 1] ** 2 / rho_num)

    # independent exact reference
    rho_ex, u_ex, p_ex = cell_avg_exact(NCELLS, LEFT, RIGHT, GAMMA)

    err = {
        "density": rel_l1(rho_num, rho_ex),
        "velocity": rel_l1(u_num, u_ex),
        "pressure": rel_l1(p_num, p_ex),
    }
    max_err = max(err.values())

    # reported values
    rep = json.load(open(BASE / "benchmarks" / "DG-EULER-1D-STRONG-SHOCK" / "results.json"))
    rep_case = next(c for c in rep["cases"] if c["ncells"] == NCELLS and c["degree"] == DEGREE)
    rep_err = {k: rep_case["errors"][k]["rel_l1"] for k in ("density", "velocity", "pressure")}

    out = {
        "independent_rel_l1": err,
        "max_independent_rel_l1": max_err,
        "reported_rel_l1": rep_err,
        "max_reported_rel_l1": rep_case["max_rel_l1"],
        "match": all(abs(err[k] - rep_err[k]) < 1e-12 for k in err),
        "tolerance": 0.05,
        "pass": max_err <= 0.05,
    }
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
