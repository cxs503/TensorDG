#!/usr/bin/env python3
"""R3 independent re-verification of DG-AD-DIFF-1D-PE100 (mission m30668).

Independence measures:
  * L2 error recomputed with a 32-point Gauss-Legendre quadrature per cell
    (the solver's own advection_diffusion_error uses 9 points).
  * Exact L2 norm from the closed form
        ||u||^2 = [e^{2P}/(2P) - 2(e^P-1)/P + 1] / (e^P - 1)^2
    evaluated with mpmath at 60 digits (no float64 cancellation).
  * Exact solution cross-checked against scipy.integrate.solve_bvp
    (a completely independent numerical ODE path).
  * Face-flux consistency: DG face fluxes vs the analytic constant flux
    J = a*(g_L - (g_R-g_L)/(e^P-1)).
  * Sensitivity: 40 cells P2 and 20 cells P3, same independent quadrature.
"""
import json
import math
import sys
from pathlib import Path

import mpmath
import numpy as np
import torch
from scipy.integrate import solve_bvp

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))

from tensordg.advection_diffusion_1d import (
    solve_advection_diffusion_1d,
    exact_solution,
    exact_flux,
    boundary_layer_mesh,
    face_fluxes,
)

PE, SPEED, GL, GR, PEN = 100.0, 1.0, 0.0, 1.0, 20.0
NQ = 32  # independent quadrature order


def my_l2(ncells, degree, mesh="shishkin"):
    """Solve + L2 error with my own NQ-point Gauss-Legendre quadrature."""
    edges = (torch.tensor(boundary_layer_mesh(ncells, PE, C=2.0), dtype=torch.float64)
             if mesh == "shishkin" else None)
    centers, coeff, meta = solve_advection_diffusion_1d(
        ncells=ncells, degree=degree, peclet=PE, speed=SPEED,
        left_value=GL, right_value=GR, penalty=PEN, cell_edges=edges)
    h = (torch.diff(edges) if edges is not None
         else torch.full((ncells,), 1.0 / ncells, dtype=torch.float64))
    nodes, weights = np.polynomial.legendre.leggauss(NQ)
    nodes = torch.as_tensor(nodes, dtype=torch.float64)
    weights = torch.as_tensor(weights, dtype=torch.float64)
    # modal Legendre values at my quadrature nodes
    phi = torch.stack([
        torch.as_tensor(np.polynomial.legendre.legval(
            nodes.numpy(), np.r_[np.zeros(k), 1.0]), dtype=torch.float64)
        for k in range(degree + 1)
    ], dim=1)
    u_h = coeff @ phi.T
    x = centers[:, None] + 0.5 * h[:, None] * nodes[None, :]
    u_ex = exact_solution(x, PE, SPEED, GL, GR)
    err2 = float(0.5 * torch.sum(h[:, None] * weights[None, :] * (u_h - u_ex) ** 2))
    norm2 = float(0.5 * torch.sum(h[:, None] * weights[None, :] * u_ex ** 2))
    return math.sqrt(err2), math.sqrt(norm2), math.sqrt(err2) / math.sqrt(norm2)


def analytic_l2_norm():
    """Closed-form exact L2 norm at 60-digit precision."""
    mpmath.mp.dps = 60
    P = mpmath.mpf(PE)
    num = mpmath.exp(2 * P) / (2 * P) - 2 * (mpmath.exp(P) - 1) / P + 1
    den = (mpmath.exp(P) - 1) ** 2
    return float(mpmath.sqrt(num / den))


def bvp_crosscheck():
    """Solve a u' - D u'' = 0 with scipy solve_bvp; compare to exact formula."""
    D = SPEED / PE

    def fun(x, y):
        return np.vstack([y[1], SPEED * y[1] / D - 0.0 * y[0]])

    def bc(ya, yb):
        return np.array([ya[0] - GL, yb[0] - GR])

    x = np.linspace(0, 1, 400)
    u0 = (np.exp(PE * x) - 1) / (np.exp(PE) - 1)
    sol = solve_bvp(fun, bc, x, np.vstack([u0, PE * u0 / (np.exp(PE) - 1)]),
                    max_nodes=20000)
    exact = (np.exp(PE * sol.x) - 1) / (np.exp(PE) - 1)
    return float(np.max(np.abs(sol.y[0] - exact))), sol.status


def main():
    out = {}

    # 1) main configuration, independent quadrature
    err, norm, rel = my_l2(20, 2, "shishkin")
    out["main"] = {"abs_l2": err, "exact_l2_mine": norm, "rel_l2_mine": rel}

    # 2) analytic exact L2 norm
    out["exact_l2_analytic_60d"] = analytic_l2_norm()

    # 3) solver's own numbers (for comparison only)
    from tensordg.advection_diffusion_1d import advection_diffusion_error
    edges = torch.tensor(boundary_layer_mesh(20, PE, C=2.0), dtype=torch.float64)
    centers, coeff, _ = solve_advection_diffusion_1d(
        ncells=20, degree=2, peclet=PE, speed=SPEED, left_value=GL,
        right_value=GR, penalty=PEN, cell_edges=edges)
    out["solver_own"] = advection_diffusion_error(
        centers, coeff, peclet=PE, speed=SPEED, left_value=GL,
        right_value=GR, cell_edges=edges)

    # 4) BVP cross-check of the reference formula
    out["bvp_max_dev"] = bvp_crosscheck()

    # 5) face-flux consistency (independent invariant)
    J_exact = exact_flux(PE, SPEED, GL, GR)
    J_faces = face_fluxes(coeff, PE, SPEED, cell_edges=edges)
    out["flux"] = {
        "J_exact": J_exact,
        "J_face_min": float(J_faces.min()),
        "J_face_max": float(J_faces.max()),
        "J_spread": float((J_faces.max() - J_faces.min()).abs()),
    }

    # 6) sensitivity
    e40, n40, r40 = my_l2(40, 2, "shishkin")
    e3, n3, r3 = my_l2(20, 3, "shishkin")
    out["sensitivity"] = {
        "40c_P2": {"rel_l2": r40},
        "20c_P3": {"rel_l2": r3},
    }

    print(json.dumps(out, indent=2))
    with open(Path(__file__).with_name("audit_m30668_independent.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
