#!/usr/bin/env python3
"""Independent re-verification for DG-ADVECT-2D-GAUSS (mission 31071, R1 audit).

Independence from run.py:
  * L2 error: fine-grid Riemann sum (1024x1024) instead of per-cell Gauss quadrature.
  * mass: fine-grid Riemann sum instead of the [0,0]-mode cell-average sum.
  * point values: own modal evaluation (separate implementation).
  * refs: recomputed analytically here (method of characteristics).
  * solver sanity: 1D integer-shift sine case (exact self-anchored solution)
    to prove the solver advects correctly, independent of this case's refs.

Writes runs/audit_independent.json.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))

from tensordg.advection_2d import solve_advection_2d  # noqa: E402


def legendre_basis(degree: int, nodes: np.ndarray) -> np.ndarray:
    """phi_k(nodes), shape (degree+1, n)."""
    out = np.empty((degree + 1, len(nodes)))
    for k in range(degree + 1):
        p = np.zeros(k + 1)
        p[k] = 1.0
        out[k] = np.polynomial.legendre.legval(nodes, p)
    return out


def modal_field(coeff: torch.Tensor, nx: int, ny: int, degree: int,
                n: int) -> np.ndarray:
    """Evaluate the modal DG field on a uniform n x n grid (own code path)."""
    vals = coeff.detach().cpu().numpy()
    nodes = (np.arange(n) + 0.5) / n
    xs = np.repeat(nodes, n)
    ys = np.tile(nodes, n)
    ix = np.minimum((xs * nx).astype(int), nx - 1)
    iy = np.minimum((ys * ny).astype(int), ny - 1)
    xi = 2.0 * (xs * nx - ix) - 1.0
    eta = 2.0 * (ys * ny - iy) - 1.0
    px = legendre_basis(degree, xi)
    py = legendre_basis(degree, eta)
    # unum[i] = sum_{kl} vals[ix,iy,k,l] px[k,i] py[l,i]
    unum = np.einsum("ikl,ki,li->i", vals[ix, iy], px, py)
    return unum


def main() -> int:
    case = json.loads((CASE_DIR / "case.json").read_text(encoding="utf-8"))
    p = case["params"]
    sigma0 = p["sigma0"]
    center0 = tuple(p["center"])
    velocity = tuple(p["velocity"])
    T = p["final_time"]
    centerT = (center0[0] + velocity[0] * T, center0[1] + velocity[1] * T)

    # ---- refs, recomputed analytically (method of characteristics) --------
    # u(x,y,t) = u0(x - a t, y - b t): translated Gaussian, amplitude & width
    # unchanged. Peak = 1.0; at r = sigma0: exp(-sigma0^2/(2 sigma0^2)) =
    # exp(-0.5); mass on R^2 = 2*pi*sigma0^2 (tail beyond unit square is
    # exp(-(0.5/sigma0)^2/2) = exp(-12.5) ~ 3.7e-6 of peak: negligible).
    ref_peak = 1.0
    ref_r = math.exp(-0.5)
    ref_mass = 2.0 * math.pi * sigma0 ** 2

    # ---- main run (spec configuration, untouched) --------------------------
    t0 = time.time()
    _, _, coeff, meta = solve_advection_2d(
        ncells=p["ncells"], degree=p["degree"], final_time=T,
        velocity=velocity, cfl=p["cfl"], device="cpu",
        dtype=torch.float64,
        initial=lambda x, y: torch.exp(
            -(((x - center0[0]) ** 2 + (y - center0[1]) ** 2)
              / (2.0 * sigma0 ** 2))),
        lengths=(1.0, 1.0),
    )
    nx, ny = meta["ncells"]
    wall = time.time() - t0

    # ---- independent fine-grid evaluation ----------------------------------
    n = 1024
    unum = modal_field(coeff, nx, ny, p["degree"], n)
    xs = np.repeat((np.arange(n) + 0.5) / n, n)
    ys = np.tile((np.arange(n) + 0.5) / n, n)
    r2 = (xs - centerT[0]) ** 2 + (ys - centerT[1]) ** 2
    uex = np.exp(-r2 / (2.0 * sigma0 ** 2))
    dA = 1.0 / (n * n)

    # dA cancels in the ratio: sqrt(sum(err^2 dA) / sum(uex^2 dA))
    l2_rel = float(np.sqrt(np.sum((unum - uex) ** 2) / np.sum(uex ** 2)))
    mass = float(np.sum(unum) * dA)

    # ---- point values (own modal evaluation at exact points) ---------------
    def point_value(x: float, y: float) -> float:
        ix = min(int(x * nx), nx - 1)
        iy = min(int(y * ny), ny - 1)
        xi = 2.0 * (x * nx - ix) - 1.0
        eta = 2.0 * (y * ny - iy) - 1.0
        px = legendre_basis(p["degree"], np.array([xi])).ravel()
        py = legendre_basis(p["degree"], np.array([eta])).ravel()
        return float(np.einsum("kl,k,l->", coeff[ix, iy].detach().cpu().numpy(),
                               px, py))

    peak = point_value(centerT[0], centerT[1])
    val_r = point_value(0.85, 0.625)
    imax = int(np.argmax(unum))
    peak_fine = float(unum[imax])
    peak_fine_loc = (float(xs[imax]), float(ys[imax]))

    # ---- solver sanity: 1D integer-shift sine (self-anchored exact) --------
    # u0 = sin(2*pi*x), v = (1, 0), T = 1 -> exact u = sin(2*pi*x) (periodic).
    _, _, c1, m1 = solve_advection_2d(
        ncells=32, degree=2, final_time=1.0, velocity=(1.0, 0.0),
        cfl=0.08, device="cpu", dtype=torch.float64,
        initial=lambda x, y: torch.sin(2.0 * math.pi * x),
        lengths=(1.0, 1.0),
    )
    unum1 = modal_field(c1, 32, 32, 2, 512)
    xs1 = np.repeat((np.arange(512) + 0.5) / 512, 512)
    uex1 = np.sin(2.0 * math.pi * xs1)
    sine_l2 = float(np.sqrt(np.mean((unum1 - uex1) ** 2)
                            / np.mean(uex1 ** 2)))

    rel = {
        "peak_at_translated_center": abs(peak - ref_peak) / ref_peak,
        "value_at_r0.1": abs(val_r - ref_r) / ref_r,
        "total_mass": abs(mass - ref_mass) / ref_mass,
        "relative_l2_error": l2_rel,  # ref ideal = 0
    }
    tol = case["tolerance"]["rel_tol"]
    out = {
        "mission_id": 31071,
        "round": 1,
        "independent": True,
        "method": {
            "l2": "1024x1024 fine-grid Riemann sum (own modal evaluation)",
            "mass": "1024x1024 fine-grid Riemann sum",
            "points": "own modal evaluation at exact points",
            "refs": "analytic, method of characteristics",
        },
        "refs": {"peak": ref_peak, "r0.1": ref_r, "mass": ref_mass},
        "got": {"peak": peak, "r0.1": val_r, "mass": mass, "l2": l2_rel,
                "peak_fine_grid_max": peak_fine,
                "peak_fine_grid_loc": peak_fine_loc},
        "rel_error": rel,
        "tolerance": tol,
        "all_within_tol": all(v <= tol for v in rel.values()),
        "solver_sanity_sine_integer_shift_l2": sine_l2,
        "solver_sanity_steps": m1["steps"],
        "main_steps": meta["steps"],
        "main_dt": meta["dt"],
        "wall_seconds": wall,
    }
    (CASE_DIR / "runs" / "audit_independent.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0 if out["all_within_tol"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
