#!/usr/bin/env python3
"""Independent re-verification of BENCH-DG-ADVECT-2D-CONSERVE (R2, m35862).

Deliberately does NOT reuse run.py's measurement code. Three independent
lines of evidence:

A. DG solver (tensordg.advection_2d.solve_advection_2d) with my own
   measurement code (different code path from run.py):
   A1. mass via modal cell-average mode:  M = hx*hy*sum(c00)
   A2. mass via field reconstruction + Gauss quadrature (independent of c00)
   A3. L2 relative error of u(T) vs exact u0 (shift (1,1) == identity mod 1)
B. Fully independent PDE-level check: 1st-order upwind finite differences
   (pure numpy, no torch, no TensorDG code) on a 200x200 grid:
   B1. mass drift over one period
   B2. L2 error of u(T) vs u(0)   (O(h) expected for 1st-order upwind)
C. Analytic invariants of the prescribed profile (numpy quadrature):
   C1. integral(u0) = 0
   C2. integral(|u0|) = (2/pi)^2
   C3. ||u0||_2 = 0.5

Writes audit/independent_results.json.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

CASE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CASE_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

import os
torch.set_num_threads(min(4, os.cpu_count() or 1))

from tensordg.advection_2d import solve_advection_2d  # noqa: E402

VELOCITY = (1.0, 1.0)
T = 1.0
GRID = (100, 100)
P = 2
CFL = 0.5


def u0(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.sin(2.0 * np.pi * x) * np.sin(2.0 * np.pi * y)


# ---------------------------------------------------------------------------
# A. DG solver, my own measurements
# ---------------------------------------------------------------------------
def dg_mass_modal(coeff: np.ndarray) -> float:
    """M = hx*hy * sum over cells of the (0,0) modal coefficient (cell avg)."""
    nx, ny = coeff.shape[:2]
    hx, hy = 1.0 / nx, 1.0 / ny
    return float(hx * hy * np.sum(coeff[:, :, 0, 0]))


def dg_mass_quadrature(coeff: np.ndarray, nq: int = 12) -> float:
    """M via reconstructing the field at Gauss nodes and integrating.

    Independent of the c00 convention: builds the point values
    u(xq, yq) = sum_kl c_kl P_k(xq) P_l(yq) and applies the quadrature
    weights directly.
    """
    nx, ny = coeff.shape[:2]
    degree = coeff.shape[2] - 1
    hx, hy = 1.0 / nx, 1.0 / ny
    nodes, weights = np.polynomial.legendre.leggauss(nq)
    # basis values P_k at nodes
    basis = np.stack([
        np.polynomial.legendre.legval(nodes, np.r_[np.zeros(k), 1.0])
        for k in range(degree + 1)
    ], axis=1)  # (nq, degree+1)
    # point values on the tensor-product nodes
    vals = np.einsum("xykl,qk,rl->xyqr", coeff, basis, basis)
    return float(hx * hy * np.sum(vals * weights[:, None] * weights[None, :]))


def dg_l2_rel(coeff: np.ndarray, nq: int = 12) -> dict:
    """Relative L2 error of u(T) against u0 (exact shift (1,1) == 0 mod 1)."""
    nx, ny = coeff.shape[:2]
    degree = coeff.shape[2] - 1
    hx, hy = 1.0 / nx, 1.0 / ny
    nodes, weights = np.polynomial.legendre.leggauss(nq)
    basis = np.stack([
        np.polynomial.legendre.legval(nodes, np.r_[np.zeros(k), 1.0])
        for k in range(degree + 1)
    ], axis=1)
    xc = (np.arange(nx) + 0.5) * hx
    yc = (np.arange(ny) + 0.5) * hy
    xq = xc[:, None, None, None] + 0.5 * hx * nodes[None, None, :, None]
    yq = yc[None, :, None, None] + 0.5 * hy * nodes[None, None, None, :]
    num = np.einsum("xykl,qk,rl->xyqr", coeff, basis, basis)
    exact = u0(xq, yq)  # u(T=1) = u0 exactly (one full period)
    w2 = 0.25 * hx * hy * weights[:, None] * weights[None, :]
    err = float(np.sqrt(np.sum(w2 * (num - exact) ** 2)))
    norm = float(np.sqrt(np.sum(w2 * exact ** 2)))
    return {"absolute_l2": err, "exact_l2": norm, "relative_l2": err / norm}


def part_a() -> dict:
    t0 = time.time()
    _, _, c0, _ = solve_advection_2d(
        ncells=GRID, degree=P, final_time=0.0, velocity=VELOCITY,
        cfl=CFL, dtype=torch.float64,
        initial=lambda x, y: torch.sin(2.0 * math.pi * x) * torch.sin(2.0 * math.pi * y),
    )
    _, _, cT, meta = solve_advection_2d(
        ncells=GRID, degree=P, final_time=T, velocity=VELOCITY,
        cfl=CFL, dtype=torch.float64,
        initial=lambda x, y: torch.sin(2.0 * math.pi * x) * torch.sin(2.0 * math.pi * y),
    )
    c0n, cTn = c0.numpy(), cT.numpy()
    m0_modal, mT_modal = dg_mass_modal(c0n), dg_mass_modal(cTn)
    m0_quad, mT_quad = dg_mass_quadrature(c0n), dg_mass_quadrature(cTn)
    l2 = dg_l2_rel(cTn)
    l1_scale = (2.0 / math.pi) ** 2
    return {
        "steps": meta["steps"], "dt": meta["dt"],
        "wall_seconds": time.time() - t0,
        "mass_modal": {"M0": m0_modal, "MT": mT_modal,
                       "drift_abs": abs(mT_modal - m0_modal),
                       "mass_error_L1norm": abs(mT_modal - m0_modal) / l1_scale},
        "mass_quadrature": {"M0": m0_quad, "MT": mT_quad,
                            "drift_abs": abs(mT_quad - m0_quad),
                            "mass_error_L1norm": abs(mT_quad - m0_quad) / l1_scale},
        "l2_rel_err": l2,
        "l1_scale_analytic": l1_scale,
    }


# ---------------------------------------------------------------------------
# B. independent 1st-order upwind FD (pure numpy)
# ---------------------------------------------------------------------------
def part_b(n: int = 200, cfl: float = 0.5) -> dict:
    h = 1.0 / n
    dt = cfl * h
    steps = int(round(T / dt))
    x = (np.arange(n) + 0.5) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    u = u0(X, Y)
    m0 = h * h * u.sum()
    for _ in range(steps):
        um = np.roll(u, 1, axis=0)
        vm = np.roll(u, 1, axis=1)
        u = u - cfl * (u - um) - cfl * (u - vm)
    mT = h * h * u.sum()
    err = float(np.sqrt(h * h * np.sum((u - u0(X, Y)) ** 2)))
    norm = float(np.sqrt(h * h * np.sum(u0(X, Y) ** 2)))
    return {
        "n": n, "steps": steps, "dt": dt,
        "mass_drift_abs": abs(mT - m0),
        "mass_error_L1norm": abs(mT - m0) / (2.0 / math.pi) ** 2,
        "l2_rel_err_uT_vs_u0": err / norm,
        "note": "1st-order upwind FD, pure numpy; O(h) L2 error expected",
    }


# ---------------------------------------------------------------------------
# C. analytic invariants (numpy quadrature)
# ---------------------------------------------------------------------------
def part_c(nq: int = 64) -> dict:
    nodes, weights = np.polynomial.legendre.leggauss(nq)
    x = 0.5 * (nodes + 1.0)
    w = 0.5 * weights
    f = np.sin(2.0 * np.pi * x)
    int_sin = float(np.sum(w * f))
    int_abs_sin = float(np.sum(w * np.abs(f)))
    int_sin2 = float(np.sum(w * f * f))
    return {
        "integral_u0": int_sin * int_sin,
        "integral_abs_u0": int_abs_sin ** 2,
        "integral_abs_u0_analytic": (2.0 / math.pi) ** 2,
        "l2_norm_u0": math.sqrt(int_sin2 * int_sin2),
        "l2_norm_u0_analytic": 0.5,
    }


def main() -> int:
    out = {"mission_id": 35862, "round": 2, "role": "independent_recheck"}
    out["C_analytic_invariants"] = part_c()
    out["B_fd_upwind_numpy"] = part_b()
    out["A_dg_solver_own_measurements"] = part_a()
    a = out["A_dg_solver_own_measurements"]
    b = out["B_fd_upwind_numpy"]
    out["gate"] = {
        "mass_error_L1norm": a["mass_modal"]["mass_error_L1norm"],
        "rel_tol": 1e-10,
        "pass": bool(a["mass_modal"]["mass_error_L1norm"] <= 1e-10
                 and a["mass_modal"]["drift_abs"] <= 1e-10),
    }
    out["cross_consistency"] = {
        "modal_vs_quadrature_mass_drift_agree":
            bool(abs(a["mass_modal"]["drift_abs"] - a["mass_quadrature"]["drift_abs"]) < 1e-15),
        "fd_mass_drift_same_order":
            bool(b["mass_drift_abs"] < 1e-12),
    }
    dest = Path(__file__).resolve().parent / "independent_results.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in
                      ("C_analytic_invariants", "B_fd_upwind_numpy", "gate",
                       "cross_consistency")}, indent=2))
    print("A: mass_modal drift =", a["mass_modal"]["drift_abs"],
          " L2 rel =", a["l2_rel_err"]["relative_l2"])
    print("wrote", dest)
    return 0 if out["gate"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
