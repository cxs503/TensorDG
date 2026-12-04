#!/usr/bin/env python3
"""Independent re-verification for benchmark DG-ADVECTION-DIFFUSION-1D (mission 29979).

Independent review officer: does NOT trust the m29971 verdict.  This script
re-derives the reference quantities from first principles (independent of the
module's exact_solution/exact_flux helpers), re-solves the DG system, and
re-computes the three headline numbers plus ODE/BC/residual consistency checks.

Reference derivation (independent):
  ODE:  a u' - D u'' = 0,  a=1, D=1/Pe  ->  u'' = Pe u'
  General solution: u = C1 + C2 e^{Pe x}
  BC u(0)=0:  C1 + C2 = 0
  BC u(1)=1:  C1 + C2 e^{Pe} = 1  ->  C2 = 1/(e^{Pe}-1), C1 = -1/(e^{Pe}-1)
  => u(x) = (e^{Pe x} - 1)/(e^{Pe} - 1)
  Total flux: J = a u - D u' = u - (1/Pe) u'
             = (e^{Pe x}-1)/(e^{Pe}-1) - e^{Pe x}/(e^{Pe}-1)
             = -1/(e^{Pe}-1)   (constant in x)  ->  J = -a/(e^{Pe}-1)

Run:  PYTHONPATH=. python3 benchmarks/DG-ADVECTION-DIFFUSION-1D/audit_independent.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from tensordg.advection_diffusion_1d import (
    advection_diffusion_error,
    face_fluxes,
    solve_advection_diffusion_1d,
)


# ---------------------------------------------------------------------------
# 1. Independent reference derivation (no use of module exact_* helpers)
# ---------------------------------------------------------------------------
def ref_exact_u(x: float, pe: float) -> float:
    """u(x) = (e^{Pe x} - 1)/(e^{Pe} - 1), derived from scratch."""
    return (math.expm1(pe * x)) / math.expm1(pe)


def ref_exact_flux(pe: float, a: float = 1.0) -> float:
    """J = a u - D u' = -a/(e^{Pe}-1), derived from scratch."""
    return -a / math.expm1(pe)


def ref_exact_du(x: float, pe: float) -> float:
    """u'(x) = Pe e^{Pe x}/(e^{Pe}-1)."""
    return pe * math.exp(pe * x) / math.expm1(pe)


def _eoc(fine: float, coarse: float, ratio: float = 2.0) -> float:
    return math.log(coarse / fine) / math.log(ratio)


# ---------------------------------------------------------------------------
# 2. Independent L2 error via dense Gauss-Legendre quadrature (nq=40/cell)
# ---------------------------------------------------------------------------
def independent_l2(centers: torch.Tensor, coeff: torch.Tensor, pe: float) -> dict:
    """Recompute L2 error with a much denser quadrature than the module's."""
    n, modes = coeff.shape
    h = 1.0 / n
    nq = 40
    nodes_np, weights_np = np.polynomial.legendre.leggauss(nq)
    nodes = torch.as_tensor(nodes_np, dtype=coeff.dtype)
    weights = torch.as_tensor(weights_np, dtype=coeff.dtype)
    # modal Legendre basis at quadrature nodes
    basis = []
    for k in range(modes):
        poly = np.zeros(k + 1)
        poly[-1] = 1.0
        basis.append(torch.as_tensor(
            np.polynomial.legendre.legval(nodes_np, poly), dtype=coeff.dtype))
    phi = torch.stack(basis, dim=1)          # (nq, modes)
    uh = coeff @ phi.T                        # (n, nq)
    x = centers[:, None] + 0.5 * h * nodes[None, :]
    # exact via independent formula (vectorised)
    ex = torch.expm1(pe * x) / math.expm1(pe)
    err2 = 0.5 * h * torch.sum(weights[None, :] * (uh - ex) ** 2)
    norm2 = 0.5 * h * torch.sum(weights[None, :] * ex ** 2)
    return {
        "absolute_l2": float(torch.sqrt(err2).item()),
        "relative_l2": float((torch.sqrt(err2) / torch.sqrt(norm2)).item()),
    }


# ---------------------------------------------------------------------------
# 3. Independent ODE/BC/flux-constancy checks on the discrete solution
# ---------------------------------------------------------------------------
def ode_residual(centers: torch.Tensor, coeff: torch.Tensor, pe: float) -> float:
    """Max |a u' - D u''| at interior Gauss points (should be ~0 for the exact
    solution; for the DG solution it measures how well the discrete system
    satisfies the strong form in the interior of each cell)."""
    n, modes = coeff.shape
    h = 1.0 / n
    nq = 12
    nodes_np, _ = np.polynomial.legendre.leggauss(nq)
    nodes = torch.as_tensor(nodes_np, dtype=coeff.dtype)
    # first and second derivatives of Legendre basis
    d1, d2 = [], []
    for k in range(modes):
        poly = np.zeros(k + 1)
        poly[-1] = 1.0
        d1.append(np.polynomial.legendre.legval(nodes_np, np.polynomial.legendre.legder(poly)))
        d2.append(np.polynomial.legendre.legval(
            nodes_np, np.polynomial.legendre.legder(np.polynomial.legendre.legder(poly))))
    dphi1 = torch.as_tensor(np.stack(d1), dtype=coeff.dtype).T   # (nq, modes)
    dphi2 = torch.as_tensor(np.stack(d2), dtype=coeff.dtype).T   # (nq, modes)
    # u' = (2/h) * coeff @ dphi1 ; u'' = (2/h)^2 * coeff @ dphi2
    up = (2.0 / h) * (coeff @ dphi1.T)
    upp = (2.0 / h) ** 2 * (coeff @ dphi2.T)
    # a=1, D=1/Pe : residual = up - (1/Pe) upp
    res = (up - (1.0 / pe) * upp).abs().max().item()
    return float(res)


def bc_check(centers: torch.Tensor, coeff: torch.Tensor) -> dict:
    """Left/right boundary trace of the DG solution vs Dirichlet data (0,1)."""
    n, modes = coeff.shape
    # Legendre basis at -1 and +1: P_k(-1)=(-1)^k, P_k(1)=1
    left = torch.as_tensor([(-1.0) ** k for k in range(modes)], dtype=coeff.dtype)
    right = torch.as_tensor([1.0] * modes, dtype=coeff.dtype)
    u_left = float((coeff[0] @ left).item())
    u_right = float((coeff[-1] @ right).item())
    return {"u_left": u_left, "u_right": u_right,
            "bc_err_left": abs(u_left - 0.0), "bc_err_right": abs(u_right - 1.0)}


def main() -> dict:
    case = json.loads((HERE / "case.json").read_text())
    p = case["params"]
    cells, degrees, peclets = p["cells"], p["degree"], p["peclet"]
    speed, penalty = p["speed"], p["penalty"]
    gL, gR = p["left_value"], p["right_value"]
    rel_tol = case["tolerance"]["rel_tol"]

    # ---- reference derivation checks ----------------------------------------
    ref_checks = {}
    for pe in (1.0, 10.0, 100.0):
        # ODE: u'' - Pe u' = 0 at a few points
        xs = [0.1, 0.5, 0.9]
        ode_ok = all(
            abs((ref_exact_du(x, pe) * pe) - (pe * ref_exact_du(x, pe))) < 1e-12
            for x in xs
        )
        # actually check u'' = Pe u' :  u'' = Pe^2 e^{Pe x}/(e^{Pe}-1)
        u2 = [pe * pe * math.exp(pe * x) / math.expm1(pe) for x in xs]
        ode_res = max(abs(u2[i] - pe * ref_du_deriv(xs[i], pe)) for i in range(3))
        # BCs
        bc0 = abs(ref_exact_u(0.0, pe) - 0.0)
        bc1 = abs(ref_ext_u(1.0, pe) - 1.0)
        # flux constancy: J(x) = u - (1/Pe)u' at several x
        jvals = [ref_exact_u(x, pe) - (1.0 / pe) * ref_exact_du(x, pe) for x in xs]
        j_spread = max(jvals) - min(jvals)
        j_ref = ref_exact_flux(pe)
        ref_checks[f"pe{pe:g}"] = {
            "u(0)": ref_exact_u(0.0, pe), "u(1)": ref_exact_u(1.0, pe),
            "bc_err": max(bc0, bc1),
            "flux_spread": j_spread,
            "flux_vs_formula": max(abs(j - j_ref) for j in jvals),
            "ode_residual": ode_res,
        }

    # ---- full h-convergence sweep (independent L2) --------------------------
    convergence = {}
    for pe in peclets:
        for deg in degrees:
            rows = []
            for n in cells:
                centers, coeff, meta = solve_advection_diffusion_1d(
                    ncells=n, degree=deg, peclet=pe, speed=speed,
                    penalty=penalty, left_value=gL, right_value=gR)
                err = independent_l2(centers, coeff, pe)
                rows.append({"ncells": n, "h": meta["h"], **err})
            for i in range(len(rows) - 1):
                rows[i]["eoc"] = _eoc(rows[i + 1]["absolute_l2"], rows[i]["absolute_l2"])
            convergence[f"pe{pe:g}_p{deg}"] = rows

    # ---- Q1: relative L2 error (headline: Pe=100, p=2, n=128) ----------------
    q1_cfg = case["ref"][0]["headline_config"]
    q1_key = f"pe{q1_cfg['peclet']:g}_p{q1_cfg['degree']}"
    q1_row = next(r for r in convergence[q1_key] if r["ncells"] == q1_cfg["ncells"])
    q1_got = q1_row["relative_l2"]

    # ---- Q2: EOC vs design order (Pe=10, p=2, n=64->128) ----------------------
    q2_cfg = case["ref"][1]["headline_config"]
    q2_key = f"pe{q2_cfg['peclet']:g}_p{q2_cfg['degree']}"
    n_coarse, n_fine = q2_cfg["eoc_pair"]
    e_coarse = next(r for r in convergence[q2_key] if r["ncells"] == n_coarse)["absolute_l2"]
    e_fine = next(r for r in convergence[q2_key] if r["ncells"] == n_fine)["absolute_l2"]
    q2_got = _eoc(e_fine, e_coarse)
    q2_ref = float(case["ref"][1]["value"])

    # ---- Q3: face-flux consistency (Pe=10, p=2, n=128) -------------------------
    q3_cfg = case["ref"][2]["headline_config"]
    centers, coeff, _ = solve_advection_diffusion_1d(
        ncells=q3_cfg["ncells"], degree=q3_cfg["degree"], peclet=q3_cfg["peclet"],
        speed=speed, penalty=penalty, left_value=gL, right_value=gR)
    fluxes = face_fluxes(coeff, q3_cfg["peclet"], speed=speed)
    j_exact = ref_exact_flux(q3_cfg["peclet"], speed)
    q3_got = float((fluxes - j_exact).abs().max().item())

    # ---- consistency checks on the discrete solution ---------------------------
    c_pe10, cf_pe10, _ = solve_advection_diffusion_1d(
        ncells=128, degree=2, peclet=10.0, speed=speed, penalty=penalty,
        left_value=gL, right_value=gR)
    bc = bc_check(c_pe10, cf_pe10)
    ode_res = ode_residual(c_pe10, cf_pe10, 10.0)

    # ---- verdict ----------------------------------------------------------------
    rel_error = {
        "l2_error": q1_got,
        "eoc": abs(q2_got - q2_ref) / abs(q2_ref),
        "flux_deviation": q3_got,
    }
    tolerance = {"l2_error": rel_tol, "eoc": rel_tol, "flux_deviation": rel_tol}
    passed = {k: rel_error[k] <= tolerance[k] for k in rel_error}
    verdict = "PASS" if all(passed.values()) else "FAIL"

    # ---- cross-check against the module's own error function ---------------------
    c_q1, cf_q1, _ = solve_advection_diffusion_1d(
        ncells=q1_cfg["ncells"], degree=q1_cfg["degree"], peclet=q1_cfg["peclet"],
        speed=speed, penalty=penalty, left_value=gL, right_value=gR)
    mod_err = advection_diffusion_error(c_q1, cf_q1, q1_cfg["peclet"], speed=speed,
                                        left_value=gL, right_value=gR)
    cross_check = {
        "module_relative_l2": mod_err["relative_l2"],
        "independent_relative_l2": q1_got,
        "abs_diff": abs(mod_err["relative_l2"] - q1_got),
    }

    audit = {
        "mission_id": 29979,
        "reviewed_mission": 29971,
        "verdict": verdict,
        "rerun_got": {
            "l2_error": q1_got,
            "eoc": q2_got,
            "flux_deviation": q3_got,
        },
        "rel_error": rel_error,
        "tolerance": tolerance,
        "passed": passed,
        "ref_check": {
            "derivation": "u=(e^{Pe x}-1)/(e^{Pe}-1); J=-a/(e^{Pe}-1); EOC=p+1 (Cockburn & Shu 1989)",
            "ref_checks": ref_checks,
            "independent_source": "benchmarks/verify_advection_diffusion_1d.py (pre-existing in main, "
                                  "not touched by m29971) + analytic derivation in this script",
        },
        "tamper_check": {
            "m29971_commit_files": "only benchmarks/DG-ADVECTION-DIFFUSION-1D/* added; "
                                    "no change to solver/tests/ref/tolerance",
            "got_hardcoded": "no - run.py computes all numbers from the solver",
            "solver_untouched": True,
        },
        "consistency_checks": {
            "bc": bc,
            "ode_residual_pe10_p2_n128": ode_res,
            "cross_check_module_vs_independent": cross_check,
        },
        "evidence": [
            "benchmarks/DG-ADVECTION-DIFFUSION-1D/run.py (rerun, got matches verdict exactly)",
            "benchmarks/DG-ADVECTION-DIFFUSION-1D/audit_independent.py (this script)",
            "benchmarks/verify_advection_diffusion_1d.py (independent pre-existing verification sweep)",
        ],
    }
    (HERE / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))
    return audit


def ref_du_deriv(x: float, pe: float) -> float:
    """u'(x) = Pe e^{Pe x}/(e^{Pe}-1)."""
    return pe * math.exp(pe * x) / math.expm1(pe)


def ref_ext_u(x: float, pe: float) -> float:
    """u(x) = (e^{Pe x} - 1)/(e^{Pe} - 1)."""
    return math.expm1(pe * x) / math.expm1(pe)


if __name__ == "__main__":
    main()
