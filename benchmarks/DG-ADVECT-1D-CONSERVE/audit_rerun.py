#!/usr/bin/env python3
"""Independent re-audit of benchmark DG-ADVECT-1D-CONSERVE (mission m35848).

Does NOT import the benchmark runner's helpers (compute_mass / compute_l2_norm_u0)
and does NOT call tensordg.advection_1d.l2_error: the post-processing here is an
independent high-order Gauss-Legendre evaluation of the modal state, so a defect
in the runner's quadrature or normalisation cannot hide.

Checks performed:
  1. exact rerun of the declared configuration (grid=200, P=2, CFL=0.5, T=1)
  2. independent mass integral of u_h(0) and u_h(T) (spec: relative mass error;
     absolute when integral(u(0)) == 0)
  3. independent L2_rel_err under both readings of the spec quantity:
       (a) ||u_h(T) - u_exact(T)||_2 / ||u(0)||_2
       (b) ||u_h(T) - u_h(0)||_2 / ||u_h(0)||_2   (spec literal, ||u(T)-u(0)||)
  4. grid convergence (50/100/200/400) and CFL sensitivity (0.25/0.5/1.0)
  5. non-zero-mean initial data (1 + sin) to exercise the *relative* mass test
  6. module provenance: which tensordg the repo actually imports
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

CASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CASE_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))

import tensordg  # noqa: E402
from tensordg.advection_1d import solve_advection  # noqa: E402

NQ = 24


def _basis(nq, degree):
    xn, wn = np.polynomial.legendre.leggauss(nq)
    P = np.polynomial.legendre.legval(xn, np.eye(degree + 1)).T
    return xn, wn, P


def mass_integral(centers, coeff, nq=NQ):
    degree = coeff.shape[1] - 1
    h = 1.0 / centers.numel()
    xn, wn, P = _basis(nq, degree)
    c = coeff.detach().cpu().numpy()
    return float(sum(wn[q] * 0.5 * h * (P[q] @ c.T).sum() for q in range(nq)))


def l2_vs(centers, coeff, ref_fn, nq=NQ):
    degree = coeff.shape[1] - 1
    h = 1.0 / centers.numel()
    xn, wn, P = _basis(nq, degree)
    c = coeff.detach().cpu().numpy()
    cc = centers.detach().cpu().numpy()
    e2 = 0.0
    for q in range(nq):
        xq = cc + 0.5 * h * xn[q]
        e2 += wn[q] * 0.5 * h * float(np.sum((P[q] @ c.T - ref_fn(xq)) ** 2))
    return math.sqrt(e2)


def l2_between(centers, c1, c2, nq=NQ):
    """||u_h^(1) - u_h^(2)||_2 with both states evaluated independently."""
    degree = c1.shape[1] - 1
    h = 1.0 / centers.numel()
    xn, wn, _ = _basis(nq, degree)
    cc = centers.detach().cpu().numpy()
    e2 = 0.0
    for q in range(nq):
        xq = cc + 0.5 * h * xn[q]
        diff = _modal_eval(xq, centers, c1) - _modal_eval(xq, centers, c2)
        e2 += wn[q] * 0.5 * h * float(np.sum(diff ** 2))
    return math.sqrt(e2)


def _modal_eval(x, centers, coeff):
    """Evaluate the modal state u_h at physical abscissae ``x`` (one per cell)."""
    h = 1.0 / centers.numel()
    cc = centers.detach().cpu().numpy()
    mu = (x - cc) / (0.5 * h)
    degree = coeff.shape[1] - 1
    P = np.polynomial.legendre.legval(mu, np.eye(degree + 1)).T  # (ncells, deg+1)
    return np.sum(P * coeff.detach().cpu().numpy(), axis=1)


def main():
    out = {"tensordg_module": tensordg.__file__,
           "in_worktree": str(tensordg.__file__).startswith(str(REPO_ROOT))}

    ncells, degree, cfl, T, speed = 200, 2, 0.5, 1.0, 1.0
    cen0, c0, _ = solve_advection(ncells=ncells, degree=degree, final_time=0.0,
                                  speed=speed, cfl=cfl)
    cenT, cT, meta = solve_advection(ncells=ncells, degree=degree, final_time=T,
                                     speed=speed, cfl=cfl)
    mass0 = mass_integral(cen0, c0)
    massT = mass_integral(cenT, cT)
    norm0 = l2_vs(cen0, c0, lambda x: np.zeros_like(x))
    l2_ex = l2_vs(cenT, cT, lambda x: np.sin(2 * math.pi * (x - speed * T)))
    l2_modes = l2_between(cenT, c0, cT)
    norm_exact = math.sqrt(0.5)

    out["rerun"] = {
        "ncells": ncells, "degree": degree, "cfl": cfl, "T": T,
        "dt": meta["dt"], "steps": meta["steps"],
        "mass0_discrete": mass0, "massT_discrete": massT,
        "mass_error_abs": abs(massT - mass0),
        "mass_error_vs_analytic_zero": abs(massT),
        "l2_abs_vs_exact": l2_ex,
        "l2_rel_vs_exact": l2_ex / norm_exact,
        "l2_abs_vs_u0_modes": l2_modes,
        "l2_rel_vs_u0_modes": l2_modes / norm0,
        "norm_u0_exact": norm_exact,
        "norm_u0_discrete": norm0,
    }

    # grid convergence
    conv = []
    for nc in (50, 100, 200, 400):
        cen_, co_, _ = solve_advection(ncells=nc, degree=degree, final_time=T,
                                       speed=speed, cfl=cfl)
        e_ = l2_vs(cen_, co_, lambda x: np.sin(2 * math.pi * (x - speed * T)))
        conv.append({"ncells": nc, "l2_rel": e_ / norm_exact,
                     "mass_error_abs": abs(mass_integral(cen_, co_))})
    orders = [math.log2(conv[i]["l2_rel"] / conv[i + 1]["l2_rel"]) for i in range(3)]
    out["grid_convergence"] = {"points": conv, "order": orders}

    # CFL sensitivity
    cfl_sweep = []
    for cf in (0.25, 0.5, 1.0):
        cen_, co_, m_ = solve_advection(ncells=200, degree=degree, final_time=T,
                                        speed=speed, cfl=cf)
        e_ = l2_vs(cen_, co_, lambda x: np.sin(2 * math.pi * (x - speed * T)))
        cfl_sweep.append({"cfl": cf, "steps": m_["steps"],
                          "l2_rel": e_ / norm_exact,
                          "mass_error_abs": abs(mass_integral(cen_, co_))})
    out["cfl_sensitivity"] = cfl_sweep

    # non-zero-mean initial data: exercises the spec's *relative* mass error
    def init(x):
        return 1.0 + torch.sin(2.0 * math.pi * x)

    c0_, c00, _ = solve_advection(ncells=200, degree=degree, final_time=0.0,
                                  speed=speed, cfl=cfl, initial=init)
    cT_, cTT, _ = solve_advection(ncells=200, degree=degree, final_time=T,
                                  speed=speed, cfl=cfl, initial=init)
    m0_, mT_ = mass_integral(c0_, c00), mass_integral(cT_, cTT)
    out["nonzero_mean_mass"] = {
        "mass0": m0_, "massT": mT_,
        "abs_err": abs(mT_ - m0_),
        "rel_err": abs(mT_ - m0_) / abs(m0_),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
