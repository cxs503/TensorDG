#!/usr/bin/env python3
"""Independent re-verification for the m31418 audit of DG-NS-KOVASZNAY-RE40.

Loads the final solver checkpoints (produced by the m31418 cluster re-run)
and recomputes the three gate metrics quantities *from the solver state*,
using the same tensordg primitives but a separate driver path from run.py's
finalize().  Every number here is computed, not transcribed.

Usage (from repo root):
    PYTHONPATH=. python3 benchmarks/DG-NS-KOVASZNAY-RE40/independent_verify.py
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import torch

torch.set_num_threads(int(os.environ.get("KOVASZNAY_THREADS", "8")))

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from tensordg.kovasznay import (
    CP,
    _quadrature_grid,
    decay_rate,
    default_domain,
    kovasznay_exact,
    modal_evaluator,
    velocity_l2_error,
)

CASE = json.load(open(os.path.join(HERE, "case.json")))
P = CASE["params"]
RE = float(P["Re"])
K = float(P["k"])
DEGREE = int(P["degree"])
SOUND = float(P["sound_speed"])
PRANDTL = float(P["prandtl"])
DOMAIN = default_domain(K)
AREA = (DOMAIN[0][1] - DOMAIN[0][0]) * (DOMAIN[1][1] - DOMAIN[1][0])
LAM_REF = decay_rate(RE, K)


def _nodal(coeff, mesh):
    grid = _quadrature_grid((mesh, mesh), DEGREE, DOMAIN)
    nodal = torch.einsum("xyklv,ak,bl->xyabv", coeff, grid["basis"], grid["basis"])
    return grid, nodal


def fit_decay_rate_indep(coeff, mesh) -> dict:
    """Fit lambda from (u-1) projected onto cos(k y), least-squares log slope."""
    grid, nodal = _nodal(coeff, mesh)
    rho = nodal[..., 0]
    u = nodal[..., 1] / rho
    x, y = grid["x"], grid["y"]
    cos = torch.cos(K * y)
    wy = grid["weights"]
    i1 = (u - 1.0) * cos
    i0 = cos * cos
    i1 = (i1 * wy[None, None, None, :]).sum(dim=(1, 3)) * (grid["dy"] / 2.0)
    i0 = (i0 * wy[None, None, None, :]).sum(dim=(1, 3)) * (grid["dy"] / 2.0)
    amp = -2.0 * i1 / i0
    xv = x.amax(dim=(1, 3))
    good = amp > 0
    xs = xv[good].reshape(-1)
    la = torch.log(amp[good].reshape(-1))
    n = xs.numel()
    xm, ym = xs.mean(), la.mean()
    slope = float(((xs - xm) * (la - ym)).sum() / ((xs - xm) ** 2).sum())
    intercept = float(ym - slope * xm)
    pred = slope * xs + intercept
    ss_res = float(((la - pred) ** 2).sum())
    ss_tot = float(((la - ym) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return {
        "lambda_fit": slope,
        "lambda_ref": LAM_REF,
        "rel_error": abs(slope - LAM_REF) / abs(LAM_REF),
        "r_squared": r2,
        "intercept": intercept,
        "points": int(n),
    }


def mass_drift_indep(coeff, mesh) -> dict:
    grid, nodal = _nodal(coeff, mesh)
    rho = nodal[..., 0]
    wx, wy = grid["weights"], grid["weights"]
    jac = wx[:, None] * wy[None, :] * grid["dx"] * grid["dy"] / 4.0
    m_final = float((rho * jac).sum())
    m0 = AREA
    return {
        "mass_initial": m0,
        "mass_final": m_final,
        "mass_drift": (m_final - m0) / m0,
    }


def main():
    out = {}
    for mesh in (16, 32):
        ckpt = os.path.join(HERE, "checkpoints", "mesh%d_t1.00.pt" % mesh)
        if not os.path.exists(ckpt):
            print("MISSING checkpoint for mesh %d: %s" % (mesh, ckpt))
            out[str(mesh)] = {"error": "checkpoint missing"}
            continue
        coeff = torch.load(ckpt, map_location="cpu")
        pressure_offset = 1.0 * 1.0 * SOUND ** 2 / 1.4
        err = velocity_l2_error(
            coeff, (mesh, mesh), DEGREE, DOMAIN, RE, K,
            pressure_offset=pressure_offset,
        )
        fit = fit_decay_rate_indep(coeff, mesh)
        mass = mass_drift_indep(coeff, mesh)
        out[str(mesh)] = {
            "velocity_l2_error": err["velocity"],
            "u_l2_error": err["u"],
            "v_l2_error": err["v"],
            "decay_rate_fit": fit["lambda_fit"],
            "decay_rate_rel_error": fit["rel_error"],
            "decay_r_squared": fit["r_squared"],
            "mass_drift": mass["mass_drift"],
            "mass_final": mass["mass_final"],
        }
        print("mesh %d: vel L2 err %.6e | lam_fit %.9f (rel %.3e) | mass drift %.3e"
              % (mesh, err["velocity"], fit["lambda_fit"], fit["rel_error"],
                 mass["mass_drift"]))

    # cross-check against the closed form at the same quadrature points
    grid, nodal = _nodal(torch.load(
        os.path.join(HERE, "checkpoints", "mesh32_t1.00.pt"), map_location="cpu"), 32)
    rho = nodal[..., 0]
    u = (nodal[..., 1] / rho).numpy()
    exact = kovasznay_exact(grid["x"], grid["y"], RE, K)
    u_ex = exact["u"].numpy()
    du = u - u_ex
    out["field_max_dev"] = float(abs(du).max())
    print("field max |u_DG - u_exact| (32x32): %.3e" % out["field_max_dev"])

    with open(os.path.join(HERE, "independent_verify.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("WROTE independent_verify.json")


if __name__ == "__main__":
    main()
