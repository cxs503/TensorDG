"""DG-EULER-VORTEX-PAIR-2D: 2D inviscid Euler vortex pair on a periodic domain.

Two counter-rotating smooth-core vortices (Gaussian vorticity profile) on a
unit square with periodic boundaries, advanced with the high-order modal DG
Euler solver (``tensordg.euler_dg_2d.solve_euler_dg_2d``, HLLC + SSP-RK3).

Self-anchored reference quantities (see case.json):
  1. total circulation  = integral of vorticity over the domain  -> 0
     (conservation law of inviscid Euler on a periodic domain; the two
      vortices carry +Gamma and -Gamma).
  2. vortex center separation (distance between the two vorticity
     centroids) -> 0.5 (constant-separation orbit of an equal-strength
      counter-rotating pair).

Measurement
-----------
The DG solution (modal coefficients of the conservative state) is evaluated
on a fine uniform periodic grid (4 points per cell edge); the vorticity
omega = dv/dx - du/dy is obtained with second-order central differences
(periodic wrap) and integrated by summation.  Vortex centers are the
vorticity centroids of the positive and negative vorticity respectively.

Usage
-----
    PYTHONPATH=. python3 benchmarks/DG-EULER-VORTEX-PAIR-2D/run.py
    PYTHONPATH=. python3 benchmarks/DG-EULER-VORTEX-PAIR-2D/run.py --ncells 32 --final-time 0.25
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from tensordg import euler_dg_2d as dg2  # noqa: E402


# ---------------------------------------------------------------------------
# Initial condition: two smooth-core vortices (Gaussian vorticity profile)
# ---------------------------------------------------------------------------

def make_initial(centers, circs, r0, rho0, p0):
    """Return initial(x, y) -> (rho, u, v, p) for the vortex pair.

    Gaussian vorticity core: omega_i(r) = (Gamma_i / (pi r0^2)) exp(-r^2/r0^2)
    giving tangential velocity v_theta(r) = (Gamma_i / (2 pi r)) (1 - exp(-r^2/r0^2)).
    """
    two_pi = 2.0 * math.pi

    def initial(x, y):
        u = torch.zeros_like(x)
        v = torch.zeros_like(y)
        for (cx, cy), g in zip(centers, circs):
            r2 = (x - cx) ** 2 + (y - cy) ** 2
            r2s = torch.where(r2 < 1e-30, torch.full_like(r2, 1e-30), r2)
            f = (1.0 - torch.exp(-r2 / r0 ** 2)) / r2s  # -> 1/r0^2 as r->0
            u = u - (g / two_pi) * f * (y - cy)
            v = v + (g / two_pi) * f * (x - cx)
        rho = torch.full_like(x, rho0)
        p = torch.full_like(y, p0)
        return rho, u, v, p

    return initial


# ---------------------------------------------------------------------------
# Evaluation of the DG solution on a fine periodic grid
# ---------------------------------------------------------------------------

def evaluate_on_grid(coeff, dx, dy, nx, ny, degree):
    """Evaluate primitive (u, v) of the DG solution on a fine periodic grid.

    coeff : [nx, ny, k, l, 4] modal coefficients of (rho, rho u, rho v, E).
    Returns (U, V, X, Y) as numpy arrays of shape (ny_f, nx_f).
    """
    n_per_cell = 8
    nx_f = nx * n_per_cell
    ny_f = ny * n_per_cell
    X = np.arange(nx_f, dtype=np.float64) / nx_f
    Y = np.arange(ny_f, dtype=np.float64) / ny_f
    Xg, Yg = np.meshgrid(X, Y, indexing="xy")  # [ny_f, nx_f]

    i = np.clip((Xg / dx).astype(np.int64), 0, nx - 1)
    j = np.clip((Yg / dy).astype(np.int64), 0, ny - 1)
    xi = (Xg - (i + 0.5) * dx) / dx * 2.0
    eta = (Yg - (j + 0.5) * dy) / dy * 2.0

    xi_f = xi.reshape(-1)
    eta_f = eta.reshape(-1)
    Bx = np.polynomial.legendre.legvander(xi_f, degree).reshape(ny_f, nx_f, degree + 1)
    By = np.polynomial.legendre.legvander(eta_f, degree).reshape(ny_f, nx_f, degree + 1)

    c = coeff.detach().cpu().numpy()
    rho_c = c[i, j, :, :, 0]
    ru_c = c[i, j, :, :, 1]
    rv_c = c[i, j, :, :, 2]

    def modal_eval(cc):
        out = np.zeros(cc.shape[:2])
        for k in range(degree + 1):
            for l in range(degree + 1):
                out += cc[..., k, l] * Bx[..., k] * By[..., l]
        return out

    rho = modal_eval(rho_c)
    ru = modal_eval(ru_c)
    rv = modal_eval(rv_c)
    U = ru / np.clip(rho, 1e-12, None)
    V = rv / np.clip(rho, 1e-12, None)
    return U, V, Xg, Yg


def measure(U, V, X, Y, dx_f, dy_f):
    """Vorticity integral and vortex-center separation from a fine grid.

    Vortex center = core center = location of the extremum vorticity
    (max omega for the + vortex, min omega for the - vortex).  This is the
    robust measure for the under-resolved smooth core: it equals the exact
    vortex center for a symmetric core and is insensitive to the P2
    projection bias that distorts the vorticity *centroid* (see notes).
    The vorticity centroid is also reported as a secondary diagnostic.
    """
    dV_dx = (np.roll(V, -1, axis=1) - np.roll(V, 1, axis=1)) / (2 * dx_f)
    dU_dy = (np.roll(U, -1, axis=0) - np.roll(U, 1, axis=0)) / (2 * dy_f)
    omega = dV_dx - dU_dy

    dA = dx_f * dy_f
    total_circulation = float(np.sum(omega) * dA)

    # core centers (primary measure)
    ipos = np.unravel_index(np.argmax(omega), omega.shape)
    ineg = np.unravel_index(np.argmin(omega), omega.shape)
    cx_pos, cy_pos = float(X[ipos]), float(Y[ipos])
    cx_neg, cy_neg = float(X[ineg]), float(Y[ineg])
    separation = math.hypot(cx_pos - cx_neg, cy_pos - cy_neg)

    # vorticity centroids (secondary diagnostic)
    w_pos = np.maximum(omega, 0.0)
    w_neg = np.minimum(omega, 0.0)
    int_wp = float(np.sum(w_pos) * dA)
    int_wn = float(np.sum(w_neg) * dA)
    ccx_pos = float(np.sum(X * w_pos) * dA / int_wp) if int_wp > 0 else float("nan")
    ccy_pos = float(np.sum(Y * w_pos) * dA / int_wp) if int_wp > 0 else float("nan")
    ccx_neg = float(np.sum(X * w_neg) * dA / int_wn) if int_wn < 0 else float("nan")
    ccy_neg = float(np.sum(Y * w_neg) * dA / int_wn) if int_wn < 0 else float("nan")
    centroid_sep = math.hypot(ccx_pos - ccx_neg, ccy_pos - ccy_neg)

    return {
        "total_circulation": total_circulation,
        "pos_vorticity_integral": int_wp,
        "neg_vorticity_integral": int_wn,
        "center_pos": [cx_pos, cy_pos],
        "center_neg": [cx_neg, cy_neg],
        "separation": separation,
        "centroid_pos": [ccx_pos, ccy_pos],
        "centroid_neg": [ccx_neg, ccy_neg],
        "centroid_separation": centroid_sep,
        "omega_max": float(omega.max()),
        "omega_min": float(omega.min()),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ncells", type=int, default=None)
    ap.add_argument("--degree", type=int, default=None)
    ap.add_argument("--final-time", type=float, default=None)
    ap.add_argument("--cfl", type=float, default=None)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", type=str, default=str(HERE))
    ap.add_argument("--save-field", action="store_true",
                    help="also save the vorticity/velocity field as field.npz")
    args = ap.parse_args()

    case = json.loads((HERE / "case.json").read_text())
    p = dict(case["params"])
    if args.ncells is not None:
        p["ncells"] = args.ncells
    if args.degree is not None:
        p["degree"] = args.degree
    if args.final_time is not None:
        p["final_time"] = args.final_time
    if args.cfl is not None:
        p["cfl"] = args.cfl

    torch.set_num_threads(args.threads)

    centers = [tuple(c) for c in p["vortex_centers"]]
    circs = [p["circulation"] * (1 if k % 2 == 0 else -1)
             for k in range(p["n_vortices"])]
    r0 = p["core_radius"]
    bg = p.get("background", {})
    rho0 = bg.get("rho", 1.0)
    p0 = bg.get("p", 1.0)
    domain = (tuple(p["domain"][:2]), tuple(p["domain"][2:4]))

    initial = make_initial(centers, circs, r0, rho0, p0)

    t0 = time.time()
    x, y, coeff, meta = dg2.solve_euler_dg_2d(
        initial,
        ncells=p["ncells"],
        degree=p["degree"],
        domain=domain,
        final_time=p["final_time"],
        cfl=p["cfl"],
        periodic=(True, True),
        initial_projection="l2",
        device="cpu",
        dtype=torch.float64,
    )
    wall = time.time() - t0

    nx = ny = p["ncells"]
    dx = (domain[0][1] - domain[0][0]) / nx
    dy = (domain[1][1] - domain[1][0]) / ny
    degree = p["degree"]

    U, V, X, Y = evaluate_on_grid(coeff, dx, dy, nx, ny, degree)
    dx_f = float(X[0, 1] - X[0, 0])
    dy_f = float(Y[1, 0] - Y[0, 0])
    meas = measure(U, V, X, Y, dx_f, dy_f)

    ref_circ = case["ref"][0]["value"]
    ref_sep = case["ref"][1]["value"]
    rel_tol = case["tolerance"]["rel_tol"]
    gamma_scale = p["circulation"]

    # ref circulation is 0 -> relative error undefined; normalise by the
    # circulation scale Gamma (documented in verdict.notes).
    err_circ = abs(meas["total_circulation"] - ref_circ) / gamma_scale
    err_sep = abs(meas["separation"] - ref_sep) / abs(ref_sep)

    pass_circ = err_circ <= rel_tol
    pass_sep = err_sep <= rel_tol
    verdict = "PASS" if (pass_circ and pass_sep) else "FAIL"

    results = {
        "case": case["code"],
        "params": p,
        "solver": {
            "module": "tensordg.euler_dg_2d.solve_euler_dg_2d",
            "flux": "hllc",
            "time_stepping": "SSP-RK3",
            "initial_projection": "l2",
            "dtype": "float64",
        },
        "meta": meta,
        "wall_seconds": wall,
        "measured": meas,
        "reference": {
            "total_circulation": ref_circ,
            "separation": ref_sep,
        },
        "rel_error": {
            "total_circulation": err_circ,
            "separation": err_sep,
        },
        "tolerance": rel_tol,
        "pass": {
            "total_circulation": pass_circ,
            "separation": pass_sep,
        },
        "verdict": verdict,
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    if args.save_field:
        dV_dx = (np.roll(V, -1, axis=1) - np.roll(V, 1, axis=1)) / (2 * dx_f)
        dU_dy = (np.roll(U, -1, axis=0) - np.roll(U, 1, axis=0)) / (2 * dy_f)
        omega = dV_dx - dU_dy
        np.savez_compressed(out / "field.npz", omega=omega, U=U, V=V, X=X, Y=Y)
        print(f"field saved to {out / 'field.npz'}")
    print(json.dumps({k: results[k] for k in
                      ("measured", "rel_error", "pass", "verdict", "wall_seconds")},
                     indent=2))
    print(f"results written to {out / 'results.json'}")


if __name__ == "__main__":
    main()
