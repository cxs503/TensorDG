#!/usr/bin/env python3
"""Lid-driven square cavity, incompressible NS, Re=100 (Ghia 1982).

Benchmark driver for the TensorDG artificial-compressibility (AC) incompressible
Navier--Stokes DG solver (``tensordg.ac_ns_2d.solve_ac_navier_stokes_2d``:
Rusanov inviscid flux of the AC system, BR1/SIPG viscous flux, SSP-RK3).  The
AC pseudo-time removes the acoustic CFL limit of the low-Mach compressible
solver (``tensordg.ns_dg_2d``) and makes the t=20 steady-state run feasible
(~30 min at 16x16 P2 instead of ~20-40 h; see case.json notes).

Solver provenance: the AC solver was developed for this benchmark family on
branch agent/m31313 (commits eef7bb1b, 1b168307) and is not yet merged into
main.  A byte-identical copy with absolute imports is kept next to this driver
(``ac_ns_2d.py``) so the benchmark is reproducible from a plain main checkout;
once the solver is merged, the in-tree module is used automatically.

Reference: Ghia, Ghia & Shin (1982), J. Comput. Phys. 48:385-412, Tables 1-2,
Re=100 centreline velocity profiles (u along x=0.5, v along y=0.5),
normalised by the lid speed U=1.  The tables below are the paper's own
(non-uniform) output points; they are byte-identical to the copy maintained in
TensorLBM (``tensorlbm.cavity.GHIA_U/GHIA_V``).

Predeclared acceptance criterion (machine-computable, fixed before inspecting
results):

    rel_L2(profile) = ||u_num - u_ref||_2 / ||u_ref||_2   over the 17 Ghia
    reference points of each centreline profile (u at x=0.5, v at y=0.5).
    PASS  iff  rel_L2(u) < 0.05  AND  rel_L2(v) < 0.05.

DG point-evaluation convention: a query landing on a cell interface (x=0.5 or
y=0.5 for even ncells) is evaluated in the cell to the right/above (floor
convention), matching the round-1/round-2 drivers.

Usage (one-shot reproducible)::

    PYTHONPATH=. python3 docs/m31823/run.py --ncells 16 --degree 2 \
        --Re 100 --t_final 20.0 --json docs/m31823/results.json \
        --field_json docs/m31823/field.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
try:  # prefer the in-tree solver once merged
    from tensordg.ac_ns_2d import solve_ac_navier_stokes_2d
except ImportError:  # reproducible from plain main via the local copy
    from ac_ns_2d import solve_ac_navier_stokes_2d

# ---------------------------------------------------------------------------
# Ghia, Ghia & Shin (1982), Table 1 (u at x=0.5) and Table 2 (v at y=0.5),
# Re=100.  Paper output points (non-uniform), velocities / lid speed.
# ---------------------------------------------------------------------------
GHIA_U = {
    "y": [0.0000, 0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813, 0.4531,
          0.5000, 0.6172, 0.7344, 0.8516, 0.9531, 0.9609, 0.9688, 0.9766,
          1.0000],
    "u": [0.00000, -0.03717, -0.04192, -0.04775, -0.06434, -0.10150,
          -0.15662, -0.21090, -0.20581, -0.13641, 0.00332, 0.23151, 0.68717,
          0.73722, 0.78871, 0.84123, 1.00000],
}
GHIA_V = {
    "x": [0.0000, 0.0625, 0.0703, 0.0781, 0.0938, 0.1563, 0.2266, 0.2344,
          0.5000, 0.8047, 0.8594, 0.9063, 0.9453, 0.9531, 0.9609, 0.9688,
          1.0000],
    "v": [0.00000, 0.09233, 0.10091, 0.10890, 0.12317, 0.16077, 0.17507,
          0.17527, 0.05454, -0.24533, -0.22445, -0.16914, -0.10313, -0.08864,
          -0.07391, -0.05906, 0.00000],
}
REL_TOL = 0.05  # predeclared: relative L2 error of each centreline profile


def _legendre_row(degree: int, t: float) -> np.ndarray:
    return np.polynomial.legendre.legvander(np.array([t]), degree)[0]


def dg_value(coeff, xq: float, yq: float, n: int, degree: int, var: int) -> float:
    """Conservative component ``var`` of the DG polynomial at (xq, yq) in [0,1]^2."""
    dx = 1.0 / n
    i = min(max(int(np.floor(xq / dx)), 0), n - 1)
    j = min(max(int(np.floor(yq / dx)), 0), n - 1)
    xi = (xq - (i + 0.5) * dx) / (dx / 2.0)
    eta = (yq - (j + 0.5) * dx) / (dx / 2.0)
    px = _legendre_row(degree, xi)
    py = _legendre_row(degree, eta)
    return float(np.einsum("kl,k,l->", coeff[i, j, :, :, var].numpy(), px, py))


def rel_l2(num: np.ndarray, ref: np.ndarray) -> float:
    denom = float(np.linalg.norm(ref))
    if denom == 0.0:
        return float(np.linalg.norm(num))
    return float(np.linalg.norm(np.asarray(num) - np.asarray(ref)) / denom)


def field_grid(coeff, n: int, degree: int, grid: int):
    """Evaluate (u, v) on a uniform ``grid x grid`` physical grid (cell centres)."""
    xs = (np.arange(grid) + 0.5) / grid
    U = np.empty((grid, grid))
    V = np.empty((grid, grid))
    for a, xq in enumerate(xs):
        for b, yq in enumerate(xs):
            U[a, b] = dg_value(coeff, xq, yq, n, degree, 1)
            V[a, b] = dg_value(coeff, xq, yq, n, degree, 2)
    return xs, U, V


def run(ncells: int, degree: int, re: float, t_final: float, cfl: float,
        beta: float, out_json: str | None, out_field: str | None = None,
        field_grid_n: int = 96) -> dict:
    mu = 1.0 / re
    lid = (1.0, 0.0)

    def initial(x, y):
        shape = torch.broadcast_shapes(x.shape, y.shape)
        one = torch.ones(shape, device=x.device, dtype=x.dtype)
        zero = torch.zeros(shape, device=x.device, dtype=x.dtype)
        return one, zero, zero  # p=1, u=0, v=0

    wall = {"velocity": (0.0, 0.0)}
    lid_wall = {"velocity": lid}
    boundary = {"xmin": dict(wall), "xmax": dict(wall),
                "ymin": dict(wall), "ymax": lid_wall}

    t0 = time.time()
    x, y, coeff, meta = solve_ac_navier_stokes_2d(
        initial, ncells=ncells, degree=degree,
        domain=((0.0, 1.0), (0.0, 1.0)), final_time=t_final, cfl=cfl,
        beta=beta, mu=mu, periodic=(False, False), boundary=boundary)
    wall_time = time.time() - t0

    # Centreline profiles at the Ghia reference points.
    u_prof = np.array([dg_value(coeff, 0.5, yy, ncells, degree, 1)
                       for yy in GHIA_U["y"]])
    v_prof = np.array([dg_value(coeff, xx, 0.5, ncells, degree, 2)
                       for xx in GHIA_V["x"]])
    u_ref = np.array(GHIA_U["u"])
    v_ref = np.array(GHIA_V["v"])

    err_u = rel_l2(u_prof, u_ref)
    err_v = rel_l2(v_prof, v_ref)
    ok_u = err_u < REL_TOL
    ok_v = err_v < REL_TOL
    verdict = "PASS" if (ok_u and ok_v) else "FAIL"

    # Key point values for the report (Ghia table points).
    y_arr = np.asarray(GHIA_U["y"], dtype=float)
    x_arr = np.asarray(GHIA_V["x"], dtype=float)
    i_c = int(np.argmin(np.abs(y_arr - 0.5)))
    i_b = int(np.argmin(np.abs(y_arr - 0.1)))
    j_c = int(np.argmin(np.abs(x_arr - 0.5)))
    key_points = {
        "u_at_y0.5": {"got": float(u_prof[i_c]), "ref": float(u_ref[i_c]),
                      "y": float(GHIA_U["y"][i_c])},
        "u_at_y~0.1": {"got": float(u_prof[i_b]), "ref": float(u_ref[i_b]),
                       "y": float(GHIA_U["y"][i_b])},
        "v_at_x0.5": {"got": float(v_prof[j_c]), "ref": float(v_ref[j_c]),
                      "x": float(GHIA_V["x"][j_c])},
    }

    result = {
        "case": "DG-LID-CAVITY-RE100",
        "mission": "m31823",
        "solver": ("tensordg.ac_ns_2d.solve_ac_navier_stokes_2d "
                   "(AC DG, BR1/SIPG, SSP-RK3)"),
        "params": {
            "Re": re, "mu": mu, "ncells": ncells, "degree": degree,
            "cfl": cfl, "t_final": t_final, "beta": beta,
            "lid_velocity": list(lid),
            "walls": "no-slip on all four sides; top lid u=1",
        },
        "ref_source": ("Ghia, Ghia & Shin (1982) JCP 48:385-412, Tables 1-2, "
                       "Re=100 centreline profiles (17 paper output points each)"),
        "ghia_u": GHIA_U,
        "ghia_v": GHIA_V,
        "u_profile_num": [float(v) for v in u_prof],
        "v_profile_num": [float(v) for v in v_prof],
        "key_points": key_points,
        "rel_l2_u": err_u,
        "rel_l2_v": err_v,
        "tolerance": {"rel_tol": REL_TOL,
                      "quantity": "relative L2 error of each centreline "
                                  "profile vs Ghia 1982 (predeclared)"},
        "ok": {"u": bool(ok_u), "v": bool(ok_v)},
        "verdict": verdict,
        "meta": {k: (float(meta[k]) if isinstance(meta[k], float) else meta[k])
                 for k in ("steps", "dt", "final_time_reached", "dofs",
                           "mu", "beta", "penalty")},
        "wall_time_s": wall_time,
    }
    field_payload = None
    if out_field:
        xs, U, V = field_grid(coeff, ncells, degree, field_grid_n)
        field_payload = {"x": [float(v) for v in xs],
                         "y": [float(v) for v in xs],
                         "u": [[float(v) for v in row] for row in U],
                         "v": [[float(v) for v in row] for row in V]}
        os.makedirs(os.path.dirname(os.path.abspath(out_field)), exist_ok=True)
        with open(out_field, "w") as fh:
            json.dump(field_payload, fh)
        print("wrote", out_field)
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w") as fh:
            json.dump(result, fh, indent=2)
        print("wrote", out_json)
    # Bulletproof stdout payload: one JSON object with results + field,
    # delimited by markers, so `... 2>&1 | tee run.log` always captures it.
    combined = {"results": result}
    if field_payload is not None:
        combined["field"] = field_payload
    print("===CavityPayloadBegin===")
    print(json.dumps(combined))
    print("===CavityPayloadEnd===")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ncells", type=int, default=16)
    ap.add_argument("--degree", type=int, default=2)
    ap.add_argument("--Re", type=float, default=100.0)
    ap.add_argument("--t_final", type=float, default=20.0)
    ap.add_argument("--cfl", type=float, default=0.4)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--json", dest="out_json", default=None)
    ap.add_argument("--field_json", dest="out_field", default=None,
                    help="also dump (u,v) on a uniform grid to this JSON")
    ap.add_argument("--field_grid", type=int, default=96)
    args = ap.parse_args()
    run(args.ncells, args.degree, args.Re, args.t_final, args.cfl,
        args.beta, args.out_json, args.out_field, args.field_grid)


if __name__ == "__main__":
    main()
