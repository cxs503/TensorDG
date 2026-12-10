#!/usr/bin/env python3
"""Benchmark: 2D isentropic vortex advection, beta=10 (DG-EULER-VORTEX-BETA10).

Advects a strong (beta=10) isentropic vortex on the periodic domain [-5,5]^2
with background (u,v)_inf=(1,1), gamma=1.4, to t=1, using the repo's modal DG
solver (HLLC flux, SSP-RK3, TVB limiter) and measures the max relative L2 error
over the primitive fields (rho, u, v, p) against the closed-form exact
isentropic vortex solution (Woodward & Colella 1984).

The error metric reuses the canonical volume-quadrature relative-L2 helper
``benchmarks.verify_euler_dg_2d._vortex_error`` (the same metric used by the
beta=5 case-pool entry), so the two cases are directly comparable.  The
reference is the *periodic* solution (lattice image sum, ``images=2``), which
removes the min-image truncation floor.

Usage
-----
    PYTHONPATH=. python3 benchmarks/DG-EULER-VORTEX-BETA10/run.py \
        --beta 10 --ncells 100 --degree 2 --t_final 1.0 \
        --json benchmarks/DG-EULER-VORTEX-BETA10/results.json

Outputs
-------
    results.json   - raw numbers (per-field errors, metadata, residual check)
    verdict.json   - PASS/FAIL against the 3 % acceptance threshold
    fig_rho_field.png / fig_rho_cut.png - field + comparison figures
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

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))

from tensordg import euler_dg_2d as dg2
from tensordg.euler_2d import vortex_primitive
from tensordg.euler_1d import GAMMA
from benchmarks.verify_euler_dg_2d import _vortex_error

CASE_DIR = Path(__file__).resolve().parent
with open(CASE_DIR / "case.json") as f:
    CASE = json.load(f)

DOMAIN = ((-5.0, 5.0), (-5.0, 5.0))
FIELDS = ("density", "velocity_x", "velocity_y", "pressure")
REF_VALUE = CASE["ref"][0]["value"]          # 0.03 expected/allowed error level
REL_TOL = CASE["tolerance"]["rel_tol"]       # 0.03 acceptance threshold

# Mission m31299 (round 2): the TVB troubled-cell constant.  The round-1
# value of 1.0 was *not* scale-consistent for this strong (beta=10) vortex:
# the indicator then flags resolved smooth cells around the velocity peak
# (where |u''| > 1) and re-projects them to a linear reconstruction at every
# SSP-RK3 sub-step, which destroys the design order and inflates the error
# (measured at 40x40, t=0.5: max rel-L2 4.52% with M=1 vs 3.01% with M=10;
# density 0.88% vs 0.15%).  M=10 is the scale-consistent choice used by the
# repo's limiter verification (docs/pr67_limiter_stage_vortex_fix.md): for a
# smooth problem the limiter stays (almost) inactive and the scheme keeps its
# design order, while it still limits genuinely troubled cells.
TVB_CONSTANT = 10.0


# ------------------------------------------------------------------ reference
def exact_solution_residual(strength, background, t, points=101, span=4.0):
    """Max relative residual of U_t + F_x + G_y for the *free-space* exact
    vortex, via autograd, assembled **per conservative component**.  The
    free-space vortex is an exact steady solution advected rigidly by the
    background, so the residual must vanish to round-off; a non-vanishing
    residual would invalidate the reference.

    Mission m31299 fixes a defect: the previous version called ``.sum()`` on
    the stacked state/flux tensors *before* differentiating, so every returned
    gradient was the sum over all components and the reported "residual" was a
    meaningless superposition (it returned O(1e3) for a round-off-exact
    solution, falsely suggesting the reference was invalid).  The residual is
    now built component by component with the full four-equation Euler system
    (total energy as the fourth component, energy flux ``u (E + p)``).
    """
    x = torch.linspace(-span, span, points, dtype=torch.float64)
    y = torch.linspace(-span, span, points, dtype=torch.float64)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    X = X.clone().requires_grad_(True)
    Y = Y.clone().requires_grad_(True)
    rho, u, v, p = vortex_primitive(X, Y, t, strength, background)
    energy = p / (GAMMA - 1.0) + 0.5 * rho * (u * u + v * v)
    U = torch.stack([rho, rho * u, rho * v, energy])
    F = torch.stack([rho * u, rho * u * u + p, rho * u * v, u * (energy + p)])
    G = torch.stack([rho * v, rho * u * v, rho * v * v + p, v * (energy + p)])
    res = torch.empty_like(U)
    for i in range(4):
        dUdx, = torch.autograd.grad(U[i].sum(), X, retain_graph=True)
        dUdy, = torch.autograd.grad(U[i].sum(), Y, retain_graph=True)
        dFdx, = torch.autograd.grad(F[i].sum(), X, retain_graph=True)
        dGdy, = torch.autograd.grad(G[i].sum(), Y, retain_graph=(i < 3))
        res[i] = -background[0] * dUdx - background[1] * dUdy + dFdx + dGdy
    scale = torch.stack([rho.abs(), (rho * u).abs(), (rho * v).abs(), energy.abs()])
    return float((res.abs() / scale).max())


# ------------------------------------------------------------------ figures
def make_figures(coeff, basis, nodes, strength, background, t, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nx, ny = coeff.shape[0], coeff.shape[1]
    (xmin, xmax), (ymin, ymax) = DOMAIN
    dx, dy = (xmax - xmin) / nx, (ymax - ymin) / ny
    xc = xmin + (np.arange(nx) + 0.5) * dx
    yc = ymin + (np.arange(ny) + 0.5) * dy
    Xc, Yc = np.meshgrid(xc, yc, indexing="ij")

    averages = dg2.cell_fields(coeff)
    rho_num = averages["density"].cpu().numpy()
    u_num = averages["velocity_x"].cpu().numpy()
    v_num = averages["velocity_y"].cpu().numpy()

    exact = vortex_primitive(
        torch.as_tensor(Xc, dtype=torch.float64),
        torch.as_tensor(Yc, dtype=torch.float64),
        t, strength, background, period=10.0, images=2,
    )
    rho_ex = exact[0].numpy()
    u_ex = exact[1].numpy()
    v_ex = exact[2].numpy()

    # --- field contours: numerical vs exact density
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for a, field, title in (
        (ax[0], rho_num, "numerical $\\rho$ (cell avg)"),
        (ax[1], rho_ex, "exact $\\rho$"),
    ):
        cs = a.contourf(Xc, Yc, field, levels=24, cmap="viridis")
        fig.colorbar(cs, ax=a, label="$\\rho$")
        a.set_title(title)
        a.set_xlabel("x"); a.set_ylabel("y")
        a.set_aspect("equal")
    fig.suptitle(
        f"DG-EULER-VORTEX-BETA10  rho field at t={t}  "
        f"(beta={strength}, {nx}x{ny} P{coeff.shape[2]-1})"
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig_rho_field.png", dpi=130)
    plt.close(fig)

    # --- line cut through the vortex centre (y = 1.0): numerical vs exact
    j = int(np.argmin(np.abs(yc - 1.0)))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(xc, rho_num[:, j], "o-", ms=3, lw=1, label="numerical")
    ax[0].plot(xc, rho_ex[:, j], "k--", lw=1.5, label="exact")
    ax[0].set_title("density cut at y=1")
    ax[0].set_xlabel("x"); ax[0].set_ylabel("$\\rho$"); ax[0].legend()
    u_mag_num = np.sqrt(u_num ** 2 + v_num ** 2)
    u_mag_ex = np.sqrt(u_ex ** 2 + v_ex ** 2)
    ax[1].plot(xc, u_mag_num[:, j], "o-", ms=3, lw=1, label="numerical")
    ax[1].plot(xc, u_mag_ex[:, j], "k--", lw=1.5, label="exact")
    ax[1].set_title("speed cut at y=1")
    ax[1].set_xlabel("x"); ax[1].set_ylabel("|u|"); ax[1].legend()
    fig.suptitle(f"DG-EULER-VORTEX-BETA10  line cut vs exact at t={t}")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_rho_cut.png", dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--beta", type=float, default=CASE["params"]["beta"])
    ap.add_argument("--ncells", type=int, default=CASE["params"]["ncells"])
    ap.add_argument("--degree", type=int, default=CASE["params"]["degree"])
    ap.add_argument("--t_final", type=float, default=CASE["params"]["final_time"])
    ap.add_argument("--cfl", type=float, default=CASE["params"]["cfl"])
    ap.add_argument("--json", default=str(CASE_DIR / "results.json"))
    ap.add_argument("--no-fig", action="store_true")
    args = ap.parse_args(argv)

    strength = args.beta
    background = tuple(CASE["params"]["u_inf"])
    ncells = args.ncells
    degree = args.degree
    t = args.t_final
    cfl = args.cfl

    # reference sanity: exact solution must satisfy Euler to round-off
    residual = exact_solution_residual(strength, background, t)

    started = time.time()
    _, _, coeff, metadata = dg2.solve_euler_dg_2d_vortex(
        ncells=ncells, degree=degree, final_time=t, cfl=cfl,
        strength=strength, background_velocity=background,
        limiter="tvb", tvb_constant=TVB_CONSTANT, limiter_stage="every",
        domain=DOMAIN, flux="hllc",
    )
    wall = time.time() - started

    nodes, weights, basis, _, _ = dg2.legendre_operators(degree, max(degree + 2, 3))
    errors = _vortex_error(coeff, basis, nodes, DOMAIN, t, strength, background,
                           period=10.0, images=2)
    err = {name: float(errors[name]) for name in FIELDS}
    err_max = max(err.values())
    passed = bool(err_max <= REL_TOL)

    if not args.no_fig:
        make_figures(coeff, basis, nodes, strength, background, t, CASE_DIR)

    results = {
        "case": CASE["code"],
        "params": {
            "beta": strength, "gamma": CASE["params"]["gamma"],
            "u_inf": list(background), "degree": degree, "ncells": ncells,
            "cfl": cfl, "final_time": t, "domain": "[-5,5]^2 periodic",
            "solver": "tensordg.euler_dg_2d (modal DG, HLLC, SSP-RK3, TVB)",
        },
        "metric": "volume-quadrature relative L2 vs exact periodic isentropic "
                  "vortex (lattice image sum, images=2)",
        "errors": err,
        "max_relative_l2": err_max,
        "max_percent": 100.0 * err_max,
        "ref_value": REF_VALUE,
        "rel_tol": REL_TOL,
        "passed": passed,
        "exact_solution_max_relative_residual": residual,
        "metadata": {
            "steps": metadata.get("steps"),
            "dt": metadata.get("dt"),
            "dofs": metadata.get("dofs"),
            "flux": metadata.get("flux"),
            "limiter": metadata.get("limiter"),
            "conservation_drift": metadata.get("conservation_drift", {}),
        },
        "wall_seconds": wall,
    }
    out_json = Path(args.json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    verdict = {
        "mission_id": 31299,
        "round": 2,
        "verdict": "PASS" if passed else "FAIL",
        "ref": {
            "quantity": "max relative L2 error over primitive fields at t=1",
            "value": REF_VALUE,
            "source": CASE["ref"][0]["source"],
            "locator": CASE["ref"][0]["locator"],
        },
        "got": {**err, "max": err_max},
        "rel_error": {"max": abs(err_max - REF_VALUE) / REF_VALUE},
        "tolerance": {"rel_tol": REL_TOL,
                      "quantity": CASE["tolerance"]["quantity"]},
        "repro_cmd": ("PYTHONPATH=. python3 "
                      "benchmarks/DG-EULER-VORTEX-BETA10/run.py --beta 10 "
                      "--ncells 100 --degree 2 --t_final 1.0 --json "
                      "benchmarks/DG-EULER-VORTEX-BETA10/results.json"),
        "artifacts": [
            "benchmarks/DG-EULER-VORTEX-BETA10/results.json",
            "benchmarks/DG-EULER-VORTEX-BETA10/fig_rho_field.png",
            "benchmarks/DG-EULER-VORTEX-BETA10/fig_rho_cut.png",
        ],
        "notes": (
            f"beta=10 isentropic vortex, {ncells}x{ncells} P{degree}, CFL {cfl}, "
            f"t={t}. max relative L2 = {err_max:.6f} ({100*err_max:.4f}%) vs "
            f"threshold {REL_TOL} ({100*REL_TOL}%). exact-solution residual "
            f"(autograd) = {residual:.3e}. peak tangential Mach ~1.68 "
            f"(supersonic core), rho_min={ (1-(0.4*strength**2)/(8*1.4*math.pi**2))**2.5 :.4f}."
        ),
    }
    with open(CASE_DIR / "verdict.json", "w") as f:
        json.dump(verdict, f, indent=2)

    print(json.dumps({"verdict": verdict["verdict"], "max_relative_l2": err_max,
                      "max_percent": 100 * err_max, "passed": passed,
                      "wall_seconds": wall}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
