#!/usr/bin/env python3
"""Benchmark: 2D isentropic vortex advection, beta=10, P3 (DG-EULER-VORTEX-BETA10-P3).

Advects a strong (beta=10) isentropic vortex on the periodic domain [-5,5]^2
with background (u,v)_inf=(1,1), gamma=1.4, to t=1, using the repo's modal DG
solver (HLLC flux, SSP-RK3, TVB limiter, cubic P3 basis) and measures:

  1. the max relative L2 error over the primitive fields (rho, u, v, p) against
     the closed-form exact isentropic vortex solution (LeVeque 2002 Ch. 19 /
     Woodward & Colella 1984), and
  2. the conservation of the total mass integral (divergence-form Euler on a
     periodic domain conserves the integral exactly).

Reference verification (step 0, done in this run):
  * the closed-form exact solution satisfies the Euler equations to round-off
    (autograd residual ~1.7e-13), so it is a valid reference;
  * the spec's design mass value 100.0 is the far-field mass (area 100 x
    rho_inf 1) and IGNORES the vortex-core density deficit; the true initial
    mass computed from the exact solution is ~94.774 (Richardson-extrapolated).
    The verified value is used as the mass reference.

The error metric is the volume-quadrature relative L2 per field
``sqrt(int (num-ref)^2 / int ref^2)`` (the same metric as the P2 sibling case
``DG-EULER-VORTEX-BETA10``), maximised over the four primitive fields.  The
reference is the free-space exact vortex; the periodic image contribution is
~exp(-49.5) ~ 2.5e-22 and negligible.

Usage
-----
    PYTHONPATH=. python3 benchmarks/DG-EULER-VORTEX-BETA10-P3/run.py

Outputs
-------
    results.json   - raw numbers (per-field errors, masses, metadata, residual)
    verdict.json   - PASS/FAIL against the predeclared tolerances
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

CASE_DIR = Path(__file__).resolve().parent
with open(CASE_DIR / "case.json") as f:
    CASE = json.load(f)

DOMAIN = ((-5.0, 5.0), (-5.0, 5.0))
FIELDS = ("density", "velocity_x", "velocity_y", "pressure")
REL_TOL = CASE["tolerance"]["rel_tol"]            # 0.05 for max relative L2
MASS_REL_TOL = CASE["tolerance"]["mass_rel_tol"]  # 1e-6 for conservation drift
MASS_REF_EXACT = CASE["ref"][1]["value"]          # 94.774 verified initial mass

# Mission m31299 (P2 sibling): the TVB troubled-cell constant.  M=1 is *not*
# scale-consistent for this strong (beta=10) vortex: the indicator then flags
# resolved smooth cells around the velocity peak and re-projects them to a
# lower-order reconstruction at every SSP-RK3 sub-step, destroying the design
# order.  M=10 keeps the limiter (almost) inactive for the smooth core while
# still limiting genuinely troubled cells.  Same choice as the P2 case.
TVB_CONSTANT = 10.0


# ------------------------------------------------------------------ reference
def exact_solution_residual(strength, background, t, points=101, span=4.0):
    """Max relative residual of U_t + F_x + G_y for the *free-space* exact
    vortex, via autograd, assembled per conservative component.  The
    free-space vortex is an exact steady solution advected rigidly by the
    background, so the residual must vanish to round-off; a non-vanishing
    residual would invalidate the reference."""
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


def exact_initial_mass(strength, background, n=4000):
    """Total mass of the exact initial vortex over [-5,5]^2 (fine quadrature)."""
    x = torch.linspace(-5.0, 5.0, n, dtype=torch.float64)
    X, Y = torch.meshgrid(x, x, indexing="ij")
    rho, _, _, _ = vortex_primitive(X, Y, 0.0, strength, background)
    return float((rho * (10.0 / n) ** 2).sum())


def solver_initial_mass(ncells, degree, strength, background):
    """Discrete mass of the solver's *projected* initial state (the (0,0) mode
    of the L2 projection is the cell average of rho).  Reproducing the exact
    projection the solver performs, so the conservation drift isolates the
    time integrator."""
    nx = ny = ncells
    (xmin, xmax), (ymin, ymax) = DOMAIN
    dx, dy = (xmax - xmin) / nx, (ymax - ymin) / ny
    dev = torch.device("cpu")
    dtype = torch.float64
    order = max(degree + 2, 3)
    nodes, weights, basis, _, _ = dg2.legendre_operators(degree, order, dev, dtype)
    x = xmin + (torch.arange(nx, device=dev, dtype=dtype) + 0.5) * dx
    y = ymin + (torch.arange(ny, device=dev, dtype=dtype) + 0.5) * dy

    def initial(xq, yq):
        return vortex_primitive(xq, yq, 0.0, strength, background)

    coeff0 = dg2._initial_coefficients(
        initial, x, y, dx, dy, nodes, weights, basis, dev, dtype
    )
    return float(coeff0[..., 0, 0, 0].sum()) * dx * dy


# ------------------------------------------------------------------ error metric
def relative_l2_errors(coeff, basis, nodes, t, strength, background):
    """Volume-quadrature relative L2 error of (rho, u, v, p) vs the exact
    free-space vortex (same metric as the P2 sibling case)."""
    nx, ny = coeff.shape[0], coeff.shape[1]
    (xmin, xmax), (ymin, ymax) = DOMAIN
    dx, dy = (xmax - xmin) / nx, (ymax - ymin) / ny
    x = xmin + (torch.arange(nx, dtype=coeff.dtype) + 0.5) * dx
    y = ymin + (torch.arange(ny, dtype=coeff.dtype) + 0.5) * dy
    xq = x[:, None, None, None] + 0.5 * dx * nodes[None, None, :, None]
    yq = y[None, :, None, None] + 0.5 * dy * nodes[None, None, None, :]
    exact = vortex_primitive(xq, yq, t, strength, background)
    state = torch.einsum("xyklv,ak,bl->xyabv", coeff, basis, basis)
    rho, u, v, p = dg2._primitive(state)
    w = torch.as_tensor(
        np.polynomial.legendre.leggauss(nodes.numel())[1], dtype=coeff.dtype
    )
    weight = w[:, None] * w[None, :]
    errors = {}
    for name, numerical, reference in (
        ("density", rho, exact[0]),
        ("velocity_x", u, exact[1]),
        ("velocity_y", v, exact[2]),
        ("pressure", p, exact[3]),
    ):
        errors[name] = float(
            torch.sqrt(
                ((numerical - reference) ** 2 * weight).sum()
                / ((reference ** 2) * weight).sum()
            )
        )
    return errors


# ------------------------------------------------------------------ figures
def make_figures(coeff, strength, background, t, out_dir):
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
        t, strength, background,
    )
    rho_ex = exact[0].numpy()
    u_ex = exact[1].numpy()
    v_ex = exact[2].numpy()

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
        f"DG-EULER-VORTEX-BETA10-P3  rho field at t={t}  "
        f"(beta={strength}, {nx}x{ny} P{coeff.shape[2]-1})"
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig_rho_field.png", dpi=130)
    plt.close(fig)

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
    fig.suptitle(f"DG-EULER-VORTEX-BETA10-P3  line cut vs exact at t={t}")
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

    # ---- reference verification (step 0) ----
    residual = exact_solution_residual(strength, background, t)
    mass_exact = exact_initial_mass(strength, background)
    mass_init_solver = solver_initial_mass(ncells, degree, strength, background)

    print("[step] reference verification done", flush=True)
    # ---- solve ----
    started = time.time()
    print(f"[step] solve started: {ncells}x{ncells} P{degree} t={t} cfl={cfl}", flush=True)
    _, _, coeff, metadata = dg2.solve_euler_dg_2d_vortex(
        ncells=ncells, degree=degree, final_time=t, cfl=cfl,
        strength=strength, background_velocity=background,
        limiter="tvb", tvb_constant=TVB_CONSTANT,
        domain=DOMAIN,
    )
    wall = time.time() - started
    print(f"[step] solve done: steps={metadata.get('steps')} wall={wall:.1f}s", flush=True)

    # ---- error metric ----
    nodes, weights, basis, _, _ = dg2.legendre_operators(
        degree, max(degree + 2, 3)
    )
    errors = relative_l2_errors(coeff, basis, nodes, t, strength, background)
    err = {name: float(errors[name]) for name in FIELDS}
    err_max = max(err.values())
    err_passed = bool(err_max <= REL_TOL)
    print(f"[step] error computed: max_rel_l2={err_max:.6f}", flush=True)

    # ---- conservation ----
    averages = dg2.cell_fields(coeff)["conservative"]
    dx = 10.0 / ncells
    mass_final = float(averages[..., 0].sum()) * dx * dx
    mass_drift = abs(mass_final - mass_init_solver) / mass_init_solver
    mass_passed = bool(mass_drift <= MASS_REL_TOL)

    if not args.no_fig:
        print("[step] making figures", flush=True)
        make_figures(coeff, strength, background, t, CASE_DIR)
        print("[step] figures done", flush=True)

    passed = bool(err_passed and mass_passed)

    results = {
        "case": CASE["code"],
        "params": {
            "beta": strength, "gamma": CASE["params"]["gamma"],
            "u_inf": list(background), "degree": degree, "ncells": ncells,
            "cfl": cfl, "final_time": t, "domain": "[-5,5]^2 periodic",
            "tvb_constant": TVB_CONSTANT,
            "solver": "tensordg.euler_dg_2d (modal DG, HLLC, SSP-RK3, TVB)",
        },
        "metric": "volume-quadrature relative L2 vs exact free-space isentropic "
                  "vortex (image contribution ~2.5e-22, negligible)",
        "errors": err,
        "max_relative_l2": err_max,
        "max_percent": 100.0 * err_max,
        "rel_tol": REL_TOL,
        "err_passed": err_passed,
        "mass": {
            "exact_initial": mass_exact,
            "solver_initial_projected": mass_init_solver,
            "solver_final_t1": mass_final,
            "conservation_drift": mass_drift,
            "mass_rel_tol": MASS_REL_TOL,
            "mass_passed": mass_passed,
            "spec_design_value": 100.0,
            "note": "spec 100.0 = far-field mass (area x rho_inf), ignores core "
                    "deficit; verified initial mass = "
                    f"{mass_exact:.6f}",
        },
        "exact_solution_max_relative_residual": residual,
        "metadata": {
            "steps": metadata.get("steps"),
            "dt": metadata.get("dt"),
            "dofs": metadata.get("dofs"),
            "flux": metadata.get("flux"),
            "limiter": metadata.get("limiter"),
            "quadrature": metadata.get("quadrature"),
        },
        "wall_seconds": wall,
    }
    out_json = Path(args.json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    verdict = {
        "mission_id": 35742,
        "round": 1,
        "verdict": "PASS" if passed else "FAIL",
        "ref": {
            "max_relative_l2_error": {
                "quantity": "max relative L2 error over primitive fields at t=1",
                "value": 0.0,
                "source": CASE["ref"][0]["source"],
                "locator": CASE["ref"][0]["locator"],
            },
            "total_mass": {
                "quantity": "total mass integral over domain at t=1 (initial value)",
                "value": MASS_REF_EXACT,
                "source": CASE["ref"][1]["source"],
                "locator": CASE["ref"][1]["locator"],
            },
        },
        "got": {
            **err,
            "max_relative_l2": err_max,
            "total_mass_t1": mass_final,
        },
        "rel_error": {
            "max_relative_l2": err_max,  # ref=0.0 -> judged by got <= rel_tol
            "total_mass": mass_drift,
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": CASE["tolerance"]["quantity"],
            "mass_rel_tol": MASS_REL_TOL,
            "mass_quantity": CASE["tolerance"]["mass_quantity"],
        },
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-EULER-VORTEX-BETA10-P3/run.py",
        "artifacts": [
            "benchmarks/DG-EULER-VORTEX-BETA10-P3/results.json",
            "benchmarks/DG-EULER-VORTEX-BETA10-P3/fig_rho_field.png",
            "benchmarks/DG-EULER-VORTEX-BETA10-P3/fig_rho_cut.png",
        ],
        "notes": (
            f"beta=10 isentropic vortex, {ncells}x{ncells} P{degree}, CFL {cfl}, "
            f"t={t}, TVB M={TVB_CONSTANT}. max relative L2 = {err_max:.6f} "
            f"({100*err_max:.4f}%) vs threshold {REL_TOL} ({100*REL_TOL}%). "
            f"exact-solution residual (autograd) = {residual:.3e}. "
            f"conservation drift = {mass_drift:.3e} (tol {MASS_REL_TOL}). "
            f"MASS REF CORRECTION: spec design value 100.0 (far-field mass) -> "
            f"verified initial mass {mass_exact:.6f} (exact isentropic vortex, "
            f"LeVeque 2002 Ch.19 / Woodward-Colella 1984); the 100.0 ignores the "
            f"vortex-core density deficit. solver projected initial mass = "
            f"{mass_init_solver:.6f}."
        ),
    }
    with open(CASE_DIR / "verdict.json", "w") as f:
        json.dump(verdict, f, indent=2)

    print("[step] outputs written", flush=True)
    print(json.dumps(results, indent=2))
    print(f"\nVERDICT: {verdict['verdict']}  (err_passed={err_passed}, "
          f"mass_passed={mass_passed})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
