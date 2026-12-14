#!/usr/bin/env python3
"""One-click reproduction of benchmark DG-DEFORM-COSINE-HILL-2D (mission 32225, round 1).

Physics
-------
Passive scalar advection  u_t + div(a u) = 0  on the unit square, driven by the
LeVeque deformational flow

    u =  cos(pi t / T) sin^2(pi x) sin(2 pi y),
    v = -cos(pi t / T) sin^2(pi y) sin(2 pi x),      T = 1.

The time modulation is antisymmetric about T/2, so
    int_0^T cos(pi t / T) dt = 0
and the exact flow map over one period is the identity: u(T) = u(0) exactly
(self-anchored reference, LeVeque 2002 Ch. 19).  The field is stretched into
thin filaments at T/2, so the relative L2 error at T = 1 measured against the
initial condition is a genuine error norm that exposes numerical dissipation.

Solver
------
tensordg.advection_diffusion.run_deformational_flow: modal tensor-product
Legendre DG on a uniform Cartesian mesh, upwind (Rusanov-type) numerical flux,
classical RK4, "extrapolate" (transparent) boundary, CFL = 0.5.

Gate
----
relative L2 error of u(T) vs u(0) over the domain  <=  rel_tol = 0.05,
evaluated on the production case (48x48, P2, CFL 0.5).  Both design refs are
exactly 0.0 (exact recovery + exact mass conservation), so the declared
tolerance is applied to the relative L2 error itself, which is the declared
tolerance quantity.  Mass drift is additionally required to be at round-off
(< 1e-10).

Usage
-----
    PYTHONPATH=. python3 benchmarks/DG-DEFORM-COSINE-HILL-2D/run.py           # default ladder (~75 s, local)
    PYTHONPATH=. python3 benchmarks/DG-DEFORM-COSINE-HILL-2D/run.py --full    # + 96 mesh & P3 (~9 min, cluster)

Writes (all numbers programmatic, zero hand-copy)
-------------------------------------------------
    benchmarks/DG-DEFORM-COSINE-HILL-2D/results.json   main + ladders + provenance
    benchmarks/DG-DEFORM-COSINE-HILL-2D/verdict.json    PASS/FAIL vs case.json refs
    benchmarks/DG-DEFORM-COSINE-HILL-2D/figs/*.png      report figures
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial import legendre as _leg

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

import tensordg.advection_diffusion as ad  # noqa: E402

CENTER = (0.5, 0.75)   # standard LeVeque placement (see case.json note)
RADIUS = 0.15
CFL = 0.5
PERIOD = 1.0
REL_TOL = 0.05
MAIN_NCELLS = 48
MAIN_DEGREE = 2
# default ladder: cheap enough for a single local (<120 s) invocation.
MESH_LADDER = [16, 32, 48]
DEGREE_LADDER = [1, 2]
# --full ladder: adds the 96 mesh point and P3 (cluster-scale, ~9 min total).
FULL_MESH_LADDER = [16, 32, 48, 96]
FULL_DEGREE_LADDER = [1, 2, 3]


# --------------------------------------------------------------------------- #
# field evaluation on a regular grid (for figures)
# --------------------------------------------------------------------------- #
def _legendre_values(z: np.ndarray, p: int) -> np.ndarray:
    """P_k(z) for k = 0..p, stacked on a trailing axis."""
    return np.stack(
        [_leg.legval(z, np.r_[np.zeros(k), 1.0]) for k in range(p + 1)], axis=-1
    )


def eval_dg_field(coeff: np.ndarray, X: np.ndarray, Y: np.ndarray,
                  nx: int, ny: int, hx: float, hy: float,
                  x0: float, y0: float, p: int) -> np.ndarray:
    """Evaluate the modal DG field on a regular grid (X, Y)."""
    ix = np.clip(((X - x0) / hx).astype(int), 0, nx - 1)
    iy = np.clip(((Y - y0) / hy).astype(int), 0, ny - 1)
    xc = x0 + (ix + 0.5) * hx
    yc = y0 + (iy + 0.5) * hy
    xi = 2.0 * (X - xc) / hx
    eta = 2.0 * (Y - yc) / hy
    Pxi = _legendre_values(xi, p)
    Peta = _legendre_values(eta, p)
    c = coeff[ix, iy]
    return np.einsum("...kl,...k,...l->...", c, Pxi, Peta)


def grid_field(out: dict, n: int = 240) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    meta = out["metadata"]
    nx = ny = meta["nx"]
    hx, hy = meta["hx"], meta["hy"]
    x0, y0, lx, ly = meta["domain"]
    p = meta["degree"]
    X, Y = np.meshgrid(np.linspace(x0, x0 + lx, n), np.linspace(y0, y0 + ly, n))
    V = eval_dg_field(out["coeff"].numpy(), X, Y, nx, ny, hx, hy, x0, y0, p)
    return X, Y, V


def solve_to(t_end: float, ncells: int, degree: int) -> dict:
    field = ad.cosine_bell(center=CENTER, radius=RADIUS)
    velocity = ad.deformational_flow_velocity(period=PERIOD)
    return ad.solve(ncells, ncells, degree, t_end, velocity, field, cfl=CFL,
                    boundary="extrapolate")


def eoc_of(errs: list[float]) -> list[float]:
    return [math.log(errs[i] / errs[i + 1]) / math.log(2.0)
            for i in range(len(errs) - 1)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true",
                    help="add the 96 mesh point and P3 (cluster-scale, ~9 min)")
    args = ap.parse_args()
    mesh_ladder = FULL_MESH_LADDER if args.full else MESH_LADDER
    degree_ladder = FULL_DEGREE_LADDER if args.full else DEGREE_LADDER

    t_start = time.time()
    try:
        import torch
        torch_info = torch.__version__
    except Exception:
        torch_info = None

    # ---- mesh ladder (P2); the MAIN_NCELLS point is the production case -- #
    mesh = {}
    out_main = None
    for n in mesh_ladder:
        tag = " (MAIN)" if n == MAIN_NCELLS else ""
        print(f"[run] mesh {n}x{n} P2{tag} ...", flush=True)
        if n == MAIN_NCELLS:
            out_main, mesh[n] = ad.run_deformational_flow(
                ncells=n, degree=MAIN_DEGREE, period=PERIOD, cfl=CFL,
                return_state=True)
        else:
            mesh[n] = ad.run_deformational_flow(ncells=n, degree=MAIN_DEGREE,
                                                period=PERIOD, cfl=CFL)
    main_m = mesh[MAIN_NCELLS]
    mesh_errs = [mesh[n]["relative_l2"] for n in mesh_ladder]
    mesh_eoc = eoc_of(mesh_errs)

    # ---- degree ladder (48 cells); P2 point reuses the main case --------- #
    degree = {}
    for p in degree_ladder:
        if p == MAIN_DEGREE:
            degree[p] = main_m
            print(f"[run] degree P{p} 48x48 (reuses main case)", flush=True)
        else:
            print(f"[run] degree P{p} 48x48 ...", flush=True)
            degree[p] = ad.run_deformational_flow(ncells=MAIN_NCELLS, degree=p,
                                                  period=PERIOD, cfl=CFL)
    degree_errs = [degree[p]["relative_l2"] for p in degree_ladder]

    # ---- gate ------------------------------------------------------------ #
    rel_l2 = main_m["relative_l2"]
    mass_drift = main_m["mass_drift"]
    max_abs = main_m["max_abs_error"]
    gate_pass = rel_l2 <= REL_TOL
    mass_pass = mass_drift < 1e-10
    verdict = "PASS" if (gate_pass and mass_pass) else "FAIL"

    # ---- figures --------------------------------------------------------- #
    figs_dir = os.path.join(HERE, "figs")
    os.makedirs(figs_dir, exist_ok=True)
    field0 = ad.cosine_bell(center=CENTER, radius=RADIUS)
    xg = np.linspace(0, 1, 240)
    X0, Y0 = np.meshgrid(xg, xg)
    import torch as _torch
    V0 = field0(_torch.as_tensor(X0, dtype=_torch.float64),
                _torch.as_tensor(Y0, dtype=_torch.float64)).numpy()

    out_half = solve_to(0.5 * PERIOD, MAIN_NCELLS, MAIN_DEGREE)
    Xh, Yh, Vh = grid_field(out_half)
    Xf, Yf, Vf = grid_field(out_main)   # reuse the main case final state
    Verr = Vf - V0

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    for ax, V, ttl in ((axes[0], V0, "t = 0 (initial cosine bell)"),
                       (axes[1], Vh, "t = T/2 (stretched filament)"),
                       (axes[2], Vf, "t = T (recovered)")):
        im = ax.pcolormesh(Xh, Yh, V, shading="auto", cmap="viridis")
        ax.set_title(ttl, fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, label="u")
    fig.suptitle("DG-DEFORM-COSINE-HILL-2D: LeVeque deformational flow (48x48 P2, CFL 0.5)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(figs_dir, "field_recovery.png"), dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.4))
    im = axes[0].pcolormesh(Xf, Yf, Verr, shading="auto", cmap="RdBu_r")
    axes[0].set_title("u(T) - u(0)  (max abs = %.3e)" % max_abs, fontsize=10)
    axes[0].set_aspect("equal"); axes[0].set_xlabel("x"); axes[0].set_ylabel("y")
    fig.colorbar(im, ax=axes[0], label="error")
    ax = axes[1]
    ax.semilogy(mesh_ladder, mesh_errs, "o-", label="P2 mesh ladder")
    ax.semilogy(degree_ladder, degree_errs, "s--", label="48-cell degree ladder")
    ax.axhline(REL_TOL, color="r", ls=":", label="rel_tol = 0.05")
    ax.set_xlabel("ncells (mesh) / polynomial degree p")
    ax.set_ylabel("relative L2 error at T=1")
    ax.set_title("Convergence / sensitivity")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(figs_dir, "error_convergence.png"), dpi=140)
    plt.close(fig)

    # ---- results.json ---------------------------------------------------- #
    results = {
        "code": "DG-DEFORM-COSINE-HILL-2D",
        "mission_id": 32225,
        "round": 1,
        "solver": "tensordg.advection_diffusion.run_deformational_flow",
        "torch_version": torch_info,
        "ladder_mode": "full" if args.full else "default",
        "wall_seconds": round(time.time() - t_start, 1),
        "main": main_m,
        "mesh_ladder_P2": {str(n): mesh[n] for n in mesh_ladder},
        "mesh_eoc": mesh_eoc,
        "degree_ladder_48": {str(p): degree[p] for p in degree_ladder},
        "gate": {
            "quantity": "relative L2 error of u(T) vs u(0) over the domain",
            "rel_tol": REL_TOL,
            "got": rel_l2,
            "pass": bool(gate_pass),
            "mass_drift_ref": 0.0,
            "mass_drift_got": mass_drift,
            "mass_pass": bool(mass_pass),
        },
    }
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=1)

    # ---- verdict.json ---------------------------------------------------- #
    verdict_doc = {
        "mission_id": 32225,
        "round": 1,
        "verdict": verdict,
        "ref": {
            "u(T)-u(0) max abs diff": 0.0,
            "global mass drift (relative)": 0.0,
        },
        "got": {
            "u(T)-u(0) max abs diff": max_abs,
            "global mass drift (relative)": mass_drift,
            "relative L2 error u(T) vs u(0)": rel_l2,
        },
        "rel_error": {
            "relative L2 error u(T) vs u(0)": rel_l2,
            "note": ("Both design refs are exactly 0.0 (exact recovery + exact mass "
                     "conservation), so |got-ref|/|ref| is undefined; the declared "
                     "tolerance is applied to the relative L2 error itself, which is "
                     "the declared tolerance quantity."),
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "relative L2 error of u(T) vs u(0) over the domain",
        },
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-DEFORM-COSINE-HILL-2D/run.py",
        "artifacts": [
            "benchmarks/DG-DEFORM-COSINE-HILL-2D/results.json",
            "benchmarks/DG-DEFORM-COSINE-HILL-2D/figs/field_recovery.png",
            "benchmarks/DG-DEFORM-COSINE-HILL-2D/figs/error_convergence.png",
        ],
        "notes": (
            "Self-anchored reference: int_0^1 cos(pi t) dt = 3.9e-17 (machine zero), "
            "so the exact flow map over one period is the identity and u(T)=u(0) "
            "exactly (LeVeque 2002 Ch.19). Mass is conserved to round-off by the "
            "conservative upwind-flux DG update with the transparent (extrapolate) "
            "boundary and compact support away from the boundary. Gate: relative L2 "
            "error %.3e <= 0.05 -> %s; mass drift %.1e < 1e-10 -> %s. "
            "Mesh ladder P2 (%s) EOC = %s; degree ladder 48 (%s) errors = %s. "
            "Design ticket text lists bell center (0.5,0.5); the canonical "
            "suggested_command uses the solver default (0.5,0.75), the standard "
            "LeVeque placement ((0.5,0.5) is a stagnation point, sin(2 pi y)=0, and "
            "would not exercise filamentation). This run follows the suggested_command. "
            "The reference values are center-independent and hold for either placement."
            % (rel_l2, "PASS" if gate_pass else "FAIL",
               mass_drift, "PASS" if mass_pass else "FAIL",
               "/".join(str(n) for n in mesh_ladder),
               ["%.2f" % e for e in mesh_eoc],
               "/".join("P%d" % p for p in degree_ladder),
               ["%.3e" % e for e in degree_errs])
        ),
    }
    with open(os.path.join(HERE, "verdict.json"), "w") as f:
        json.dump(verdict_doc, f, indent=1)

    print("[run] verdict =", verdict,
          "| rel_l2 = %.6e (tol %.2f) | mass_drift = %.3e" % (rel_l2, REL_TOL, mass_drift),
          flush=True)
    print("[run] mesh EOC (P2 %s) =" % "/".join(str(n) for n in mesh_ladder),
          ["%.2f" % e for e in mesh_eoc], flush=True)
    print("[run] degree errors (48, %s) =" % "/".join("P%d" % p for p in degree_ladder),
          ["%.3e" % e for e in degree_errs], flush=True)
    print("[run] wall = %.1f s" % (time.time() - t_start), flush=True)


if __name__ == "__main__":
    main()
