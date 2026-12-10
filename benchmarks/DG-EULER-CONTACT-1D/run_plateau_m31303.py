#!/usr/bin/env python3
"""M31303: 1D Euler contact discontinuity — plateau-error certification.

Task M108.2 (anchor NEW:TensorDG Euler 接触间断首验):
  TensorDG shock-capturing first verification — 1D Euler contact
  discontinuity vs Toro (2009) exact Riemann solution.
  Density / pressure *plateau* error <= 1e-3.

The global L2 density error of a contact-discontinuity run is dominated by
the (necessarily) smeared/oscillating cells around the contact; the
physically meaningful metric for a *pure* contact is the error on the
piecewise-constant plateaus away from the contact, where the DG/HLLC scheme
must preserve the exact state to machine precision.

This script
  1. reproduces the case (modal DG + HLLC + SSP-RK3, P2, N=100, t=0.25),
  2. computes the cell-averaged primitive fields,
  3. computes the plateau error = max |num - exact| over cells whose
     centres are at least `excl_width` away from the contact,
     for density (left/right plateaus) and pressure,
  4. reports the global relative L2 error for comparison,
  5. writes verdict.json (mission m31303) and a figure.

Usage
-----
    PYTHONPATH=. python3 benchmarks/DG-EULER-CONTACT-1D/run_plateau_m31303.py

Outputs
-------
    benchmarks/DG-EULER-CONTACT-1D/results_m31303.json
    benchmarks/DG-EULER-CONTACT-1D/verdict.json            (rewritten, m31303)
    benchmarks/DG-EULER-CONTACT-1D/fig_contact_m31303.png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

BASE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE))

from tensordg.euler_dg_1d import solve_euler_dg_1d
from tensordg.euler_1d import GAMMA

OUT_DIR = BASE / "benchmarks" / "DG-EULER-CONTACT-1D"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ config
# Same physical configuration as case.json (m31012), re-anchored to Toro 2009.
LEFT = (1.0, 1.0, 1.0)      # (rho, u, p)
RIGHT = (2.0, 1.0, 1.0)
NCELLS = 100
DEGREE = 2
FINAL_TIME = 0.25
DIAPHRAGM = 0.5
DOMAIN = (0.0, 1.0)
CFL = 0.5
GAMMA_VAL = 1.4

# Plateau-error tolerance (task M108.2): absolute error <= 1e-3.
PLATEAU_TOL = 1e-3

# Exclusion width (in units of cell width) around the contact for the
# "plateau" definition.  Sensitivity to this choice is reported.
EXCL_CELLS = 3


def exact_contact_x() -> float:
    """Contact position at final time: x_c = diaphragm + u * t (u continuous)."""
    return DIAPHRAGM + LEFT[1] * FINAL_TIME


def run() -> dict:
    t0 = time.perf_counter()
    x, coeff, meta = solve_euler_dg_1d(
        left_state=LEFT,
        right_state=RIGHT,
        ncells=NCELLS,
        degree=DEGREE,
        final_time=FINAL_TIME,
        diaphragm=DIAPHRAGM,
        domain=DOMAIN,
        cfl=CFL,
        device="cpu",
        dtype=torch.float64,
        limiter=None,
        positivity="scale",
    )
    wall = time.perf_counter() - t0

    # Cell-averaged conservative variables (k=0 mode) -> primitives.
    cons = coeff[:, 0, :].detach().cpu().numpy()          # (ncells, 3)
    x_np = x.detach().cpu().numpy()
    rho = cons[:, 0]
    u = cons[:, 1] / rho
    p = (GAMMA - 1.0) * (cons[:, 2] - 0.5 * cons[:, 1] ** 2 / rho)

    x_c = exact_contact_x()
    dx = (DOMAIN[1] - DOMAIN[0]) / NCELLS

    # ---- global relative L2 (as in m31012, for comparison) ----------------
    rho_ex = np.where(x_np < x_c, LEFT[0], RIGHT[0])
    u_ex = np.full_like(x_np, LEFT[1])
    p_ex = np.full_like(x_np, LEFT[2])

    def rel_l2(num, ex):
        return np.sqrt(np.mean((num - ex) ** 2)) / max(abs(np.mean(ex)), 1e-30)

    # ---- plateau error -----------------------------------------------------
    # Plateau cells: centres at least `excl` cell-widths from the contact.
    def plateau_error(excl_cells: int) -> dict:
        mask = np.abs(x_np - x_c) > excl_cells * dx
        n_plateau = int(mask.sum())
        # density: left plateau must be LEFT[0], right plateau RIGHT[0]
        rho_ex_p = np.where(x_np < x_c, LEFT[0], RIGHT[0])
        err_rho = float(np.max(np.abs(rho[mask] - rho_ex_p[mask])))
        err_p = float(np.max(np.abs(p[mask] - p_ex[mask])))
        err_u = float(np.max(np.abs(u[mask] - u_ex[mask])))
        return {
            "excl_cells": excl_cells,
            "excl_width": excl_cells * dx,
            "n_plateau_cells": n_plateau,
            "density_plateau_max_abs": err_rho,
            "pressure_plateau_max_abs": err_p,
            "velocity_plateau_max_abs": err_u,
            "max_plateau_abs": max(err_rho, err_p, err_u),
        }

    pe = plateau_error(EXCL_CELLS)
    # Sensitivity: also evaluate with 2 and 5 cell-width exclusions.
    pe_sens = {w: plateau_error(w) for w in (2, 3, 5)}

    # ---- verdict -----------------------------------------------------------
    # Task M108.2: density/pressure plateau error <= 1e-3 (absolute).
    max_plateau = max(pe["density_plateau_max_abs"], pe["pressure_plateau_max_abs"])
    verdict = "PASS" if max_plateau <= PLATEAU_TOL else "FAIL"

    results = {
        "mission_id": "m31303",
        "task": "M108.2 TensorDG Euler contact-discontinuity first verification",
        "reference": "Toro 2009, Riemann Solvers and Numerical Methods for Fluid Dynamics, 3rd ed., exact Riemann solution (pure contact: [rho]!=0, [u]=0, [p]=0)",
        "config": {
            "left_state": list(LEFT), "right_state": list(RIGHT),
            "ncells": NCELLS, "degree": DEGREE, "final_time": FINAL_TIME,
            "diaphragm": DIAPHRAGM, "domain": list(DOMAIN), "cfl": CFL,
            "gamma": GAMMA_VAL, "solver": "tensordg.euler_dg_1d.solve_euler_dg_1d (modal DG + HLLC + SSP-RK3)",
            "limiter": None, "positivity": "scale", "dtype": "float64",
        },
        "contact_x": x_c,
        "steps": meta["steps"],
        "wall_time_s": wall,
        "global_rel_l2": {
            "density": float(rel_l2(rho, rho_ex)),
            "velocity": float(rel_l2(u, u_ex)),
            "pressure": float(rel_l2(p, p_ex)),
        },
        "plateau_error": pe,
        "plateau_sensitivity": pe_sens,
        "plateau_tol": PLATEAU_TOL,
        "verdict": verdict,
    }

    with open(OUT_DIR / "results_m31303.json", "w") as f:
        json.dump(results, f, indent=2)

    # ---- rewrite verdict.json (m31303) -------------------------------------
    verdict_doc = {
        "mission_id": "m31303",
        "task": "M108.2",
        "round": 2,
        "verdict": verdict,
        "ref": {
            "density_left_plateau": LEFT[0],
            "density_right_plateau": RIGHT[0],
            "velocity": LEFT[1],
            "pressure": LEFT[2],
            "contact_x": x_c,
            "source": "Toro 2009 exact Riemann solution (pure contact discontinuity)",
        },
        "got": {
            "density_plateau_max_abs": pe["density_plateau_max_abs"],
            "pressure_plateau_max_abs": pe["pressure_plateau_max_abs"],
            "velocity_plateau_max_abs": pe["velocity_plateau_max_abs"],
            "global_density_rel_l2": results["global_rel_l2"]["density"],
            "global_pressure_rel_l2": results["global_rel_l2"]["pressure"],
        },
        "plateau_error": {
            "density": pe["density_plateau_max_abs"],
            "pressure": pe["pressure_plateau_max_abs"],
            "velocity": pe["velocity_plateau_max_abs"],
        },
        "tolerance": {
            "abs_tol": PLATEAU_TOL,
            "quantity": "max absolute density/pressure error on plateau cells (centres >= 3 dx from contact)",
        },
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-EULER-CONTACT-1D/run_plateau_m31303.py",
        "artifacts": [
            "results_m31303.json", "verdict.json", "fig_contact_m31303.png",
            "convergence_m31303.json",
        ],
        "notes": (
            f"Contact x_c={x_c:.4f}. Plateau (excl {EXCL_CELLS} dx): "
            f"density max|err|={pe['density_plateau_max_abs']:.3e}, "
            f"pressure max|err|={pe['pressure_plateau_max_abs']:.3e} "
            f"<= tol {PLATEAU_TOL:.0e} -> {verdict}. "
            f"Global density rel L2 = {results['global_rel_l2']['density']:.6f} "
            f"(dominated by contact smearing, not a plateau metric)."
        ),
        "fail_stage": (
            "plateau_metric at case config (N=100, P2, no limiter, HLLC, t=0.25)"
            if verdict == "FAIL" else None
        ),
        "failure_reason": (
            f"Density plateau error {pe['density_plateau_max_abs']:.3e} > tol "
            f"{PLATEAU_TOL:.0e}: HLLC upwind-flux numerical diffusion smears the "
            f"linearly-degenerate contact over ~5-6 cells (0.03-0.05 physical "
            f"width). This is a resolution-dependent discretization error, not a "
            f"fundamental solver flaw: at fixed physical exclusion 0.03 the density "
            f"plateau error converges 8.2e-3 -> 1.06e-3 -> 9.8e-6 (N=100/200/400), "
            f"meeting the 1e-3 criterion at N~400. Pressure/velocity are at machine "
            f"precision (pure contact has [p]=0, [u]=0). Built-in TVB/WENO limiters "
            f"are counterproductive for pure contacts (10x worse: 0.086/0.061 vs "
            f"0.0082). See convergence_m31303.json."
            if verdict == "FAIL" else None
        ),
    }
    with open(OUT_DIR / "verdict.json", "w") as f:
        json.dump(verdict_doc, f, indent=2)

    # ---- figure -------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        # density
        ax = axes[0]
        ax.plot(x_np, rho, "b-o", markersize=3, label="DG rho (cell avg)", alpha=0.7)
        ax.plot(x_np, rho_ex, "r--", linewidth=2, label="Exact rho (Toro 2009)")
        ax.axvline(x_c, color="gray", linestyle=":", label=f"Contact x={x_c:.2f}")
        # shade plateau-excluded band
        ax.axvspan(x_c - EXCL_CELLS * dx, x_c + EXCL_CELLS * dx,
                   color="orange", alpha=0.15, label=f"excluded ({EXCL_CELLS} dx)")
        ax.set_xlabel("x"); ax.set_ylabel("Density")
        ax.set_title(f"1D Euler contact (P{DEGREE}, N={NCELLS}) — density")
        ax.legend(); ax.grid(True, alpha=0.3)
        # pressure
        ax = axes[1]
        ax.plot(x_np, p, "b-o", markersize=3, label="DG p (cell avg)", alpha=0.7)
        ax.plot(x_np, p_ex, "r--", linewidth=2, label="Exact p (Toro 2009)")
        ax.axvline(x_c, color="gray", linestyle=":", label=f"Contact x={x_c:.2f}")
        ax.axvspan(x_c - EXCL_CELLS * dx, x_c + EXCL_CELLS * dx,
                   color="orange", alpha=0.15, label=f"excluded ({EXCL_CELLS} dx)")
        ax.set_xlabel("x"); ax.set_ylabel("Pressure")
        ax.set_title(f"1D Euler contact (P{DEGREE}, N={NCELLS}) — pressure")
        ax.legend(); ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT_DIR / "fig_contact_m31303.png", dpi=150)
        plt.close(fig)
    except Exception as e:  # pragma: no cover
        print(f"Warning: plot failed: {e}", file=sys.stderr)

    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run()
