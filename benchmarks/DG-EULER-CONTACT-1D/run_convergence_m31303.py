#!/usr/bin/env python3
"""M31303: convergence / sensitivity study for the 1D Euler contact plateau metric.

Complements run_plateau_m31303.py (which certifies the N=100, P2, no-limiter
configuration against the task M108.2 plateau tolerance 1e-3).

This script answers the failure-analysis questions:
  * Is the density plateau error a *discretization* error that converges with
    resolution N, or a *solver-capability* floor (contact smearing that does
    not shrink)?
  * Does the plateau metric depend on the exclusion-width definition
    (cell-based vs fixed-physical-width)?
  * Do the built-in limiters (tvb / weno) help or hurt the plateau metric?

Metrics per run:
  - global relative L2 of density (as in m31012)
  - plateau max-abs density error for cell-based exclusions (3dx, 5dx)
  - plateau max-abs density error for fixed-physical-width exclusions
    (0.03, 0.05) -- the physically meaningful "plateau" definition

Output: benchmarks/DG-EULER-CONTACT-1D/convergence_m31303.json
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

LEFT = (1.0, 1.0, 1.0)
RIGHT = (2.0, 1.0, 1.0)
DEGREE = 2
FINAL_TIME = 0.25
DIAPHRAGM = 0.5
DOMAIN = (0.0, 1.0)
CFL = 0.5
GAMMA_VAL = 1.4
X_C = DIAPHRAGM + LEFT[1] * FINAL_TIME  # 0.75


def rel_l2(num, ex):
    return float(np.sqrt(np.mean((num - ex) ** 2)) / max(abs(np.mean(ex)), 1e-30))


def run_case(ncells, limiter=None, tvb_constant=1.0, limiter_stage="every"):
    t0 = time.perf_counter()
    x, coeff, meta = solve_euler_dg_1d(
        left_state=LEFT, right_state=RIGHT, ncells=ncells, degree=DEGREE,
        final_time=FINAL_TIME, diaphragm=DIAPHRAGM, domain=DOMAIN, cfl=CFL,
        device="cpu", dtype=torch.float64, limiter=limiter,
        tvb_constant=tvb_constant, limiter_stage=limiter_stage,
        positivity="scale",
    )
    wall = time.perf_counter() - t0
    cons = coeff[:, 0, :].detach().cpu().numpy()
    x_np = x.detach().cpu().numpy()
    rho = cons[:, 0]
    u = cons[:, 1] / rho
    p = (GAMMA - 1.0) * (cons[:, 2] - 0.5 * cons[:, 1] ** 2 / rho)
    dx = (DOMAIN[1] - DOMAIN[0]) / ncells

    rho_ex = np.where(x_np < X_C, LEFT[0], RIGHT[0])
    u_ex = np.full_like(x_np, LEFT[1])
    p_ex = np.full_like(x_np, LEFT[2])

    def plateau_err(excl_width):
        """max-abs density error over cells >= excl_width from the contact."""
        mask = np.abs(x_np - X_C) > excl_width
        rho_ex_p = np.where(x_np < X_C, LEFT[0], RIGHT[0])
        return {
            "excl_width": excl_width,
            "n_plateau": int(mask.sum()),
            "density_max_abs": float(np.max(np.abs(rho[mask] - rho_ex_p[mask]))),
            "pressure_max_abs": float(np.max(np.abs(p[mask] - p_ex[mask]))),
        }

    return {
        "ncells": ncells,
        "limiter": limiter,
        "tvb_constant": tvb_constant,
        "limiter_stage": limiter_stage,
        "steps": meta["steps"],
        "wall_time_s": wall,
        "global_rel_l2_density": rel_l2(rho, rho_ex),
        "global_rel_l2_pressure": rel_l2(p, p_ex),
        "plateau_cell_3dx": plateau_err(3 * dx),
        "plateau_cell_5dx": plateau_err(5 * dx),
        "plateau_phys_0p03": plateau_err(0.03),
        "plateau_phys_0p05": plateau_err(0.05),
    }


def main():
    # ---- resolution sweep (no limiter, P2) --------------------------------
    sweep = [run_case(n) for n in (100, 200, 400)]

    # ---- limiter sensitivity at N=100 --------------------------------------
    limiters = [
        run_case(100, limiter="tvb", tvb_constant=1.0),
        run_case(100, limiter="tvb", tvb_constant=0.0),   # strict TVD
        run_case(100, limiter="weno"),
    ]

    doc = {
        "mission_id": "m31303",
        "task": "M108.2 convergence/sensitivity study (1D Euler contact plateau)",
        "config": {
            "left_state": list(LEFT), "right_state": list(RIGHT),
            "degree": DEGREE, "final_time": FINAL_TIME, "diaphragm": DIAPHRAGM,
            "domain": list(DOMAIN), "cfl": CFL, "gamma": GAMMA_VAL,
            "solver": "tensordg.euler_dg_1d.solve_euler_dg_1d (modal DG + HLLC + SSP-RK3)",
            "positivity": "scale", "dtype": "float64",
        },
        "contact_x": X_C,
        "resolution_sweep": sweep,
        "limiter_sensitivity": limiters,
    }
    with open(OUT_DIR / "convergence_m31303.json", "w") as f:
        json.dump(doc, f, indent=2)
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    main()
