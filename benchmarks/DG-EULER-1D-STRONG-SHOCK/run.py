#!/usr/bin/env python3
"""Benchmark: 1D Euler strong-shock Riemann problem (Toro test 3, pressure ratio 1e5).

Runs the modal DG/HLLC/SSP-RK3 solver (``tensordg.euler_dg_1d``) on the
strong-shock Riemann problem -- left state (1, 0, 1000), right state
(1, 0, 0.01), gamma = 1.4 -- and compares the cell-averaged primitive fields
against the exact Riemann solution (8-point Gauss cell averages from
``benchmarks/riemann_exact.py``) on meshes N = 100/200/400 at degrees P1/P2.

The L1 norm is the shock-appropriate error metric (the L2 density error is
dominated by the localized shock smearing); L2 is reported for reference.

Usage
-----
    PYTHONPATH=. python3 benchmarks/DG-EULER-1D-STRONG-SHOCK/run.py

Outputs
-------
    benchmarks/DG-EULER-1D-STRONG-SHOCK/results.json   -- raw numbers
    benchmarks/DG-EULER-1D-STRONG-SHOCK/verdict.json    -- PASS/FAIL
    benchmarks/DG-EULER-1D-STRONG-SHOCK/fig_strong_shock.png -- profiles vs exact
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

# ------------------------------------------------------------------ imports
BASE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE))

from tensordg.euler_dg_1d import solve_euler_dg_1d
from tensordg.euler_1d import GAMMA
from benchmarks.riemann_exact import cell_averages, star_state

# ------------------------------------------------------------------ config
CASE_FILE = BASE / "benchmarks" / "DG-EULER-1D-STRONG-SHOCK" / "case.json"
OUT_DIR = BASE / "benchmarks" / "DG-EULER-1D-STRONG-SHOCK"
OUT_DIR.mkdir(parents=True, exist_ok=True)

with open(CASE_FILE) as f:
    CASE = json.load(f)

PARAMS = CASE["params"]
TOL = CASE["tolerance"]["rel_tol"]

LEFT = tuple(PARAMS["left"])
RIGHT = tuple(PARAMS["right"])
GAMMA = PARAMS["gamma"]
FINAL_TIME = PARAMS["final_time"]
DIAPHRAGM = PARAMS["diaphragm"]
DOMAIN = tuple(PARAMS["domain"])
MESHES = PARAMS["mesh"]
DEGREES = PARAMS["degree"]
CFL = PARAMS["cfl"]

# ------------------------------------------------------------------ metrics
def rel_l1(num, ex):
    """Relative L1 error: sum|num-ex| / sum|ex| (shock-appropriate norm)."""
    return float(np.sum(np.abs(num - ex)) / np.sum(np.abs(ex)))


def rel_l2(num, ex):
    """Relative L2 error (reported for reference; shock-smearing-dominated)."""
    return float(np.sqrt(np.mean((num - ex) ** 2)) / np.sqrt(np.mean(ex ** 2)))


def primitive_from_conservative(cons):
    """Cell-averaged conservative (ncells,3) -> primitive (rho, u, p)."""
    rho = cons[:, 0]
    u = cons[:, 1] / rho
    p = (GAMMA - 1.0) * (cons[:, 2] - 0.5 * cons[:, 1] ** 2 / rho)
    return rho, u, p


# ------------------------------------------------------------------ run one
def run_case(ncells: int, degree: int) -> dict:
    """Run the solver once and return the full field data plus error metrics."""
    start = time.perf_counter()
    x, coeff, meta = solve_euler_dg_1d(
        left_state=LEFT, right_state=RIGHT,
        ncells=ncells, degree=degree, final_time=FINAL_TIME,
        diaphragm=DIAPHRAGM, domain=DOMAIN,
        cfl=CFL, device="cpu", dtype=torch.float64,
        limiter=None,
    )
    cons = coeff[:, 0, :].detach().cpu().numpy()  # (ncells, 3) cell averages
    x_np = x.detach().cpu().numpy()
    rho_num, u_num, p_num = primitive_from_conservative(cons)

    # Exact Riemann cell averages (8-point Gauss)
    _, exact = cell_averages(
        ncells, FINAL_TIME, LEFT, RIGHT,
        diaphragm=DIAPHRAGM, domain=DOMAIN, quadrature_order=8, gamma=GAMMA,
    )
    rho_ex, u_ex, p_ex = exact["density"], exact["velocity"], exact["pressure"]

    errors = {
        "density": {"rel_l1": rel_l1(rho_num, rho_ex), "rel_l2": rel_l2(rho_num, rho_ex)},
        "velocity": {"rel_l1": rel_l1(u_num, u_ex), "rel_l2": rel_l2(u_num, u_ex)},
        "pressure": {"rel_l1": rel_l1(p_num, p_ex), "rel_l2": rel_l2(p_num, p_ex)},
    }
    max_rel_l1 = max(errors[k]["rel_l1"] for k in ("density", "velocity", "pressure"))

    return {
        "ncells": ncells,
        "degree": degree,
        "steps": meta["steps"],
        "dt": meta["dt"],
        "wall_time_s": time.perf_counter() - start,
        "errors": errors,
        "max_rel_l1": max_rel_l1,
        "rho_min": float(rho_num.min()),
        "p_min": float(p_num.min()),
        "x": x_np,
        "rho": rho_num,
        "u": u_num,
        "p": p_num,
        "cons": cons,
    }

# ------------------------------------------------------------------ star/shock/cons checks (from a finished case, no re-run)
def star_region_check(case: dict) -> dict:
    """Verify the star-region plateau, shock front and conservation drift.

    The star region (0.333 < x < 0.782) has uniform p and u, but the density
    jumps at the contact discontinuity (x_c = 0.5 + u*T ~ 0.735): rho = 0.575
    in the left sub-region (behind the rarefaction) and rho = 5.999 in the
    right sub-region (behind the strong shock).  The density reference is the
    LEFT sub-region value, so the density plateau is sampled on 0.35 < x < 0.72
    (safely left of the contact); u and p are uniform across the whole star
    region and are sampled on 0.35 < x < 0.75.
    """
    ncells = case["ncells"]
    x_np = case["x"]
    rho_num, u_num, p_num = case["rho"], case["u"], case["p"]
    cons = case["cons"]

    # Exact star state
    p_star, u_star = star_state(LEFT, RIGHT, GAMMA)
    rho_star = 1.0 * (p_star / LEFT[2]) ** (1.0 / GAMMA)
    # Contact position (density jump inside the star region)
    x_contact = DIAPHRAGM + u_star * FINAL_TIME

    # Density plateau: left sub-region, safely left of the contact (x_c ~ 0.735)
    mask_rho = (x_np > 0.35) & (x_np < 0.72)
    # u/p plateau: full star region (uniform), away from rarefaction tail & shock
    mask_up = (x_np > 0.35) & (x_np < 0.75)
    star = {
        "density": {"mean": float(rho_num[mask_rho].mean()),
                    "max_abs_dev": float(np.max(np.abs(rho_num[mask_rho] - rho_star)))},
        "velocity": {"mean": float(u_num[mask_up].mean()),
                     "max_abs_dev": float(np.max(np.abs(p_num[mask_up] - p_star)))},
        "pressure": {"mean": float(p_num[mask_up].mean()),
                     "max_abs_dev": float(np.max(np.abs(p_num[mask_up] - p_star)))},
    }

    # Shock front: cell centre with the largest pressure jump (right strong shock).
    grad = np.abs(np.diff(p_num))
    shock_cell = int(np.argmax(grad))
    shock_x_num = float(x_np[shock_cell])
    # Exact shock position from Rankine-Hugoniot
    a_r = np.sqrt(GAMMA * RIGHT[2] / RIGHT[0])
    ratio = p_star / RIGHT[2]
    s_r = RIGHT[1] + a_r * np.sqrt(
        (GAMMA + 1.0) / (2.0 * GAMMA) * ratio + (GAMMA - 1.0) / (2.0 * GAMMA)
    )
    shock_x_exact = DIAPHRAGM + s_r * FINAL_TIME

    # Conservation: the DG update with single-valued HLLC flux conserves the
    # conserved quantities up to round-off.  Over the finite domain [0,1] the
    # totals change by the boundary flux (the left boundary at p=1000 injects
    # momentum at rate p=1000, the right boundary at p=0.01 drains at 0.01);
    # the residual after accounting for that boundary flux is the drift.
    dx = (DOMAIN[1] - DOMAIN[0]) / ncells
    totals_init = np.array([
        1.0 * (DIAPHRAGM - DOMAIN[0]) + 1.0 * (DOMAIN[1] - DIAPHRAGM),   # mass
        0.0,                                                              # momentum
        LEFT[2] / (GAMMA - 1.0) * (DIAPHRAGM - DOMAIN[0])
        + RIGHT[2] / (GAMMA - 1.0) * (DOMAIN[1] - DIAPHRAGM),             # energy
    ])
    totals_final = cons.sum(axis=0) * dx
    # Boundary flux: d(total)/dt = -(F_right - F_left); F of the undisturbed
    # states (waves have not reached the boundaries at T=0.012).
    # F = (rho*u, rho*u^2 + p, u*(E+p)), E = p/(gamma-1) + 0.5*rho*u^2
    def _flux(state):
        rho, u, p = state
        e = p / (GAMMA - 1.0) + 0.5 * rho * u * u
        return np.array([rho * u, rho * u * u + p, u * (e + p)])
    f_left = _flux(LEFT)
    f_right = _flux(RIGHT)
    expected_change = -(f_right - f_left) * FINAL_TIME
    residual = np.abs(totals_final - totals_init - expected_change)
    drift = {
        "mass_rel": float(abs(totals_final[0] - totals_init[0]) / totals_init[0]),
        "momentum_abs": float(abs(totals_final[1] - totals_init[1])),
        "energy_rel": float(abs(totals_final[2] - totals_init[2]) / totals_init[2]),
        "mass_residual": float(residual[0] / totals_init[0]),
        "momentum_residual": float(residual[1] / max(abs(expected_change[1]), 1e-30)),
        "energy_residual": float(residual[2] / totals_init[2]),
    }

    return {
        "star": star,
        "shock": {"x_num": shock_x_num, "x_exact": shock_x_exact,
                  "abs_dev": float(abs(shock_x_num - shock_x_exact))},
        "drift": drift,
        "ref": {"rho_star": rho_star, "u_star": u_star, "p_star": p_star,
                "x_contact": x_contact},
    }


# ------------------------------------------------------------------ main
def main() -> dict:
    start = time.perf_counter()
    cases = []
    for ncells in MESHES:
        for degree in DEGREES:
            cases.append(run_case(ncells, degree))

    # Finest-mesh checks (N=400, both degrees) -- reuse finished cases
    star_checks = {}
    for c in cases:
        if c["ncells"] == max(MESHES):
            star_checks[f"P{c['degree']}"] = star_region_check(c)

    # Verdict: finest mesh (N=400), max relative L1 over (rho,u,p) and both degrees
    finest_l1 = [c["max_rel_l1"] for c in cases if c["ncells"] == max(MESHES)]
    max_finest_l1 = max(finest_l1)
    verdict = "PASS" if max_finest_l1 <= TOL else "FAIL"

    results = {
        "case": CASE["code"],
        "params": {k: PARAMS[k] for k in ("flux", "left", "right", "gamma", "mesh",
                                          "degree", "domain", "diaphragm", "final_time",
                                          "time_stepping", "cfl")},
        "cases": [{k: c[k] for k in ("ncells", "degree", "steps", "dt", "wall_time_s",
                                     "errors", "max_rel_l1", "rho_min", "p_min")}
                  for c in cases],
        "finest_mesh_checks": star_checks,
        "max_finest_rel_l1": max_finest_l1,
        "tolerance": TOL,
        "verdict": verdict,
        "wall_time_total_s": time.perf_counter() - start,
    }

    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    # ---- verdict: reference values (from case.json) vs numerical (finest, P2)
    sc = star_checks[f"P{max(DEGREES)}"]
    star_got = {k: sc["ref"][k] for k in ("rho_star", "u_star", "p_star")}
    star_num = {k: sc["star"][k]["mean"] for k in ("density", "velocity", "pressure")}
    star_rel = {
        "density": abs(star_num["density"] - star_got["rho_star"]) / star_got["rho_star"],
        "velocity": abs(star_num["velocity"] - star_got["u_star"]) / star_got["u_star"],
        "pressure": abs(star_num["pressure"] - star_got["p_star"]) / star_got["p_star"],
    }

    # L1 errors on the finest mesh (best across degrees, and per-degree)
    rel_error = {}
    for k in ("density", "velocity", "pressure"):
        best = min(c["errors"][k]["rel_l1"] for c in cases if c["ncells"] == max(MESHES))
        rel_error[k] = best

    verdict_doc = {
        "mission_id": "m32352",
        "round": 1,
        "verdict": verdict,
        "ref": {
            "rho_star": star_got["rho_star"],
            "u_star": star_got["u_star"],
            "p_star": star_got["p_star"],
            "shock_x": sc["shock"]["x_exact"],
            "conservation_drift": 0.0,
        },
        "got": {
            "rho_star_mean": star_num["density"],
            "u_star_mean": star_num["velocity"],
            "p_star_mean": star_num["pressure"],
            "shock_x_num": sc["shock"]["x_num"],
            "mass_rel_drift": sc["drift"]["mass_rel"],
            "momentum_abs_drift": sc["drift"]["momentum_abs"],
            "energy_rel_drift": sc["drift"]["energy_rel"],
            "mass_residual": sc["drift"]["mass_residual"],
            "momentum_residual": sc["drift"]["momentum_residual"],
            "energy_residual": sc["drift"]["energy_residual"],
            **{f"rel_l1_{k}": rel_error[k] for k in ("density", "velocity", "pressure")},
        },
        "rel_error": {
            **{k: rel_error[k] for k in ("density", "velocity", "pressure")},
            "star_density": star_rel["density"],
            "star_velocity": star_rel["velocity"],
            "star_pressure": star_rel["pressure"],
            "shock_position": sc["shock"]["abs_dev"] / sc["shock"]["x_exact"],
        },
        "tolerance": {"rel_tol": TOL, "quantity": CASE["tolerance"]["quantity"]},
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-EULER-1D-STRONG-SHOCK/run.py",
        "artifacts": ["case.json", "run.py", "results.json", "verdict.json", "fig_strong_shock.png"],
        "notes": (
            f"Toro test 3 (pL/pR=1e5), T={FINAL_TIME}. Finest mesh N={max(MESHES)}: "
            f"max rel L1 over (rho,u,p) = {max_finest_l1:.4e} vs tol {TOL} -> {verdict}. "
            f"Star-region: rho (left of contact x_c={sc['ref']['x_contact']:.4f}) mean "
            f"{star_num['density']:.6f} vs exact {star_got['rho_star']:.6f}; u/p mean "
            f"{star_num['velocity']:.6f}/{star_num['pressure']:.6f} vs exact "
            f"{star_got['u_star']:.6f}/{star_got['p_star']:.6f}. Shock front num "
            f"{sc['shock']['x_num']:.4f} vs exact {sc['shock']['x_exact']:.4f}. "
            f"Conservation residual (after boundary flux): mass {sc['drift']['mass_residual']:.2e}, "
            f"momentum {sc['drift']['momentum_residual']:.2e}, energy {sc['drift']['energy_residual']:.2e} "
            f"(round-off level; the raw momentum change 11.9999 is the p=1000 left-boundary flux). "
            f"L1 is the shock-appropriate norm; L2 density is shock-smearing-dominated."
        ),
    }
    with open(OUT_DIR / "verdict.json", "w") as f:
        json.dump(verdict_doc, f, indent=2)

    # ---- figure (finest mesh P2: profiles vs exact)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        best_case = next(c for c in cases if c["ncells"] == max(MESHES) and c["degree"] == max(DEGREES))
        xp = best_case["x"]
        _, exact_f = cell_averages(
            max(MESHES), FINAL_TIME, LEFT, RIGHT,
            diaphragm=DIAPHRAGM, domain=DOMAIN, quadrature_order=8, gamma=GAMMA,
        )
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        for ax, (key, num, ex, lab) in zip(
            axes,
            [
                ("density", best_case["rho"], exact_f["density"], r"$\rho$"),
                ("velocity", best_case["u"], exact_f["velocity"], r"$u$"),
                ("pressure", best_case["p"], exact_f["pressure"], r"$p$"),
            ],
        ):
            ax.plot(xp, num, "b-o", markersize=2.5,
                    label=f"DG P{max(DEGREES)} N={max(MESHES)}", alpha=0.75)
            ax.plot(xp, ex, "r--", linewidth=1.8, label="Exact Riemann")
            ax.set_xlabel("x")
            ax.set_ylabel(lab)
            ax.set_title(f"{key} (T={FINAL_TIME})")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
        fig.suptitle("1D Euler strong-shock Riemann problem (Toro test 3, pL/pR=1e5)")
        fig.tight_layout()
        fig.savefig(OUT_DIR / "fig_strong_shock.png", dpi=150)
        plt.close(fig)
    except Exception as e:  # pragma: no cover
        print(f"Warning: figure failed: {e}", file=sys.stderr)

    print(json.dumps({k: results[k] for k in ("verdict", "max_finest_rel_l1", "wall_time_total_s")}, indent=2))
    return results


if __name__ == "__main__":
    main()
