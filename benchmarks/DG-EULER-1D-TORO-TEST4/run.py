#!/usr/bin/env python3
"""Benchmark: 1D Euler extreme pressure-ratio Riemann problem (Toro 2009 Table 4.1 test 4).

Runs the modal DG/HLLC/SSP-RK3 solver (``tensordg.euler_dg_1d``) on the
extreme pressure-ratio Riemann problem -- left state (1, 0, 0.01), right state
(1, 0, 100), gamma = 1.4 -- and compares the cell-averaged primitive fields
against the exact Riemann solution (8-point Gauss cell averages from
``benchmarks/riemann_exact.py``).

Key features:
- Pressure ratio pR/pL = 10000 (extreme)
- Left-going strong shock (density compression ~6x)
- Fast star flow u* = -6.196
- Right-going strong rarefaction
- Tests HLLC wave speeds, TVB limiting, positivity, star-state accuracy

Usage
-----
    PYTHONPATH=. python3 benchmarks/DG-EULER-1D-TORO-TEST4/run.py

Outputs
-------
    benchmarks/DG-EULER-1D-TORO-TEST4/results.json   -- raw numbers
    benchmarks/DG-EULER-1D-TORO-TEST4/verdict.json    -- PASS/FAIL
    benchmarks/DG-EULER-1D-TORO-TEST4/fig_toro_test4.png -- profiles vs exact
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
from tensordg.euler_1d import GAMMA as DG_GAMMA
from benchmarks.riemann_exact import cell_averages, star_state

# ------------------------------------------------------------------ config
CASE_FILE = BASE / "benchmarks" / "DG-EULER-1D-TORO-TEST4" / "case.json"
OUT_DIR = BASE / "benchmarks" / "DG-EULER-1D-TORO-TEST4"
OUT_DIR.mkdir(parents=True, exist_ok=True)

with open(CASE_FILE) as f:
    CASE = json.load(f)

PARAMS = CASE["params"]
TOL = CASE["tolerance"]["rel_tol"]

LEFT = tuple(PARAMS["left_state"])
RIGHT = tuple(PARAMS["right_state"])
GAMMA = PARAMS["gamma"]
FINAL_TIME = PARAMS["final_time"]
DIAPHRAGM = PARAMS["diaphragm"]
DOMAIN = tuple(PARAMS["domain"])
NCELLS = PARAMS["ncells"]
DEGREE = PARAMS["degree"]
CFL = PARAMS["cfl"]
LIMITER = PARAMS.get("limiter", None)
TVB_CONSTANT = PARAMS.get("tvb_constant", 1.0)
LIMITER_STAGE = PARAMS.get("limiter_stage", "every")
STAR_WINDOW = tuple(PARAMS.get("star_plateau_window", [0.36, 0.44]))

# ------------------------------------------------------------------ reference values (verified against riemann_exact.py)
p_star_exact, u_star_exact = star_state(LEFT, RIGHT, GAMMA)
rho_star_L = LEFT[0] * ((p_star_exact / LEFT[2] + (GAMMA - 1) / (GAMMA + 1))
                         / ((GAMMA - 1) / (GAMMA + 1) * p_star_exact / LEFT[2] + 1))
rho_star_R = RIGHT[0] * (p_star_exact / RIGHT[2]) ** (1.0 / GAMMA)
shock_speed = (rho_star_L * u_star_exact - LEFT[0] * LEFT[1]) / (rho_star_L - LEFT[0])
shock_x_exact = DIAPHRAGM + shock_speed * FINAL_TIME

# Initial mass
INITIAL_MASS = LEFT[0] * DIAPHRAGM + RIGHT[0] * (1.0 - DIAPHRAGM)

# ------------------------------------------------------------------ metrics
def primitive_from_conservative(cons, gamma):
    """Cell-averaged conservative (ncells,3) -> primitive (rho, u, p)."""
    rho = cons[:, 0]
    u = cons[:, 1] / np.maximum(rho, 1e-12)
    p = (gamma - 1.0) * (cons[:, 2] - 0.5 * cons[:, 1] ** 2 / np.maximum(rho, 1e-12))
    return rho, u, p


def star_plateau_mean(x, num, window):
    """Mean value over the star plateau window in x-space."""
    mask = (x >= window[0]) & (x <= window[1])
    if mask.sum() == 0:
        return float('nan')
    return float(num[mask].mean())


# ------------------------------------------------------------------ run
def run_case():
    """Run the solver and return results."""
    start = time.perf_counter()
    x, coeff, meta = solve_euler_dg_1d(
        left_state=LEFT, right_state=RIGHT,
        ncells=NCELLS, degree=DEGREE, final_time=FINAL_TIME,
        diaphragm=DIAPHRAGM, domain=DOMAIN,
        cfl=CFL, device="cpu", dtype=torch.float64,
        limiter=LIMITER, tvb_constant=TVB_CONSTANT,
        limiter_stage=LIMITER_STAGE,
    )
    cons = coeff[:, 0, :].detach().cpu().numpy()  # (ncells, 3) cell averages
    x_np = x.detach().cpu().numpy()
    rho_num, u_num, p_num = primitive_from_conservative(cons, GAMMA)

    # Exact Riemann cell averages (8-point Gauss)
    _, exact = cell_averages(
        NCELLS, FINAL_TIME, LEFT, RIGHT,
        diaphragm=DIAPHRAGM, domain=DOMAIN, quadrature_order=8, gamma=GAMMA,
    )
    rho_ex, u_ex, p_ex = exact["density"], exact["velocity"], exact["pressure"]

    # Star plateau means (over x-space window)
    p_star_num = star_plateau_mean(x_np, p_num, STAR_WINDOW)
    u_star_num = star_plateau_mean(x_np, u_num, STAR_WINDOW)
    rho_star_L_num = star_plateau_mean(x_np, rho_num, STAR_WINDOW)

    # Star-state relative errors
    rel_p_star = abs(p_star_num - p_star_exact) / abs(p_star_exact)
    rel_u_star = abs(u_star_num - u_star_exact) / abs(u_star_exact)
    rel_rho_L = abs(rho_star_L_num - rho_star_L) / abs(rho_star_L)
    # Right star density is in the rarefaction branch of the star region
    rel_rho_R = abs(star_plateau_mean(x_np, rho_num, STAR_WINDOW) - rho_star_R) / abs(rho_star_R)

    # Shock position (find cell with max density gradient)
    density_grad = np.abs(np.diff(rho_num))
    shock_idx = int(np.argmax(density_grad))
    shock_x_num = float(x_np[shock_idx])
    rel_shock_x = abs(shock_x_num - shock_x_exact) / abs(shock_x_exact)

    # Conservation: compute total mass from cell averages
    dx = (DOMAIN[1] - DOMAIN[0]) / NCELLS
    total_mass = float(np.sum(rho_num) * dx)
    mass_drift = abs(total_mass - INITIAL_MASS) / INITIAL_MASS

    # L1 errors
    rel_l1_rho = float(np.sum(np.abs(rho_num - rho_ex)) / np.sum(np.abs(rho_ex)))
    rel_l1_u = float(np.sum(np.abs(u_num - u_ex)) / np.sum(np.abs(u_ex)))
    rel_l1_p = float(np.sum(np.abs(p_num - p_ex)) / np.sum(np.abs(p_ex)))

    wall_time = time.perf_counter() - start

    return {
        "ncells": NCELLS,
        "degree": DEGREE,
        "steps": meta["steps"],
        "dt": meta["dt"],
        "wall_time_s": wall_time,
        "limiter": LIMITER,
        "tvb_constant": TVB_CONSTANT,
        "limiter_stage": LIMITER_STAGE,
        # Star plateau
        "p_star_num": p_star_num,
        "u_star_num": u_star_num,
        "rho_star_L_num": rho_star_L_num,
        # Star-state relative errors
        "rel_p_star": rel_p_star,
        "rel_u_star": rel_u_star,
        "rel_rho_L": rel_rho_L,
        "rel_rho_R": rel_rho_R,
        # Shock position
        "shock_x_num": shock_x_num,
        "shock_x_exact": shock_x_exact,
        "rel_shock_x": rel_shock_x,
        # Conservation
        "total_mass": total_mass,
        "mass_drift": mass_drift,
        # L1 errors
        "rel_l1_rho": rel_l1_rho,
        "rel_l1_u": rel_l1_u,
        "rel_l1_p": rel_l1_p,
        # Min values (positivity check)
        "rho_min": float(rho_num.min()),
        "p_min": float(p_num.min()),
        # Fields for plotting
        "x": x_np.tolist(),
        "rho_num": rho_num.tolist(),
        "u_num": u_num.tolist(),
        "p_num": p_num.tolist(),
        "rho_ex": rho_ex.tolist(),
        "u_ex": u_ex.tolist(),
        "p_ex": p_ex.tolist(),
    }


def main():
    print(f"=== DG-EULER-1D-TORO-TEST4 ===")
    print(f"Left:  {LEFT}, Right: {RIGHT}")
    print(f"gamma={GAMMA}, T={FINAL_TIME}, N={NCELLS}, P={DEGREE}, CFL={CFL}")
    print(f"Limiter: {LIMITER}, TVB M={TVB_CONSTANT}, stage={LIMITER_STAGE}")
    print(f"Star window: {STAR_WINDOW}")
    print(f"Reference: p*={p_star_exact:.6f}, u*={u_star_exact:.6f}")
    print(f"Reference: rho*_L={rho_star_L:.6f}, rho*_R={rho_star_R:.6f}")
    print(f"Reference: shock_x={shock_x_exact:.6f}")
    print()

    results = run_case()

    # Verdict: check star-state pressure relative error against tolerance
    verdict = "PASS" if results["rel_p_star"] <= TOL else "FAIL"

    results_doc = {
        "ncells": results["ncells"],
        "degree": results["degree"],
        "steps": results["steps"],
        "dt": results["dt"],
        "wall_time_s": results["wall_time_s"],
        "limiter": results["limiter"],
        "p_star_num": results["p_star_num"],
        "u_star_num": results["u_star_num"],
        "rho_star_L_num": results["rho_star_L_num"],
        "rel_p_star": results["rel_p_star"],
        "rel_u_star": results["rel_u_star"],
        "rel_rho_L": results["rel_rho_L"],
        "rel_rho_R": results["rel_rho_R"],
        "shock_x_num": results["shock_x_num"],
        "shock_x_exact": results["shock_x_exact"],
        "rel_shock_x": results["rel_shock_x"],
        "total_mass": results["total_mass"],
        "mass_drift": results["mass_drift"],
        "rel_l1_rho": results["rel_l1_rho"],
        "rel_l1_u": results["rel_l1_u"],
        "rel_l1_p": results["rel_l1_p"],
        "rho_min": results["rho_min"],
        "p_min": results["p_min"],
    }

    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(results_doc, f, indent=2)

    # Verdict document
    verdict_doc = {
        "mission_id": "m33425",
        "round": 1,
        "verdict": verdict,
        "ref": {
            "p_star": p_star_exact,
            "u_star": u_star_exact,
            "rho_star_L": rho_star_L,
            "rho_star_R": rho_star_R,
            "shock_x": shock_x_exact,
            "initial_mass": INITIAL_MASS,
            "star_plateau_p": p_star_exact,
        },
        "got": {
            "p_star_plateau_mean": results["p_star_num"],
            "u_star_plateau_mean": results["u_star_num"],
            "rho_star_L_plateau_mean": results["rho_star_L_num"],
            "shock_x_num": results["shock_x_num"],
            "total_mass": results["total_mass"],
            "mass_drift": results["mass_drift"],
            "rho_min": results["rho_min"],
            "p_min": results["p_min"],
            "rel_l1_rho": results["rel_l1_rho"],
            "rel_l1_u": results["rel_l1_u"],
            "rel_l1_p": results["rel_l1_p"],
        },
        "rel_error": {
            "p_star_plateau": results["rel_p_star"],
            "u_star_plateau": results["rel_u_star"],
            "rho_star_L": results["rel_rho_L"],
            "rho_star_R": results["rel_rho_R"],
            "shock_position": results["rel_shock_x"],
            "mass_drift": results["mass_drift"],
            "rel_l1_density": results["rel_l1_rho"],
            "rel_l1_velocity": results["rel_l1_u"],
            "rel_l1_pressure": results["rel_l1_p"],
        },
        "tolerance": {
            "rel_tol": TOL,
            "quantity": "relative error of the star-state pressure plateau p* over 0.36 < x < 0.44 (ncells=200, P1)",
        },
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-EULER-1D-TORO-TEST4/run.py",
        "artifacts": ["case.json", "run.py", "results.json", "verdict.json", "fig_toro_test4.png"],
        "notes": (
            f"Toro test 4 (pL/pR=1e-4), T={FINAL_TIME}, N={NCELLS}, P{DEGREE}, "
            f"limiter={LIMITER}, TVB M={TVB_CONSTANT}, stage={LIMITER_STAGE}. "
            f"Star plateau p*={results['p_star_num']:.6f} vs exact {p_star_exact:.6f} "
            f"(rel_err={results['rel_p_star']:.2e} {'<= ' if results['rel_p_star'] <= TOL else '> '}tol {TOL}) -> {verdict}. "
            f"Shock x_num={results['shock_x_num']:.4f} vs exact {shock_x_exact:.4f} "
            f"(rel_err={results['rel_shock_x']:.2e}). "
            f"Mass drift={results['mass_drift']:.2e}. "
            f"Positivity: rho_min={results['rho_min']:.6f}, p_min={results['p_min']:.6f}."
        ),
    }

    with open(OUT_DIR / "verdict.json", "w") as f:
        json.dump(verdict_doc, f, indent=2)

    # ---- figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        x = np.array(results["x"])
        rho_num = np.array(results["rho_num"])
        u_num = np.array(results["u_num"])
        p_num = np.array(results["p_num"])
        rho_ex = np.array(results["rho_ex"])
        u_ex = np.array(results["u_ex"])
        p_ex = np.array(results["p_ex"])

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

        for ax, (key, num, ex, lab) in zip(
            axes,
            [
                ("density", rho_num, rho_ex, r"$\rho$"),
                ("velocity", u_num, u_ex, r"$u$"),
                ("pressure", p_num, p_ex, r"$p$"),
            ],
        ):
            ax.plot(x, num, "b-o", markersize=2.0,
                    label=f"DG P{DEGREE} N={NCELLS}", alpha=0.75)
            ax.plot(x, ex, "r--", linewidth=1.5, label="Exact Riemann")
            # Mark star plateau window
            ax.axvline(STAR_WINDOW[0], color="green", linestyle=":", alpha=0.5, linewidth=1)
            ax.axvline(STAR_WINDOW[1], color="green", linestyle=":", alpha=0.5, linewidth=1)
            ax.axvline(shock_x_exact, color="red", linestyle=":", alpha=0.5, linewidth=1,
                       label=f"shock x={shock_x_exact:.4f}")
            ax.set_xlabel("x")
            ax.set_ylabel(lab)
            ax.set_title(f"{key} (T={FINAL_TIME})")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        fig.suptitle(
            f"1D Euler extreme pressure-ratio Riemann (Toro test 4)\n"
            f"pL=0.01, pR=100, T={FINAL_TIME}, N={NCELLS}, P{DEGREE}, "
            f"limiter={LIMITER}, verdict={verdict}",
            fontsize=11, fontweight="bold"
        )
        fig.tight_layout()
        fig.savefig(OUT_DIR / "fig_toro_test4.png", dpi=150)
        plt.close(fig)
    except Exception as e:
        print(f"Warning: figure failed: {e}", file=sys.stderr)

    print(f"\n=== RESULTS ===")
    print(f"Verdict: {verdict}")
    print(f"Star plateau p* = {results['p_star_num']:.6f} (exact {p_star_exact:.6f}, rel_err={results['rel_p_star']:.2e})")
    print(f"Star plateau u* = {results['u_star_num']:.6f} (exact {u_star_exact:.6f}, rel_err={results['rel_u_star']:.2e})")
    print(f"Shock x = {results['shock_x_num']:.4f} (exact {shock_x_exact:.4f}, rel_err={results['rel_shock_x']:.2e})")
    print(f"Mass drift = {results['mass_drift']:.2e}")
    print(f"rho_min = {results['rho_min']:.6f}, p_min = {results['p_min']:.6f}")
    print(f"L1 errors: rho={results['rel_l1_rho']:.2e}, u={results['rel_l1_u']:.2e}, p={results['rel_l1_p']:.2e}")
    print(f"Wall time: {results['wall_time_s']:.2f}s")

    print(json.dumps({"verdict": verdict, "rel_p_star": results["rel_p_star"], "wall_time_s": results["wall_time_s"]}, indent=2))
    return results_doc


if __name__ == "__main__":
    main()
