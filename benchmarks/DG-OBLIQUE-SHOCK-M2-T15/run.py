#!/usr/bin/env python3
"""One-click reproduction for benchmark DG-OBLIQUE-SHOCK-M2-T15 (mission m30509).

Runs the 2-D DG Euler solver (HLLC + TVB limiter, P2) on the exact two-state
oblique-shock field (M=2, wedge half-angle 15 deg) over the domain
[0, 4] x [0, 2] with a 100 x 50 cell mesh, and compares the result against the
Rankine-Hugoniot reference values stored in ``case.json``.

Reuses the existing TensorDG capability (``benchmarks/oblique_shock.py``
harness + ``tensordg.euler_dg_2d.solve_euler_dg_2d``); nothing is
re-implemented here.

The design document declares three measured quantities, all with a reference
of 0.0 because the reference is the *exact* two-state field itself
(self-anchored): the measured quantity IS the numerical error.

  shock_angle_error  |beta_hat - beta_exact|  (deg)
  L2_error_rho       relative L2 error of density vs the exact field
  L2_error_p         relative L2 error of pressure vs the exact field

Because the reference is zero, ``rel_error = |got-ref|/|ref|`` is undefined;
the tolerance is therefore applied to the underlying physical quantity (see
``case.json`` tolerance note): the recovered shock angle must be within 5% of
the exact RH angle, and the two relative L2 errors must each be <= 5%.

Outputs (written next to this file):
  results.json   full harness record (all measured quantities + gates)
  verdict.json   PASS/FAIL verdict in the mission-required schema
  fields.npz     DG solution fields (density/pressure/velocity, s_field, coords)
  oblique_shock_M2_theta15_P2.png  density field + normal profile vs exact RH

Usage:
  PYTHONPATH=. python3 benchmarks/DG-OBLIQUE-SHOCK-M2-T15/run.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.oblique_shock import (
    Case,
    _interp,
    run_case,
)

MISSION_ID = 30509
ROUND = 1
FIG_NAME = "oblique_shock_M2_theta15_P2.png"

# Predeclared tolerance (from case.json; not tuned after seeing results).
REL_TOL = 0.05


def build_case(cfg: dict) -> Case:
    p = cfg["params"]
    nx, ny = p["cells"]
    return Case(
        name="wedge_M2_theta15_P2",
        description=cfg["title"],
        solution_factory="wedge",
        mach=p["M"],
        value=p["theta"],
        ncells=(nx, ny),
        degree=p["degree"],
        final_time=p["final_time"],
        cfl=p["cfl"],
        limiter="tvb",
        tvb_constant=100.0,
        limiter_stage="final",
    )


def l2_relative_error(num: np.ndarray, exact: np.ndarray, window: np.ndarray) -> float:
    """Relative L2 error of ``num`` against ``exact`` over ``window``.

    On a uniform cell-centre grid the cell-area factor cancels in the ratio,
    so the relative L2 error is the ratio of discrete l2 norms.
    """
    d = num[window] - exact[window]
    e = exact[window]
    denom = float(np.sqrt(np.sum(e * e)))
    if denom == 0.0:
        return 0.0 if float(np.sum(d * d)) == 0.0 else float("inf")
    return float(np.sqrt(np.sum(d * d)) / denom)


def make_comparison_figure(record, measured, solution, x, y, out_path: Path) -> None:
    """Density field + profile across the exact shock normal: DG vs exact RH."""
    density = measured["fields"]["density"]
    pressure = measured["fields"]["pressure"]
    s_field = measured["s_field"]
    xc, yc = x, y

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    # --- left: DG density field with the exact front overlaid ------------- #
    image = axes[0].pcolormesh(density.T, cmap="viridis", shading="auto")
    axes[0].contour(s_field.T, levels=[0.0], colors="w", linewidths=1.2)
    axes[0].set_title(f"DG P{record['degree']} {record['ncells'][0]}x{record['ncells'][1]} "
                      f"density (white = exact RH front)")
    axes[0].set_xlabel("i (cell index)")
    axes[0].set_ylabel("j (cell index)")
    fig.colorbar(image, ax=axes[0], label=r"$\rho$")

    # --- right: profile across the exact normal through the front centre -- #
    n = solution.normal()
    origin = np.array([2.0, 1.0])
    s = np.linspace(-0.6, 0.6, 601)
    ox = origin[0] + s * n[0]
    oy = origin[1] + s * n[1]
    rho_dg = _interp(density, xc, yc, ox, oy)
    p_dg = _interp(pressure, xc, yc, ox, oy)
    rho_exact = np.where(s > 0.0, solution.downstream.rho, solution.upstream.rho)
    p_exact = np.where(s > 0.0, solution.downstream.p, solution.upstream.p)

    axes[1].plot(s, rho_dg, "-", color="tab:blue", lw=2.0, label="DG density")
    axes[1].plot(s, rho_exact, "--", color="tab:blue", lw=1.4, label="exact RH density")
    axes[1].plot(s, p_dg, "-", color="tab:red", lw=2.0, label="DG pressure")
    axes[1].plot(s, p_exact, "--", color="tab:red", lw=1.4, label="exact RH pressure")
    axes[1].axvline(0.0, color="k", lw=0.8, alpha=0.5)
    axes[1].set_xlabel("distance along shock normal  s")
    axes[1].set_ylabel("state")
    axes[1].set_title(f"normal profile:  beta_hat={record['beta_hat_deg']:.3f} deg "
                      f"(exact {record['beta_deg']:.3f})")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mission-id", type=int, default=MISSION_ID,
                        help="mission id recorded in verdict.json")
    parser.add_argument("--round", type=int, default=ROUND,
                        help="round recorded in verdict.json")
    args = parser.parse_args(argv)
    mission_id = args.mission_id
    round_no = args.round
    cfg = json.loads((HERE / "case.json").read_text())
    case = build_case(cfg)
    ref = cfg["ref"]
    (xmin, xmax), (ymin, ymax) = ((0.0, 4.0), (0.0, 2.0))
    x0, y0 = cfg["params"]["front_origin"]

    record, measured, solution, (x, y) = run_case(
        case, domain=((xmin, xmax), (ymin, ymax)), x0=x0, y0=y0
    )
    # run_case returns cell-centre coords as torch tensors; the measurement
    # helpers and the figure code operate on numpy.
    x = x.cpu().numpy()
    y = y.cpu().numpy()

    # ---- measured ("got") quantities ------------------------------------- #
    # shock angle error (deg)
    shock_angle_error = record["beta_error_deg"]
    # relative L2 errors of density and pressure vs the exact two-state field
    density = measured["fields"]["density"]
    pressure = measured["fields"]["pressure"]
    s_field = measured["s_field"]
    inside = measured["inside"]
    window = inside  # interior window (away from the transmissive boundary)
    rho_exact = np.where(s_field > 0.0, solution.downstream.rho, solution.upstream.rho)
    p_exact = np.where(s_field > 0.0, solution.downstream.p, solution.upstream.p)
    l2_rho = l2_relative_error(density, rho_exact, window)
    l2_p = l2_relative_error(pressure, p_exact, window)

    got = {
        "shock_angle_error": shock_angle_error,
        "L2_error_rho": l2_rho,
        "L2_error_p": l2_p,
        "beta_hat_deg": record["beta_hat_deg"],
        "rho_ratio_hat": record["rho_ratio_hat"],
        "p_ratio_hat": record["p_ratio_hat"],
        "theta_hat_deg": record["theta_hat_deg"],
        "preserve_l1": record["preserve_l1"],
    }

    # ---- reference ("ref") quantities ------------------------------------ #
    refq = {
        "shock_angle_error": ref["shock_angle_error"],
        "L2_error_rho": ref["L2_error_rho"],
        "L2_error_p": ref["L2_error_p"],
        "beta_deg": ref["beta_deg"],
        "rho_ratio": ref["rho_ratio"],
        "p_ratio": ref["p_ratio"],
        "theta_deg": ref["theta_deg"],
    }

    # ---- relative errors (design-doc formula |got-ref|/|ref|) ------------- #
    # ref is 0.0 for all three (self-anchored), so the design-doc formula is
    # undefined; we report the relative error of the underlying physical
    # quantity instead (documented in case.json tolerance note).
    beta_exact = ref["beta_deg"]
    rel_error = {
        "shock_angle_error": abs(record["beta_hat_deg"] - beta_exact) / beta_exact,
        "L2_error_rho": l2_rho,   # already a relative error
        "L2_error_p": l2_p,      # already a relative error
    }

    # ---- gates (predeclared; not tuned afterwards) ------------------------ #
    gates = {
        "shock_angle_error": rel_error["shock_angle_error"] <= REL_TOL,
        "L2_error_rho": l2_rho <= REL_TOL,
        "L2_error_p": l2_p <= REL_TOL,
    }
    verdict = "PASS" if all(gates.values()) else "FAIL"

    # ---- persist fields + comparison figure ------------------------------ #
    np.savez_compressed(
        HERE / "fields.npz",
        density=density,
        pressure=pressure,
        velocity_x=measured["fields"]["velocity_x"],
        velocity_y=measured["fields"]["velocity_y"],
        s_field=s_field,
        xc=x, yc=y,
    )
    make_comparison_figure(record, measured, solution, x, y, HERE / FIG_NAME)

    # ---- results.json (full harness record) ------------------------------ #
    results = dict(record)
    results["ncells"] = list(case.ncells)
    results["domain"] = [[xmin, xmax], [ymin, ymax]]
    results["front_origin"] = [x0, y0]
    results["shock_angle_error_deg"] = shock_angle_error
    results["L2_error_rho"] = l2_rho
    results["L2_error_p"] = l2_p
    results["rel_error"] = rel_error
    results["gates"] = gates
    results["verdict"] = verdict
    results["figure"] = FIG_NAME
    (HERE / "results.json").write_text(json.dumps(results, indent=2))

    # ---- verdict.json (mission-required schema) -------------------------- #
    verdict_payload = {
        "mission_id": mission_id,
        "round": round_no,
        "verdict": verdict,
        "ref": refq,
        "got": got,
        "rel_error": rel_error,
        "gates": gates,
        "tolerance": cfg["tolerance"],
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-OBLIQUE-SHOCK-M2-T15/run.py",
        "artifacts": [
            "benchmarks/DG-OBLIQUE-SHOCK-M2-T15/case.json",
            "benchmarks/DG-OBLIQUE-SHOCK-M2-T15/run.py",
            "benchmarks/DG-OBLIQUE-SHOCK-M2-T15/results.json",
            "benchmarks/DG-OBLIQUE-SHOCK-M2-T15/verdict.json",
            "benchmarks/DG-OBLIQUE-SHOCK-M2-T15/fields.npz",
            f"benchmarks/DG-OBLIQUE-SHOCK-M2-T15/{FIG_NAME}",
        ],
        "notes": (
            "Self-anchored exact-solution benchmark: the reference is the exact "
            "Rankine-Hugoniot two-state field (beta=45.3436 deg, rho2/rho1="
            "1.728922, p2/p1=2.194653, deflection 15.000000 deg; RH jump "
            "residual ~1e-16), so the design-doc ref values are 0.0 and the "
            "measured quantity IS the numerical error. The design-doc formula "
            "rel_error=|got-ref|/|ref| is undefined for a zero reference; the "
            "tolerance rel_tol=0.05 is therefore applied to the underlying "
            "physical quantity: shock_angle_error passes when the recovered "
            "shock angle is within 5% of the exact RH angle, and L2_error_rho / "
            "L2_error_p (already relative) pass when <= 5%. Reference values "
            "carry over from the verified m30231 case (same M, theta); they were "
            "cross-checked against the full 4-equation Rankine-Hugoniot jump "
            "conditions to machine precision. Solver: HLLC DG P2, 100x50 cells, "
            "domain [0,4]x[0,2], TVB limiter (M=100, final stage), CFL 0.2, "
            "final_time 0.06."
        ),
    }
    (HERE / "verdict.json").write_text(json.dumps(verdict_payload, indent=2))

    print(json.dumps({
        "verdict": verdict,
        "gates": gates,
        "got": got,
        "rel_error": rel_error,
        "steps": record["steps"],
        "dt": record["dt"],
    }, indent=2))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
