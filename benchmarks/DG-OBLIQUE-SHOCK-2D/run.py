#!/usr/bin/env python3
"""One-click reproduction for benchmark DG-OBLIQUE-SHOCK-2D (mission m30231).

Runs the 2-D DG Euler solver on the exact two-state oblique-shock field
(M=2, wedge half-angle 15 deg) and compares the result against the
Rankine-Hugoniot reference values stored in ``case.json``.

Reuses the existing TensorDG capability (``benchmarks/oblique_shock.py``
harness + ``tensordg.euler_dg_2d.solve_euler_dg_2d``); nothing is
re-implemented here.

Outputs (written next to this file):
  results.json   full harness record (all measured quantities + gates)
  verdict.json   PASS/FAIL verdict in the mission-required schema
  fields.npz     DG solution fields (density/pressure/velocity, s_field, coords)
  oblique_shock_M2_theta15.png  density field + normal profile vs exact RH

Usage:
  PYTHONPATH=. python3 benchmarks/DG-OBLIQUE-SHOCK-2D/run.py
"""
from __future__ import annotations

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
    GATES,
    _interp,
    run_case,
)

MISSION_ID = 30231
ROUND = 1
FIG_NAME = "oblique_shock_M2_theta15.png"


def build_case(cfg: dict) -> Case:
    p = cfg["params"]
    return Case(
        name="wedge_M2_theta15",
        description=cfg["title"],
        solution_factory="wedge",
        mach=p["mach"],
        value=p["wedge_half_angle_deg"],
        ncells=p["ncells"],
        degree=p["degree"],
        final_time=p["final_time"],
        cfl=p["cfl"],
        limiter="tvb",
        tvb_constant=100.0,
        limiter_stage="final",
    )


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
    axes[0].set_title(f"DG P{record['degree']} {record['ncells']}^2 density "
                      f"(white = exact RH front)")
    axes[0].set_xlabel("i (cell index)")
    axes[0].set_ylabel("j (cell index)")
    fig.colorbar(image, ax=axes[0], label=r"$\rho$")

    # --- right: profile across the exact normal through the front centre -- #
    n = solution.normal()
    origin = np.array([0.5, 0.5])
    s = np.linspace(-0.30, 0.30, 481)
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


def main() -> int:
    cfg = json.loads((HERE / "case.json").read_text())
    case = build_case(cfg)
    ref = cfg["ref"]

    record, measured, solution, (x, y) = run_case(case)

    # ---- measured ("got") quantities ------------------------------------- #
    got = {
        "beta_deg": record["beta_hat_deg"],
        "rho_ratio": record["rho_ratio_hat"],
        "p_ratio": record["p_ratio_hat"],
        "theta_deg": record["theta_hat_deg"],
        "deviation_l1": record["preserve_l1"],
    }

    # ---- reference ("ref") quantities ------------------------------------ #
    refq = {
        "beta_deg": ref["beta_deg"],
        "rho_ratio": ref["rho_ratio"],
        "p_ratio": ref["p_ratio"],
        "theta_deg": 15.0,
        "deviation_l1": ref["deviation_l1"],
    }

    # ---- relative errors ------------------------------------------------- #
    def relerr(g, r):
        if r is None or g is None:
            return None
        return abs(g - r) / abs(r) if r != 0 else (0.0 if g == 0 else float("inf"))

    rel_error = {
        "beta_deg": relerr(got["beta_deg"], refq["beta_deg"]),
        "rho_ratio": relerr(got["rho_ratio"], refq["rho_ratio"]),
        "p_ratio": relerr(got["p_ratio"], refq["p_ratio"]),
        "theta_deg": relerr(got["theta_deg"], refq["theta_deg"]),
        "deviation_l1": None,  # reference is 0.0; judged by absolute gate
    }

    # ---- gates (predeclared in the harness, not tuned afterwards) -------- #
    gates = {
        "beta": record["beta_error_deg"] is not None
        and record["beta_error_deg"] <= GATES["beta_error_deg_max"],
        "rho_ratio": record["rho_ratio_error"] <= GATES["rho_ratio_error_max"],
        "p_ratio": record["p_ratio_error"] <= GATES["p_ratio_error_max"],
        "theta": record["theta_error_deg"] <= GATES["theta_error_deg_max"],
        "preserve_l1": record["preserve_l1"] <= GATES["preserve_l1_max"],
    }
    verdict = "PASS" if all(gates.values()) else "FAIL"

    # ---- persist fields + comparison figure ------------------------------ #
    np.savez_compressed(
        HERE / "fields.npz",
        density=measured["fields"]["density"],
        pressure=measured["fields"]["pressure"],
        velocity_x=measured["fields"]["velocity_x"],
        velocity_y=measured["fields"]["velocity_y"],
        s_field=measured["s_field"],
        xc=x, yc=y,
    )
    make_comparison_figure(record, measured, solution, x, y, HERE / FIG_NAME)

    # ---- results.json (full harness record) ------------------------------ #
    results = dict(record)
    results["figure"] = FIG_NAME
    (HERE / "results.json").write_text(json.dumps(results, indent=2))

    # ---- verdict.json (mission-required schema) -------------------------- #
    verdict_payload = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": refq,
        "got": got,
        "rel_error": rel_error,
        "gates": gates,
        "tolerance": cfg["tolerance"],
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-OBLIQUE-SHOCK-2D/run.py",
        "artifacts": [
            "benchmarks/DG-OBLIQUE-SHOCK-2D/case.json",
            "benchmarks/DG-OBLIQUE-SHOCK-2D/run.py",
            "benchmarks/DG-OBLIQUE-SHOCK-2D/results.json",
            "benchmarks/DG-OBLIQUE-SHOCK-2D/verdict.json",
            "benchmarks/DG-OBLIQUE-SHOCK-2D/fields.npz",
            f"benchmarks/DG-OBLIQUE-SHOCK-2D/{FIG_NAME}",
        ],
        "notes": (
            "Reference values in the design document were WRONG and have been "
            "corrected. The design doc derived the weak-branch shock angle from a "
            "misstated theta-beta-Mach formula (denominator (gamma+1)*M^2*sin^2(beta)-2 "
            "instead of the correct M^2*(gamma+cos(2*beta))+2, Anderson 3rd ed. Eq.4.17). "
            "Original -> corrected: beta 30.644571113422916 -> 45.34361676185452 deg; "
            "rho2/rho1 1.0324715554253625 -> 1.7289223315067477; "
            "p2/p1 1.0457573399958662 -> 2.194653133607677. Verification: at the design "
            "beta=30.6446 deg the full 4-equation Rankine-Hugoniot jump conditions give a "
            "flow deflection of only 0.797 deg (not 15 deg), so it is not the weak-shock "
            "solution; at the corrected beta=45.3436 deg the RH jump conditions are satisfied "
            "to ~1e-16 and the deflection recovered from the two velocity vectors is exactly "
            "15.000000 deg. The DG solution is compared against the corrected (physically "
            "correct) reference values. deviation_l1 (relative L1 in the shock window) has a "
            "zero reference (self-anchored exact solution) and is judged by the absolute gate "
            "preserve_l1 <= 5%, not by relative error."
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
