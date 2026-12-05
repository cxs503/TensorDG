#!/usr/bin/env python3
"""Local reconstruction of the DG-OBLIQUE-SHOCK-2D outputs from fields.npz.

The cluster run (cj7612) saved the DG solution fields to fields.npz but the
fetched tarball was a stale snapshot missing results.json / verdict.json /
the figure.  This script re-runs the *exact* harness measurement logic
(benchmarks/oblique_shock.measure_oblique_shock) on the saved fields and
regenerates results.json, verdict.json and the comparison figure locally, so
every number is reproducible from the committed fields.npz.
"""
from __future__ import annotations

import importlib.util
import json
import math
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
    _exact_front_line,
    _interp,
    GATES,
    oblique_shock_for_wedge,
)

FIG_NAME = "oblique_shock_M2_theta15.png"
MISSION_ID = 30231
ROUND = 1


def measure_from_fields(density, pressure, velocity_x, velocity_y, xc, yc,
                        solution, x0=0.5, y0=0.5, margin_cells=4.0,
                        boundary_margin=0.12, n_rays=81):
    """Replicates benchmarks.oblique_shock.measure_oblique_shock on raw fields."""
    x_min = xc[0] - 0.5 * (xc[1] - xc[0]) + boundary_margin
    x_max = xc[-1] + 0.5 * (xc[1] - xc[0]) - boundary_margin
    y_min = yc[0] - 0.5 * (yc[1] - yc[0]) + boundary_margin
    y_max = yc[-1] + 0.5 * (yc[1] - yc[0]) - boundary_margin
    origin, n, t = _exact_front_line(solution, x0, y0, None)
    px, py = np.meshgrid(xc, yc, indexing="ij")
    s_field = (px - origin[0]) * n[0] + (py - origin[1]) * n[1]
    inside = ((px > x_min) & (px < x_max) & (py > y_min) & (py < y_max))
    rho_up, rho_down = solution.upstream.rho, solution.downstream.rho
    mid = 0.5 * (rho_up + rho_down)

    extent = max(x_max - x_min, y_max - y_min)
    offsets = np.linspace(-0.45 * extent, 0.45 * extent, n_rays)
    s_samples = np.linspace(-0.35 * extent, 0.35 * extent, 401)
    crossings = []
    for offset in offsets:
        ox = origin[0] + offset * t[0] + s_samples * n[0]
        oy = origin[1] + offset * t[1] + s_samples * n[1]
        keep = (ox > x_min) & (ox < x_max) & (oy > y_min) & (oy < y_max)
        if keep.sum() < 5:
            continue
        values = _interp(density, xc, yc, ox, oy)
        diff = values - mid
        for i in range(len(diff) - 1):
            if keep[i] and keep[i + 1] and diff[i] * diff[i + 1] < 0.0:
                frac = diff[i] / (diff[i] - diff[i + 1])
                s_star = s_samples[i] + frac * (s_samples[i + 1] - s_samples[i])
                crossings.append((origin[0] + offset * t[0] + s_star * n[0],
                                  origin[1] + offset * t[1] + s_star * n[1]))
                break
    beta_hat = beta_error = None
    if len(crossings) >= 5:
        points = np.array(crossings)
        centred = points - points.mean(axis=0)
        _, _, vt = np.linalg.svd(centred, full_matrices=False)
        direction = vt[0]
        if direction[0] < 0.0 or (abs(direction[0]) < 1e-9 and direction[1] < 0.0):
            direction = -direction
        beta_hat = math.degrees(math.atan2(direction[1], direction[0]))
        beta_error = abs(beta_hat - solution.beta_deg)

    h = xc[1] - xc[0]
    far = np.abs(s_field) > margin_cells * h
    down_mask = inside & far & (s_field > 0.0)
    up_mask = inside & far & (s_field < 0.0)
    rho2 = float(density[down_mask].mean()); rho1 = float(density[up_mask].mean())
    p2 = float(pressure[down_mask].mean()); p1 = float(pressure[up_mask].mean())
    u2 = float(velocity_x[down_mask].mean()); v2 = float(velocity_y[down_mask].mean())
    u1 = float(velocity_x[up_mask].mean()); v1 = float(velocity_y[up_mask].mean())
    theta_hat = abs(math.degrees(math.atan2(v2, u2)) - math.degrees(math.atan2(v1, u1)))

    exact = np.where(s_field > 0.0, rho_down, rho_up)
    window = inside & (np.abs(s_field) > 0.0)
    jump = abs(rho_down - rho_up)
    preserve = float(np.abs(density[window] - exact[window]).mean() / jump)

    return {
        "beta_hat_deg": beta_hat, "beta_error_deg": beta_error,
        "crossings": len(crossings),
        "rho_ratio_hat": rho2 / rho1,
        "rho_ratio_error": abs(rho2 / rho1 - solution.rho_ratio) / solution.rho_ratio,
        "p_ratio_hat": p2 / p1,
        "p_ratio_error": abs(p2 / p1 - solution.p_ratio) / solution.p_ratio,
        "theta_hat_deg": theta_hat,
        "theta_error_deg": abs(theta_hat - solution.theta_deg),
        "preserve_l1": preserve,
        "window_cells": int(window.sum()),
        "s_field": s_field,
        "fields": {"density": density, "pressure": pressure,
                   "velocity_x": velocity_x, "velocity_y": velocity_y},
    }


def make_comparison_figure(record, measured, solution, xc, yc, out_path):
    density = measured["fields"]["density"]
    pressure = measured["fields"]["pressure"]
    s_field = measured["s_field"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    image = axes[0].pcolormesh(density.T, cmap="viridis", shading="auto")
    axes[0].contour(s_field.T, levels=[0.0], colors="w", linewidths=1.2)
    axes[0].set_title(f"DG P{record['degree']} {record['ncells']}^2 density "
                      f"(white = exact RH front)")
    axes[0].set_xlabel("i (cell index)"); axes[0].set_ylabel("j (cell index)")
    fig.colorbar(image, ax=axes[0], label=r"$\rho$")
    n = solution.normal()
    origin = np.array([0.5, 0.5])
    s = np.linspace(-0.30, 0.30, 481)
    ox = origin[0] + s * n[0]; oy = origin[1] + s * n[1]
    rho_dg = _interp(density, xc, yc, ox, oy)
    p_dg = _interp(pressure, xc, yc, ox, oy)
    rho_exact = np.where(s > 0.0, solution.downstream.rho, solution.upstream.rho)
    p_exact = np.where(s > 0.0, solution.downstream.p, solution.upstream.p)
    axes[1].plot(s, rho_dg, "-", color="tab:blue", lw=2.0, label="DG density")
    axes[1].plot(s, rho_exact, "--", color="tab:blue", lw=1.4, label="exact RH density")
    axes[1].plot(s, p_dg, "-", color="tab:red", lw=2.0, label="DG pressure")
    axes[1].plot(s, p_exact, "--", color="tab:red", lw=1.4, label="exact RH pressure")
    axes[1].axvline(0.0, color="k", lw=0.8, alpha=0.5)
    axes[1].set_xlabel("distance along shock normal  s"); axes[1].set_ylabel("state")
    axes[1].set_title(f"normal profile:  beta_hat={record['beta_hat_deg']:.3f} deg "
                      f"(exact {record['beta_deg']:.3f})")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path, dpi=140); plt.close(fig)


def main() -> int:
    cfg = json.loads((HERE / "case.json").read_text())
    ref = cfg["ref"]
    d = np.load(HERE / "fields.npz")
    solution = oblique_shock_for_wedge(cfg["params"]["mach"],
                                        cfg["params"]["wedge_half_angle_deg"])
    measured = measure_from_fields(
        d["density"], d["pressure"], d["velocity_x"], d["velocity_y"],
        d["xc"], d["yc"], solution)

    p = cfg["params"]
    record = {
        "case": "wedge_M2_theta15", "description": cfg["title"],
        "mach": p["mach"], "beta_deg": solution.beta_deg,
        "theta_deg": solution.theta_deg,
        "rho_ratio_exact": solution.rho_ratio, "p_ratio_exact": solution.p_ratio,
        "rh_residual": solution.diagnostics["rh_residual"],
        "theta_from_vectors_deg": solution.diagnostics["theta_from_vectors"],
        "ncells": p["ncells"], "degree": p["degree"], "final_time": p["final_time"],
        "cfl": p["cfl"], "limiter": "tvb", "tvb_constant": 100.0,
        "expect_preservation_fail": False,
    }
    record.update({k: v for k, v in measured.items()
                   if k not in ("fields", "s_field")})

    got = {"beta_deg": record["beta_hat_deg"], "rho_ratio": record["rho_ratio_hat"],
           "p_ratio": record["p_ratio_hat"], "theta_deg": record["theta_hat_deg"],
           "deviation_l1": record["preserve_l1"]}
    refq = {"beta_deg": ref["beta_deg"], "rho_ratio": ref["rho_ratio"],
            "p_ratio": ref["p_ratio"], "theta_deg": 15.0,
            "deviation_l1": ref["deviation_l1"]}

    def relerr(g, r):
        if r is None or g is None:
            return None
        return abs(g - r) / abs(r) if r != 0 else (0.0 if g == 0 else float("inf"))

    rel_error = {"beta_deg": relerr(got["beta_deg"], refq["beta_deg"]),
                 "rho_ratio": relerr(got["rho_ratio"], refq["rho_ratio"]),
                 "p_ratio": relerr(got["p_ratio"], refq["p_ratio"]),
                 "theta_deg": relerr(got["theta_deg"], refq["theta_deg"]),
                 "deviation_l1": None}
    gates = {
        "beta": record["beta_error_deg"] is not None
        and record["beta_error_deg"] <= GATES["beta_error_deg_max"],
        "rho_ratio": record["rho_ratio_error"] <= GATES["rho_ratio_error_max"],
        "p_ratio": record["p_ratio_error"] <= GATES["p_ratio_error_max"],
        "theta": record["theta_error_deg"] <= GATES["theta_error_deg_max"],
        "preserve_l1": record["preserve_l1"] <= GATES["preserve_l1_max"],
    }
    verdict = "PASS" if all(gates.values()) else "FAIL"

    make_comparison_figure(record, measured, solution, d["xc"], d["yc"],
                           HERE / FIG_NAME)
    results = dict(record); results["figure"] = FIG_NAME
    (HERE / "results.json").write_text(json.dumps(results, indent=2))
    verdict_payload = {
        "mission_id": MISSION_ID, "round": ROUND, "verdict": verdict,
        "ref": refq, "got": got, "rel_error": rel_error, "gates": gates,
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
    print(json.dumps({"verdict": verdict, "gates": gates, "got": got,
                      "rel_error": rel_error}, indent=2))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
