#!/usr/bin/env python3
"""One-command reproduction for the Hard H6 Step5 wave audit."""
from __future__ import annotations

import argparse
import json
import math
import platform
import re
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import torch

from dirichlet_dg_wave import exact_wave, reconstruct, solve_dirichlet_wave_irk4, wave_metrics


def _parse_baseline(path: Path) -> dict:
    if not path.exists():
        return {"available": False}
    text = path.read_text()
    match = re.search(r"relative L2 error \(pressure\) @ t=([0-9.eE+-]+): ([0-9.eE+-]+)", text)
    if not match:
        return {"available": True, "parsed": False, "raw": text[-1000:]}
    return {"available": True, "parsed": True, "t_check": float(match.group(1)),
            "relative_l2": float(match.group(2)), "raw": text[-1000:]}


def _fields(result, t: float, nq: int = 80):
    coeff = result.snapshots[t]
    xq, yq, numerical, weights = reconstruct(coeff, result.x, result.y, result.degree, nq=nq)
    xq = np.broadcast_to(xq, numerical.shape)
    yq = np.broadcast_to(yq, numerical.shape)
    reference = exact_wave(xq, yq, t)
    return xq, yq, numerical, reference, weights


def _raster(xq, yq, field):
    ix = np.linspace(0, field.shape[2] - 1, 9).astype(int)
    iy = np.linspace(0, field.shape[3] - 1, 9).astype(int)
    xp = xq[0, 0, ix, 0]
    yp = yq[0, 0, 0, iy]
    data = field[:, :, ix[:, None], iy[None, :]].mean(axis=(0, 1))
    return xp, yp, data


def _figures(result, rows, outdir: Path):
    tzero = 1.0 / (2.0 * math.sqrt(2.0))
    tmin = 1.0 / math.sqrt(2.0)
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 7.2), constrained_layout=True)
    for row, t in enumerate((tzero, tmin)):
        xq, yq, numerical, reference, _ = _fields(result, t)
        xp, yp, num = _raster(xq, yq, numerical)
        _, _, ref = _raster(xq, yq, reference)
        for col, (data, title) in enumerate(((num, "numerical"), (ref, "exact"), (num - ref, "numerical - exact"))):
            ax = axes[row, col]
            im = ax.pcolormesh(xp, yp, data, shading="auto", cmap="viridis")
            ax.set_aspect("equal")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_title(f"t={t:.6f}: {title}")
            fig.colorbar(im, ax=ax, shrink=0.82)
    fig.suptitle("DG-WAVE-2D-EXACT, 32x32 P2, Dirichlet SIPG + implicit RK4")
    fig.savefig(outdir / "wave_field_comparison.png", dpi=180)
    plt.close(fig)

    ns = np.array([r["nx"] for r in rows])
    rel_min = np.array([r["t_min"]["relative_l2"] for r in rows])
    zero_norm = np.array([r["t_zero"]["initial_normalized_l2"] for r in rows])
    fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    ax.loglog(ns, rel_min, "o-", label="relative L2 at first minimum")
    ax.loglog(ns, zero_norm, "s--", label="L2 / initial norm at first zero")
    for n, e in zip(ns, rel_min):
        ax.annotate(f"{e:.3e}", (n, e), textcoords="offset points", xytext=(5, 5))
    ax.set_xlabel("cells per axis")
    ax.set_ylabel("error norm")
    ax.set_title("Wave convergence (P2)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.savefig(outdir / "wave_convergence.png", dpi=180)
    plt.close(fig)

    # Use the stored target-row metrics so the plotted numbers have a single
    # JSON source of truth.
    metrics = rows[-1]["time_metrics"]
    times = np.array([m["t"] for m in metrics])
    vals = np.array([m["initial_normalized_l2"] for m in metrics])
    fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    ax.plot(times, vals, "o-")
    for t, e in zip(times, vals):
        ax.annotate(f"{e:.3e}", (t, e), textcoords="offset points", xytext=(5, 5))
    ax.set_xlabel("time")
    ax.set_ylabel("L2 error / initial L2 norm")
    ax.set_title("32x32 P2 error at audit times")
    ax.grid(True, alpha=0.3)
    fig.savefig(outdir / "wave_error_time.png", dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/agentbench/DG-WAVE-2D-EXACT/step5/results.json")
    parser.add_argument("--figure-dir", default="artifacts/agentbench/DG-WAVE-2D-EXACT/step5")
    args = parser.parse_args()
    outpath = Path(args.output)
    outdir = Path(args.figure_dir)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)
    tzero = 1.0 / (2.0 * math.sqrt(2.0))
    tmin = 1.0 / math.sqrt(2.0)
    predeclared = {
        "decision": "Can the 32x32 P2 Dirichlet DG wave solve meet the prescribed relative L2 <= 0.02 at t=1/(2 sqrt(2))?",
        "primary_metric": "relative_l2 at t=1/(2 sqrt(2))",
        "threshold": 0.02,
        "target_configuration": {"nx": 32, "ny": 32, "degree": 2, "time_integrator": "two-stage Gauss-Legendre implicit RK4", "penalty": 2.0},
        "convergence_requirement": "at least two resolutions and monotone error decrease",
        "stopping_rule": "stop after 8/16/32 ladder if the meaningful first-minimum metric passes and errors decrease monotonically",
        "metric_caveat": "At t=1/(2 sqrt(2)), cos(sqrt(2) pi t)=0, so the exact field and its L2 norm vanish; relative L2 is undefined. The literal criterion is therefore reported BLOCKED, while the first actual minimum t=1/sqrt(2) is evaluated separately.",
    }
    rows = []
    target_result = None
    started = time.time()
    for n in (8, 16, 32):
        t0 = time.time()
        result = solve_dirichlet_wave_irk4(
            nx=n, ny=n, degree=2, final_time=1.0,
            snapshot_times=(tzero, tmin, 1.0), steps_per_unit=400, penalty=2.0,
        )
        zero = wave_metrics(result, tzero)
        minimum = wave_metrics(result, tmin)
        final = wave_metrics(result, 1.0)
        row = {
            "nx": n, "ny": n, "degree": 2, "penalty": 2.0,
            "time_integrator": "two-stage Gauss-Legendre implicit RK4",
            "steps_per_unit": 400, "n_steps": result.n_steps, "dt_last": result.dt_last,
            "t_zero": {"t": tzero, **zero},
            "t_min": {"t": tmin, **minimum},
            "t_final": {"t": 1.0, **final},
            "time_metrics": [
                {"t": tzero, **zero}, {"t": tmin, **minimum}, {"t": 1.0, **final},
            ],
            "elapsed_seconds": time.time() - t0,
        }
        rows.append(row)
        if n == 32:
            target_result = result
        print(f"n={n}: zero(initial-normalized)={zero['initial_normalized_l2']:.6e}, "
              f"min(relative)={minimum['relative_l2']:.6e}, energyDrift={minimum['energy_relative_drift']:.3e}")

    orders_min = []
    orders_zero = []
    for coarse, fine in zip(rows[:-1], rows[1:]):
        ratio = fine["nx"] / coarse["nx"]
        orders_min.append(math.log(coarse["t_min"]["relative_l2"] / fine["t_min"]["relative_l2"], ratio))
        orders_zero.append(math.log(coarse["t_zero"]["initial_normalized_l2"] / fine["t_zero"]["initial_normalized_l2"], ratio))
    monotone_min = bool(all(b["t_min"]["relative_l2"] < a["t_min"]["relative_l2"] for a, b in zip(rows[:-1], rows[1:])))
    monotone_zero = bool(all(b["t_zero"]["initial_normalized_l2"] < a["t_zero"]["initial_normalized_l2"] for a, b in zip(rows[:-1], rows[1:])))
    target = rows[-1]
    minimum_passed = bool(target["t_min"]["relative_l2"] <= predeclared["threshold"])
    literal_evaluable = target["t_zero"]["reference_l2"] > 1e-12
    results = {
        "case": "DG-WAVE-2D-EXACT",
        "mission_id": 33598,
        "model": "StepFun step-5",
        "status": "BLOCKED" if not literal_evaluable else ("PASS" if minimum_passed else "FAIL"),
        "predeclared": predeclared,
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "torch": torch.__version__, "platform": platform.platform(),
        },
        "reference_audit": {
            "formula": "u=sin(pi*x)sin(pi*y)cos(sqrt(2)*pi*t)",
            "eigenvalue": -2.0 * math.pi**2,
            "angular_frequency": math.sqrt(2.0) * math.pi,
            "center_values": {
                "t=0": 1.0,
                "t=1/(2*sqrt(2))": math.cos(math.pi / 2.0),
                "t=1/sqrt(2)": math.cos(math.pi),
            },
            "relative_l2_defined_at_t_zero": False,
        },
        "baseline_committed_solver": _parse_baseline(outdir / "baseline_wave.log"),
        "ladder": rows,
        "observed_orders": {"first_minimum_relative_l2": orders_min, "first_zero_initial_normalized": orders_zero},
        "monotone": {"first_minimum": monotone_min, "first_zero_initial_normalized": monotone_zero},
        "target": target,
        "literal_criterion_evaluable": literal_evaluable,
        "first_actual_minimum_passed": minimum_passed,
        "elapsed_seconds": time.time() - started,
        "raw_artifacts": {
            "results_json": str(outpath),
            "snapshots_npz": str(outdir / "wave_32x32_p2.npz"),
            "baseline_log": str(outdir / "baseline_wave.log"),
        },
    }
    np.savez_compressed(
        outdir / "wave_32x32_p2.npz",
        **{f"coeff_t_{t:.16g}": c for t, c in target_result.snapshots.items()},
        x=target_result.x, y=target_result.y, degree=target_result.degree,
        nx=target_result.nx, ny=target_result.ny,
    )
    _figures(target_result, rows, outdir)
    outpath.write_text(json.dumps(results, indent=2))
    print(f"literal_criterion_evaluable={literal_evaluable}; first_actual_minimum_passed={minimum_passed}")
    print(f"orders minimum={orders_min}; zero(initial-normalized)={orders_zero}")
    print(f"Wrote {outpath}")
    return 0 if monotone_min and monotone_zero and minimum_passed else 1


if __name__ == "__main__":
    sys.exit(main())
