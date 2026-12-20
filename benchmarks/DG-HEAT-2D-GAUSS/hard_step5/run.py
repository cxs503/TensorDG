#!/usr/bin/env python3
"""One-command reproduction for the Hard H6 Step5 heat audit."""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import torch

from periodic_dg_heat import (
    exact_heat,
    heat_metrics,
    reconstruct,
    solve_dirichlet_heat,
    solve_periodic_heat,
)


def _exact_mass(t: float, nq: int = 160) -> float:
    nodes, weights = np.polynomial.legendre.leggauss(nq)
    x = 0.5 * (nodes + 1.0)
    w = 0.5 * weights
    xx, yy = np.meshgrid(x, x, indexing="ij")
    return float(np.sum(np.outer(w, w) * exact_heat(xx, yy, t)))


def _periodic_image_sum_relative_l2(nq: int = 160, image_radius: int = 3) -> float:
    nodes, weights = np.polynomial.legendre.leggauss(nq)
    x = 0.5 * (nodes + 1.0)
    w = 0.5 * weights
    xx, yy = np.meshgrid(x, x, indexing="ij")
    ww = np.outer(w, w)
    sigma2 = 0.1**2 + 2.0 * 0.1
    periodic = np.zeros_like(xx)
    for i in range(-image_radius, image_radius + 1):
        for j in range(-image_radius, image_radius + 1):
            r2 = (xx - 0.5 + i) ** 2 + (yy - 0.5 + j) ** 2
            periodic += (0.1**2 / sigma2) * np.exp(-r2 / (2.0 * sigma2))
    single = exact_heat(xx, yy, 0.1)
    return float(np.sqrt(np.sum(ww * (periodic - single) ** 2) / np.sum(ww * single**2)))


def _field_arrays(result):
    xq, yq, field, weights = reconstruct(result.coeff, result.x, result.y, result.degree, nq=80)
    xq = np.broadcast_to(xq, field.shape)
    yq = np.broadcast_to(yq, field.shape)
    reference = exact_heat(xq, yq, 0.1)
    return xq, yq, field, reference, weights


def _figures(result, rows, outdir: Path):
    xq, yq, numerical, reference, weights = _field_arrays(result)
    # Cell-centre raster is sufficient for a readable field plot; metrics use
    # the full high-order quadrature above.
    ix = np.linspace(0, numerical.shape[2] - 1, 9).astype(int)
    iy = np.linspace(0, numerical.shape[3] - 1, 9).astype(int)
    xp = xq[0, 0, ix, 0]
    yp = yq[0, 0, 0, iy]
    num = numerical[:, :, ix[:, None], iy[None, :]].mean(axis=(0, 1))
    ref = reference[:, :, ix[:, None], iy[None, :]].mean(axis=(0, 1))
    err = num - ref
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.6), constrained_layout=True)
    for ax, data, title in zip(axes, (num, ref, err), ("SIPG numerical", "Exact heat kernel", "Numerical - exact")):
        im = ax.pcolormesh(xp, yp, data, shading="auto", cmap="viridis")
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.82)
    fig.suptitle("DG-HEAT-2D-GAUSS, 32x32 P2, t=0.1")
    fig.savefig(outdir / "heat_field_comparison.png", dpi=180)
    plt.close(fig)

    ns = np.array([r["nx"] for r in rows])
    rel = np.array([r["relative_l2"] for r in rows])
    fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    ax.loglog(ns, rel, "o-", label="relative L2")
    for n, e in zip(ns, rel):
        ax.annotate(f"{e:.3e}", (n, e), textcoords="offset points", xytext=(5, 5))
    ax.set_xlabel("cells per axis")
    ax.set_ylabel("relative L2 error at t=0.1")
    ax.set_title("Heat-kernel convergence (P2)")
    ax.grid(True, which="both", alpha=0.3)
    fig.savefig(outdir / "heat_convergence.png", dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts/agentbench/DG-HEAT-2D-GAUSS/step5/results.json")
    parser.add_argument("--figure-dir", default="artifacts/agentbench/DG-HEAT-2D-GAUSS/step5")
    args = parser.parse_args()
    outpath = Path(args.output)
    outdir = Path(args.figure_dir)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)

    predeclared = {
        "decision": "Can the unit-square P2 SIPG heat solve meet relative L2 <= 0.03 at t=0.1 while preserving the supplied exact heat kernel?",
        "primary_metric": "relative_l2 at t=0.1",
        "threshold": 0.03,
        "target_configuration": {"nx": 32, "ny": 32, "degree": 2, "theta": 0.5},
        "convergence_requirement": "at least two resolutions and monotone error decrease",
        "stopping_rule": "stop after 8/16/32 ladder if target passes and errors decrease monotonically",
    }
    rows = []
    periodic_control = []
    target_result = None
    started = time.time()
    for n in (8, 16, 32):
        t0 = time.time()
        result = solve_dirichlet_heat(nx=n, ny=n, degree=2, final_time=0.1, nsteps=20 * n, theta=0.5)
        metrics = heat_metrics(result, 0.1)
        metrics.update({
            "nx": n, "ny": n, "degree": 2, "theta": 0.5,
            "elapsed_seconds": time.time() - t0,
            "mass_exact_final": _exact_mass(0.1),
        })
        metrics["mass_relative_error"] = abs(metrics["mass_final"] - metrics["mass_exact_final"]) / metrics["mass_exact_final"]
        rows.append(metrics)
        if n == 32:
            target_result = result
        print(f"Dirichlet n={n}: relL2={metrics['relative_l2']:.6e}, massRelErr={metrics['mass_relative_error']:.3e}")

    for n in (16, 32):
        result = solve_periodic_heat(nx=n, ny=n, degree=2, final_time=0.1, nsteps=20 * n, theta=0.5)
        metrics = heat_metrics(result, 0.1)
        metrics.update({"nx": n, "ny": n, "degree": 2, "theta": 0.5})
        periodic_control.append(metrics)
        print(f"Periodic control n={n}: relL2={metrics['relative_l2']:.6e}")

    time_rows = []
    for nsteps in (80, 160, 320, 640):
        result = solve_dirichlet_heat(nx=32, ny=32, degree=2, final_time=0.1, nsteps=nsteps, theta=0.5)
        metrics = heat_metrics(result, 0.1)
        metrics.update({"nx": 32, "ny": 32, "degree": 2, "nsteps": nsteps, "dt": 0.1 / nsteps})
        time_rows.append(metrics)
        print(f"Time refinement nsteps={nsteps}: relL2={metrics['relative_l2']:.6e}")

    target = rows[-1]
    orders = []
    for coarse, fine in zip(rows[:-1], rows[1:]):
        orders.append(math.log(coarse["relative_l2"] / fine["relative_l2"], fine["nx"] / coarse["nx"]))
    passed = bool(target["relative_l2"] <= predeclared["threshold"])
    monotone = bool(all(b["relative_l2"] < a["relative_l2"] for a, b in zip(rows[:-1], rows[1:])))
    results = {
        "case": "DG-HEAT-2D-GAUSS",
        "mission_id": 33598,
        "model": "StepFun step-5",
        "predeclared": predeclared,
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "torch": torch.__version__, "platform": platform.platform(),
        },
        "dirichlet_ladder": rows,
        "observed_orders": orders,
        "monotone": monotone,
        "periodic_control": periodic_control,
        "periodic_image_sum_control": {"relative_l2": _periodic_image_sum_relative_l2(), "method": "direct sum of periodic Gaussian images, 7x7 images"},
        "time_refinement": time_rows,
        "target": target,
        "passed": passed,
        "elapsed_seconds": time.time() - started,
        "raw_artifacts": {
            "results_json": str(outpath),
            "coefficients_npz": str(outdir / "heat_32x32_p2.npz"),
            "baseline_log": str(outdir / "baseline_heat.log"),
        },
    }
    np.savez_compressed(
        outdir / "heat_32x32_p2.npz",
        coeff=target_result.coeff, x=target_result.x, y=target_result.y,
        degree=target_result.degree, nx=target_result.nx, ny=target_result.ny,
    )
    _figures(target_result, rows, outdir)
    outpath.write_text(json.dumps(results, indent=2))
    print(f"PASS={passed}; monotone={monotone}; observed orders={orders}")
    print(f"Wrote {outpath}")
    return 0 if passed and monotone else 1


if __name__ == "__main__":
    sys.exit(main())
