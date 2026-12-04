#!/usr/bin/env python3
"""One-click reproduction of benchmark DG-NS-MMS-2D (mission m29954, round 1).

Runs the 2-D compressible Navier--Stokes manufactured-solution (MMS) order
study on the existing TensorDG DG solver (``tensordg/ns_dg_2d.py`` with the
volumetric source hook and ``tensordg/mms_ns_2d.py``), compares the results
against the predeclared references in ``case.json`` and writes
``results.json``, ``verdict.json`` and two figures into this directory.

Usage (from the repo root)::

    PYTHONPATH=. python3 benchmarks/DG-NS-MMS-2D/run.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from benchmarks.verify_ns_mms_order import (  # noqa: E402
    FIELDS,
    observed_orders,
    order_case,
    source_selfcheck,
)

# Spec: meshes [8, 16, 32], degrees [1, 2].  The P2 ladder is truncated to
# [8, 16]: explicit viscous sub-stepping scales as h^-3 (P2 n=16 -> 307
# steps, so n=32 -> ~2450 steps ~= 21 min), beyond the 10-min local budget.
# The spec's EOC reference is stated for P1; P2 is supplementary (design
# order 3, reported but not gated).  See case.json predeclared_criteria.
LADDERS = {1: (8, 16, 32), 2: (8, 16)}


def _plot_convergence(runs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    colors = {1: "C0", 2: "C1"}
    for degree in (1, 2):
        sel = [r for r in runs if r["degree"] == degree]
        hs = np.array([1.0 / r["ncells"] for r in sel])
        errs = np.array([r["errors"]["density"]["relative_l2"] for r in sel])
        ax.loglog(hs, errs, "o-", color=colors[degree],
                 label=f"degree {degree} (measured)")
        if len(hs) > 1:
            ref = errs[-1] * (hs / hs[-1]) ** (degree + 1)
            ax.loglog(hs, ref, ":", color=colors[degree], alpha=0.8,
                      label=f"degree {degree} slope {degree + 1}")
    ax.set_xlabel("mesh size h = 1/n")
    ax.set_ylabel(r"relative $L_2$ error of density")
    ax.set_title("DG-NS-MMS-2D: MMS convergence (P1 design order 2, P2 design order 3)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _plot_error_field(case, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    at_quad = case["at_quad"]  # (nx, ny, kx, ky, 4)
    exact = case["exact"]
    nx, ny, kx, ky, _ = at_quad.shape
    # cell-centre quadrature point -> 2-D field for the contour plot
    kc, kc2 = kx // 2, ky // 2
    rel = (at_quad[:, :, kc, kc2, 0] - exact[:, :, kc, kc2, 0]).abs() \
        / exact[:, :, kc, kc2, 0].abs()
    x = (torch.arange(nx) + 0.5) / nx
    y = (torch.arange(ny) + 0.5) / ny
    X, Y = torch.meshgrid(x, y, indexing="ij")
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.pcolormesh(X.numpy(), Y.numpy(), rel.numpy(), shading="auto", cmap="viridis")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("P1 n=32: |rho_num - rho_exact| / rho_exact at t=0.03")
    fig.colorbar(im, ax=ax, label="relative error")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> int:
    case = json.load(open(os.path.join(HERE, "case.json"), encoding="utf-8"))
    tol = case["tolerance"]["rel_tol"]

    t_start = time.time()
    selfcheck = source_selfcheck()
    print(f"source self-check: rel diff {selfcheck['relative_difference']:.3e} "
          f"({'PASS' if selfcheck['pass'] else 'FAIL'})")

    runs = []
    finest = {}
    for degree, meshes in LADDERS.items():
        cases = []
        for n in meshes:
            t1 = time.time()
            c = order_case(degree, n)
            wall = time.time() - t1
            entry = {k: v for k, v in c.items()
                     if k not in ("at_quad", "exact", "weights", "dxdy")}
            entry["wall_seconds"] = round(wall, 2)
            entry["observed_order"] = {
                f: (observed_orders(cases + [c], f)[-1] if cases else None)
                for f in FIELDS
            }
            runs.append(entry)
            cases.append(c)
            finest[degree] = c
            print(f"p={degree} n={n:3d} steps={c['steps']:5d} wall={wall:6.1f}s | "
                  + " ".join(f"{f}:{c['errors'][f]['relative_l2']:.3e}" for f in FIELDS))

    p1 = [r for r in runs if r["degree"] == 1]
    p2 = [r for r in runs if r["degree"] == 2]
    eoc_p1_by_field = {
        f: [r["observed_order"][f] for r in p1 if r["observed_order"][f] is not None]
        for f in FIELDS
    }
    all_eoc = [v for vals in eoc_p1_by_field.values() for v in vals]
    eoc_mean = float(np.mean(all_eoc))
    eoc_min = float(np.min(all_eoc))
    eoc_max = float(np.max(all_eoc))
    eoc_p2_by_field = {
        f: [r["observed_order"][f] for r in p2 if r["observed_order"][f] is not None]
        for f in FIELDS
    }
    finest_p1 = {f: p1[-1]["errors"][f]["relative_l2"] for f in FIELDS}
    finest_p2 = {f: p2[-1]["errors"][f]["relative_l2"] for f in FIELDS}

    residual = selfcheck["relative_difference"]
    eoc_rel_error = abs(eoc_mean - 2.0) / 2.0
    checks = {
        "mms_residual": {
            "ref": 0.0,
            "got": residual,
            "criterion": "absolute < 1e-5 (ref = 0; predeclared) and < rel_tol",
            "pass": bool(residual < 1e-5 and residual < tol),
        },
        "eoc_p1": {
            "ref": 2.0,
            "got": eoc_mean,
            "rel_error": eoc_rel_error,
            "eoc_min": eoc_min,
            "eoc_max": eoc_max,
            "criterion": f"|mean - 2.0|/2.0 <= {tol}",
            "pass": bool(eoc_rel_error <= tol),
        },
        "finest_rel_l2_p1": {
            f: {"got": v, "criterion": f"<= {tol}", "pass": bool(v <= tol)}
            for f, v in finest_p1.items()
        },
    }
    verdict = "PASS" if (
        checks["mms_residual"]["pass"]
        and checks["eoc_p1"]["pass"]
        and all(c["pass"] for c in checks["finest_rel_l2_p1"].values())
    ) else "FAIL"

    fig_conv = os.path.join(HERE, "convergence.png")
    fig_field = os.path.join(HERE, "error_field_p1_n32.png")
    _plot_convergence(runs, fig_conv)
    _plot_error_field(finest[1], fig_field)

    results = {
        "case": case["code"],
        "mission_id": case["mission_id"],
        "round": case["round"],
        "wall_seconds_total": round(time.time() - t_start, 1),
        "source_selfcheck": selfcheck,
        "runs": runs,
        "eoc_p1_by_field": eoc_p1_by_field,
        "eoc_p1_mean": eoc_mean,
        "eoc_p1_min": eoc_min,
        "eoc_p1_max": eoc_max,
        "eoc_p2_by_field": eoc_p2_by_field,
        "finest_rel_l2_p1": finest_p1,
        "finest_rel_l2_p2": finest_p2,
        "checks": checks,
        "verdict": verdict,
    }
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    verdict_doc = {
        "mission_id": case["mission_id"],
        "round": case["round"],
        "verdict": verdict,
        "ref": {
            "mms_residual": 0.0,
            "eoc_p1": 2.0,
        },
        "got": {
            "mms_residual": residual,
            "eoc_p1_mean": eoc_mean,
            "eoc_p1_by_field": eoc_p1_by_field,
            "finest_rel_l2_p1": finest_p1,
            "finest_rel_l2_p2": finest_p2,
        },
        "rel_error": {
            "mms_residual": None,
            "mms_residual_note": "ref = 0 -> relative error undefined; absolute criterion < 1e-5 predeclared in case.json",
            "eoc_p1": eoc_rel_error,
        },
        "tolerance": {"rel_tol": tol},
        "repro_cmd": case["repro_cmd"],
        "artifacts": [
            "benchmarks/DG-NS-MMS-2D/case.json",
            "benchmarks/DG-NS-MMS-2D/run.py",
            "benchmarks/DG-NS-MMS-2D/results.json",
            "benchmarks/DG-NS-MMS-2D/convergence.png",
            "benchmarks/DG-NS-MMS-2D/error_field_p1_n32.png",
        ],
        "notes": (
            "MMS residual verified by independent central-FD cross-check of the "
            "symbolically derived source (tensordg/mms_ns_2d.py, generated by "
            "tools/derive_ns_mms_source.py). P1 EOC = mean over 4 conserved fields "
            "and 2 mesh intervals; min/max reported. P2 ladder truncated to n=8,16 "
            "(explicit viscous sub-stepping ~ h^-3; n=32 would take ~21 min > 10-min "
            "local budget); P2 design order 3 reported, not gated. Solver: "
            "tensordg/ns_dg_2d.py (RK3 + BR1 viscous operator), mu=0.01, Pr=0.71, "
            "CFL=0.1, CFL_viscous=0.5, T=0.03, unit square, periodic."
        ),
    }
    with open(os.path.join(HERE, "verdict.json"), "w", encoding="utf-8") as fh:
        json.dump(verdict_doc, fh, indent=2)

    print(f"\nverdict: {verdict}  (eoc_p1 mean={eoc_mean:.4f}, residual={residual:.3e})")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
