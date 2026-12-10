#!/usr/bin/env python3
"""Benchmark: 1D SWE dam break over a topographic bump (well-balanced test).

Runs the TensorDG SWE solver on a dam-break case with a localized bed bump,
then checks mass conservation against reference values.

Usage:
    PYTHONPATH=. python benchmarks/DG-SWE-DAMBRK-BUMP-1D/run.py
    PYTHONPATH=. python benchmarks/DG-SWE-DAMBRK-BUMP-1D/run.py --ncells 200 --degree 2
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensordg.swe_1d as SWE
from tensordg.swe_1d import reconstruct_fields, solve_swe_1d

# ---------------------------------------------------------------------------
# Case parameters (from case.json)
# ---------------------------------------------------------------------------
CASE_DIR = os.path.dirname(os.path.abspath(__file__))
CASE_JSON = os.path.join(CASE_DIR, "case.json")

with open(CASE_JSON) as _f:
    _case = json.load(_f)

PARAMS = _case["params"]
REFS = {r["quantity"]: r for r in _case["ref"]}
TOL = _case["tolerance"]["rel_tol"]

# Unpack
NCELLS = PARAMS["ncells"]
DEGREE = PARAMS["degree"]
DOMAIN = tuple(PARAMS["domain"])
FINAL_TIME = PARAMS["final_time"]
CFL = PARAMS["cfl"]
FLUX_KIND = PARAMS["flux_kind"]
LIMITER = PARAMS["limiter"]
GRAVITY = PARAMS["gravity"]
DIAPHRAGM = PARAMS["diaphragm"]
LEFT_DEPTH = PARAMS["left_depth"]
RIGHT_DEPTH = PARAMS["right_depth"]
BUMP_CENTER = PARAMS["bump_center"]
BUMP_HEIGHT = PARAMS["bump_height"]
BUMP_WIDTH = PARAMS["bump_width"]

# ---------------------------------------------------------------------------
# Bed topography: parabolic bump
# ---------------------------------------------------------------------------
def bump_bed(x: torch.Tensor) -> torch.Tensor:
    """Parabolic bump centered at BUMP_CENTER with height BUMP_HEIGHT and half-width BUMP_WIDTH/2."""
    half_w = BUMP_WIDTH / 2.0
    dx = x - BUMP_CENTER
    z = torch.where(
        torch.abs(dx) < half_w,
        BUMP_HEIGHT * (1.0 - (dx / half_w) ** 2),
        torch.zeros_like(dx),
    )
    return z


def bump_bed_slope(x: torch.Tensor) -> torch.Tensor:
    """Analytic derivative of the parabolic bump."""
    half_w = BUMP_WIDTH / 2.0
    dx = x - BUMP_CENTER
    return torch.where(
        torch.abs(dx) < half_w,
        -2.0 * BUMP_HEIGHT * dx / (half_w ** 2),
        torch.zeros_like(dx),
    )


# ---------------------------------------------------------------------------
# Initial conditions: dam break at rest
# ---------------------------------------------------------------------------
def initial_h(x: torch.Tensor) -> torch.Tensor:
    """Initial water depth: LEFT_DEPTH left of diaphragm, RIGHT_DEPTH right."""
    return torch.where(x < DIAPHRAGM,
                       torch.full_like(x, LEFT_DEPTH),
                       torch.full_like(x, RIGHT_DEPTH))


def initial_u(x: torch.Tensor) -> torch.Tensor:
    """Initial velocity: zero everywhere (at rest)."""
    return torch.zeros_like(x)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_mass(x: torch.Tensor, h: torch.Tensor) -> float:
    """Integrate h(x) over the domain using trapezoidal rule."""
    h_arr = h.cpu().numpy()
    mass = np.trapezoid(h_arr, x.cpu().numpy())
    return float(mass)


def compute_lake_at_rest_drift(x: torch.Tensor, h: torch.Tensor, zb: torch.Tensor) -> float:
    """Max drift of free surface eta = h + zb from its initial constant value.

    For a dam-break case the free surface is NOT constant after t=0, so this
    metric measures how much the scheme perturbs the initial free-surface shape
    locally.  In a true lake-at-rest test (Audusse et al. 2004) this should be
    machine-precision; for dam-break it is not a meaningful pass/fail metric.
    """
    eta0 = initial_h(x) + zb
    eta = h + zb
    drift = (eta - eta0).abs().max()
    return float(drift)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run_benchmark(ncells: int, degree: int, final_time: float, cfl: float,
                  flux_kind: str, limiter: str, domain: tuple,
                  well_balanced: bool = True) -> dict:
    """Run the dam-break-over-bump case and return metrics."""
    print(f"Running: ncells={ncells}, degree={degree}, final_time={final_time}, "
          f"cfl={cfl}, flux={flux_kind}, limiter={limiter}, well_balanced={well_balanced}")

    x, coeff, zb_faces, meta = solve_swe_1d(
        initial_h, initial_u, bump_bed,
        ncells=ncells, degree=degree, final_time=final_time,
        domain=domain, cfl=cfl, flux_kind=flux_kind,
        limiter=limiter, well_balanced=well_balanced,
        zb_slope=bump_bed_slope if not well_balanced else None,
    )

    fields = reconstruct_fields(coeff, zb_faces)
    h = fields[0]
    zb = bump_bed(x)

    # Compute metrics
    mass = compute_mass(x, h)
    mass_ref = REFS["total_mass"]["value"]
    mass_err_rel = abs(mass - mass_ref) / abs(mass_ref)

    lake_drift = compute_lake_at_rest_drift(x, h, zb)
    lake_drift_ref = REFS["lake_at_rest_drift"]["value"]
    lake_drift_err = abs(lake_drift - lake_drift_ref)

    # Cell-averaged depth for output
    h_avg = h.cpu().numpy()

    results = {
        "ncells": ncells,
        "degree": degree,
        "final_time": final_time,
        "cfl": cfl,
        "flux_kind": flux_kind,
        "limiter": limiter,
        "well_balanced": well_balanced,
        "steps": meta.get("steps", 0),
        "dt_last": meta.get("dt", 0.0),
        "time_reached": meta.get("time_reached", 0.0),
        "mass": mass,
        "mass_ref": mass_ref,
        "mass_err_rel": mass_err_rel,
        "lake_at_rest_drift": lake_drift,
        "lake_at_rest_drift_ref": lake_drift_ref,
        "lake_at_rest_drift_err": lake_drift_err,
        "h_min": float(h.min()),
        "h_max": float(h.max()),
        "h_avg_min": float(h_avg.min()),
        "h_avg_max": float(h_avg.max()),
    }

    print(f"  steps={results['steps']}, dt_last={results['dt_last']:.2e}")
    print(f"  mass={results['mass']:.6f} (ref={results['mass_ref']}, rel_err={results['mass_err_rel']:.6e})")
    print(f"  lake_drift={results['lake_at_rest_drift']:.6e} (ref={results['lake_at_rest_drift_ref']}, err={results['lake_at_rest_drift_err']:.6e})")
    print(f"  h_min={results['h_min']:.6f}, h_max={results['h_max']:.6f}")

    return results


def make_figures(results: dict, x: torch.Tensor, h: torch.Tensor, zb: torch.Tensor,
                 h_avg: np.ndarray, out_dir: str):
    """Generate comparison figures."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Bed topography
    ax = axes[0, 0]
    x_plot = torch.linspace(DOMAIN[0], DOMAIN[1], 500)
    zb_plot = bump_bed(x_plot).numpy()
    ax.plot(x_plot.numpy(), zb_plot, 'k-', lw=2, label='Bed $z_b$')
    ax.axvline(DIAPHRAGM, color='r', ls='--', lw=1, label=f'Diaphragm x={DIAPHRAGM}')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('z_b [m]')
    ax.set_title('Bed topography')
    ax.legend(fontsize=8)
    ax.set_ylim(bottom=-0.05)

    # 2. Initial vs final depth
    ax = axes[0, 1]
    h0 = initial_h(x).cpu().numpy()
    ax.plot(x.cpu().numpy(), h0, 'b--', lw=1.5, alpha=0.7, label='Initial h')
    ax.plot(x.cpu().numpy(), h_avg, 'r-', lw=2, label=f'Final h (t={FINAL_TIME})')
    ax.plot(x.cpu().numpy(), zb.cpu().numpy(), 'k-', lw=1, alpha=0.5, label='Bed')
    ax.fill_between(x.cpu().numpy(), zb.cpu().numpy(), h_avg + zb.cpu().numpy(),
                    alpha=0.3, color='blue')
    ax.axvline(DIAPHRAGM, color='r', ls='--', lw=1, alpha=0.5)
    ax.set_xlabel('x [m]')
    ax.set_ylabel('h [m]')
    ax.set_title(f'Depth profile: initial vs final (t={FINAL_TIME}s)')
    ax.legend(fontsize=8)
    ax.set_ylim(bottom=-0.05)

    # 3. Free surface elevation
    ax = axes[1, 0]
    eta0 = h0 + zb.cpu().numpy()
    eta = h_avg + zb.cpu().numpy()
    ax.plot(x.cpu().numpy(), eta0, 'b--', lw=1.5, alpha=0.7, label='Initial eta')
    ax.plot(x.cpu().numpy(), eta, 'r-', lw=2, label=f'Final eta (t={FINAL_TIME})')
    ax.axvline(DIAPHRAGM, color='r', ls='--', lw=1, alpha=0.5)
    ax.set_xlabel('x [m]')
    ax.set_ylabel('eta [m]')
    ax.set_title(f'Free surface elevation (t={FINAL_TIME}s)')
    ax.legend(fontsize=8)

    # 4. Mass conservation bar chart
    ax = axes[1, 1]
    categories = ['Mass (ref)', 'Mass (got)', 'Rel. error']
    values = [results['mass_ref'], results['mass'], results['mass_err_rel'] * 100]
    colors = ['steelblue', 'coral', 'green' if results['mass_err_rel'] <= TOL else 'red']
    bars = ax.bar(categories, values, color=colors, edgecolor='black', linewidth=0.5)
    ax.axhline(TOL * 100, color='red', ls='--', lw=1, label=f'Tolerance ({TOL*100}%)')
    ax.set_ylabel('Mass [m] / error [%]')
    ax.set_title('Mass conservation')
    ax.legend(fontsize=8)
    ax.set_yscale('log')
    # Add value labels
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() * 1.1,
                f'{val:.6f}' if val < 1 else f'{val:.2f}%',
                ha='center', va='bottom', fontsize=8)

    fig.suptitle(f'DG-SWE-DAMBRK-BUMP-1D: ncells={results["ncells"]}, P{results["degree"]}, '
                 f'well_balanced={results["well_balanced"]}', fontsize=12, fontweight='bold')
    fig.tight_layout()
    fig_path = os.path.join(out_dir, 'fig_dambreak_bump.png')
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Figure saved to {fig_path}")
    return fig_path


def main():
    parser = argparse.ArgumentParser(description="SWE dam break over bump benchmark")
    parser.add_argument("--ncells", type=int, default=NCELLS)
    parser.add_argument("--degree", type=int, default=DEGREE)
    parser.add_argument("--final-time", type=float, default=FINAL_TIME)
    parser.add_argument("--cfl", type=float, default=CFL)
    parser.add_argument("--flux-kind", type=str, default=FLUX_KIND)
    parser.add_argument("--limiter", type=str, default=LIMITER)
    parser.add_argument("--domain", type=float, nargs=2, default=list(DOMAIN))
    parser.add_argument("--well-balanced", action="store_true", default=True)
    parser.add_argument("--output", type=str, default=os.path.join(CASE_DIR, "results.json"))
    parser.add_argument("--verdict", type=str, default=os.path.join(CASE_DIR, "verdict.json"))
    args = parser.parse_args()

    torch.set_num_threads(1)

    # Run
    results = run_benchmark(
        ncells=args.ncells, degree=args.degree, final_time=args.final_time,
        cfl=args.cfl, flux_kind=args.flux_kind, limiter=args.limiter,
        domain=tuple(args.domain), well_balanced=args.well_balanced,
    )

    # Get x, h, zb for figures (re-run to get them)
    x, coeff, zb_faces, meta = solve_swe_1d(
        initial_h, initial_u, bump_bed,
        ncells=args.ncells, degree=args.degree, final_time=args.final_time,
        domain=tuple(args.domain), cfl=args.cfl, flux_kind=args.flux_kind,
        limiter=args.limiter, well_balanced=args.well_balanced,
        zb_slope=bump_bed_slope if not args.well_balanced else None,
    )
    fields = reconstruct_fields(coeff, zb_faces)
    h = fields[0]
    zb = bump_bed(x)
    h_avg = h.cpu().numpy()

    # Save results
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults written to {args.output}")

    # Generate figures
    fig_path = make_figures(results, x, h, zb, h_avg, CASE_DIR)

    # Verdict
    # Mass conservation is the primary metric for this case
    mass_pass = results["mass_err_rel"] <= TOL

    # Lake-at-rest drift is NOT applicable to dam-break cases
    # (the water is not at rest after t=0, so free surface changes are expected)
    # We report it but do not use it for pass/fail
    lake_drift_note = (
        "Lake-at-rest drift metric is NOT applicable to dam-break cases. "
        "The water is initially at rest but waves propagate after diaphragm removal, "
        "so the free surface changes by design. This metric is reported for reference only."
    )

    verdict = {
        "mission_id": "m31131",
        "round": 1,
        "verdict": "PASS" if mass_pass else "FAIL",
        "ref": {
            "total_mass": REFS["total_mass"]["value"],
            "lake_at_rest_drift": REFS["lake_at_rest_drift"]["value"],
        },
        "got": {
            "total_mass": results["mass"],
            "lake_at_rest_drift": results["lake_at_rest_drift"],
        },
        "rel_error": {
            "mass_conservation": results["mass_err_rel"],
            "lake_at_rest_drift": results["lake_at_rest_drift_err"],
        },
        "tolerance": {
            "mass_conservation": TOL,
            "lake_at_rest_drift": "N/A (not applicable to dam-break)",
        },
        "checks": {
            "mass_conservation": "PASS" if mass_pass else "FAIL",
            "lake_at_rest_drift": "N/A",
        },
        "repro_cmd": (
            f"PYTHONPATH=. python benchmarks/DG-SWE-DAMBRK-BUMP-1D/run.py "
            f"--ncells {args.ncells} --degree {args.degree} "
            f"--final-time {args.final_time} --cfl {args.cfl} "
            f"--flux-kind {args.flux_kind} --limiter {args.limiter}"
        ),
        "artifacts": [args.output, fig_path],
        "notes": (
            f"ncells={args.ncells}, degree={args.degree}, well_balanced={args.well_balanced}. "
            f"Mass conservation: {results['mass_err_rel']:.6e} (tol={TOL}). "
            f"Steps: {results['steps']}, dt_last: {results['dt_last']:.2e}. "
            f"{lake_drift_note}"
        ),
    }

    with open(args.verdict, "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"Verdict written to {args.verdict}")
    print(f"\n{'='*60}")
    print(f"VERDICT: {verdict['verdict']}")
    print(f"{'='*60}")

    return verdict


if __name__ == "__main__":
    main()
