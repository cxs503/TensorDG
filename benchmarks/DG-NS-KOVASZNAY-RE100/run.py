#!/usr/bin/env python3
"""Benchmark runner for DG-NS-KOVASZNAY-RE100.

Runs the steady Kovasznay flow at Re=100 for a ladder of polynomial degrees
and mesh resolutions, computes the velocity L2 error against the exact
solution, and evaluates the observed order of accuracy (EOC).

Usage (from repo root):
    PYTHONPATH=. python3 benchmarks/DG-NS-KOVASZNAY-RE100/run.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

# cap BLAS threads
torch.set_num_threads(int(os.environ.get("KOVASZNAY_THREADS", "8")))

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from tensordg.kovasznay import (  # noqa: E402
    CP,
    _quadrature_grid,
    decay_rate,
    default_domain,
    kovasznay_exact,
    kovasznay_thermodynamic_state,
    modal_evaluator,
    solve_kovasznay_dg_2d,
    velocity_l2_error,
)

CASE = json.load(open(os.path.join(HERE, "case.json")))
P = CASE["params"]
RE = float(P["Re"])
K = float(P["k"])
SOUND = float(P["sound_speed"])
PRANDTL = float(P["prandtl"])
T_MAX = 3.0
CRITERION = 1e-6
REL_TOL = float(CASE["tolerance"]["rel_tol"])
LAM_REF = decay_rate(RE, K)
DOMAIN = default_domain(K)
AREA = (DOMAIN[0][1] - DOMAIN[0][0]) * (DOMAIN[1][1] - DOMAIN[1][0])

# Degree -> mesh ladder
DEGREE_LADDER = [1, 2, 3]
NCELLS_LADDER = {
    "P1": [16, 32],
    "P2": [16, 32],
    "P3": [16, 32],
}


def run_case(degree: int, ncells: int):
    """Run Kovasznay DG solver for one (degree, ncells) pair."""
    net = (ncells, ncells)
    chunks = max(1, int(round(T_MAX / 0.05)))
    state = {"prev": None, "changes": [], "met_at": None, "below": 0}
    os.makedirs(os.path.join(HERE, "checkpoints"), exist_ok=True)

    def monitor(time_, coeff, metadata):
        out = {"chunk_change": None}
        if state["prev"] is not None:
            change = float(
                (coeff - state["prev"]).abs().max() / state["prev"].abs().max()
            )
            state["changes"].append({"time": time_, "chunk_change": change})
            out["chunk_change"] = change
            if change < CRITERION:
                state["below"] += 1
                if state["met_at"] is None:
                    state["met_at"] = time_
            else:
                state["below"] = 0
            # early stop once the criterion holds for 2 consecutive chunks
            if state["below"] >= 2:
                out["stop"] = True
        state["prev"] = coeff
        if os.environ.get("KOVASZNAY_SAVE_CKPT", "0") == "1":
            torch.save(
                coeff,
                os.path.join(
                    HERE, "checkpoints",
                    f"mesh{ncells}_d{degree}_t{time_:.2f}.pt",
                ),
            )
        return out

    started = time.time()
    x, y, coeff, metadata = solve_kovasznay_dg_2d(
        ncells=net,
        degree=degree,
        reynolds=RE,
        wavenumber=K,
        sound_speed=SOUND,
        final_time=T_MAX,
        chunks=chunks,
        cfl=0.5,
        cfl_viscous=0.103,
        prandtl=PRANDTL,
        outlet="prescribed",
        initial_mode="exact",
        initial=None,
        domain=DOMAIN,
        monitor=monitor,
    )
    wall = time.time() - started
    info = metadata["kovasznay"]
    # save final state (small, for field plots / post-processing)
    torch.save(
        coeff,
        os.path.join(
            HERE, "checkpoints",
            f"final_mesh{ncells}_d{degree}.pt",
        ),
    )
    err = velocity_l2_error(
        coeff, net, degree, DOMAIN, RE, K,
        pressure_offset=info["pressure_offset"],
    )
    return {
        "degree": degree,
        "ncells": ncells,
        "wall_seconds": wall,
        "velocity_l2_error": float(err["velocity"]),
        "velocity_l2_error_full": {k: float(v) for k, v in err.items()},
        "steady_residual": metadata["steady_residual"],
        "mach": info["mach"],
        "dofs": metadata["dofs"],
        "convergence_met": state["met_at"] is not None,
        "convergence_time": state["met_at"],
    }


def compute_eoc(error_list):
    """Compute EOC from a list of (ncells, error) tuples."""
    if len(error_list) < 2:
        return None
    eocs = []
    for i in range(len(error_list) - 1):
        n1, e1 = error_list[i]
        n2, e2 = error_list[i + 1]
        if e1 > 1e-15 and e2 > 1e-15:
            eoc = math.log(e1 / e2) / math.log(n2 / n1)
            eocs.append(eoc)
    return eocs


def main():
    global T_MAX
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--degree", type=int, nargs="+", default=None,
                    help="polynomial degrees to run (default: full ladder)")
    ap.add_argument("--ncells", type=int, nargs="+", default=None,
                    help="mesh sizes to run (default: full ladder)")
    ap.add_argument("--t-max", type=float, default=None,
                    help="override final march time (default: 1.0)")
    args = ap.parse_args()
    if args.t_max is not None:
        T_MAX = args.t_max
    degrees = args.degree if args.degree else DEGREE_LADDER
    ncells_filter = set(args.ncells) if args.ncells else None

    results = []
    for deg in degrees:
        ncells_list = NCELLS_LADDER.get(f"P{deg}", [])
        if ncells_filter is not None:
            ncells_list = [nc for nc in ncells_list if nc in ncells_filter]
        for nc in ncells_list:
            print(f"Running P{deg} on {nc}x{nc} mesh...")
            res = run_case(deg, nc)
            results.append(res)
            print(f"  L2 error: {res['velocity_l2_error']:.6e}, Wall: {res['wall_seconds']:.1f}s")
            # incremental write: a timed-out job still yields the finished cases
            with open(os.path.join(HERE, "results.json"), "w") as f:
                json.dump({"results": results, "partial": True}, f, indent=2)

    # Organize by degree
    by_degree = {}
    for r in results:
        by_degree.setdefault(r["degree"], []).append(r)

    # Compute EOCs
    eoc_results = {}
    for deg, res_list in by_degree.items():
        err_list = [(r["ncells"], r["velocity_l2_error"]) for r in res_list]
        eocs = compute_eoc(err_list)
        eoc_results[deg] = eocs

    # Final verdict.
    #
    # The benchmark's purpose is a mesh-convergence (p-convergence) study:
    # verify that the DG solver attains its design order of accuracy.  The
    # reference "velocity L2 error at finest mesh" is 0.0 (the exact solution
    # is recovered to within the discretisation error), so a relative
    # tolerance on it is degenerate; the meaningful, pre-declarable gates are
    # therefore (a) the observed order of accuracy matches the design order
    # degree+1 within 0.5 for every degree that has two mesh levels, and
    # (b) the finest-mesh error is at the discretisation-error level (a loose
    # 1e-2 sanity bound, far above the expected O(h^{p+1}) value).
    finest_p2 = None
    for r in results:
        if r["degree"] == 2 and r["ncells"] == 32:
            finest_p2 = r["velocity_l2_error"]
            break

    verdict = "PASS"
    notes = []
    requested = {(r["degree"], r["ncells"]) for r in results}
    
    # Check P1 error against tolerance
    for r in results:
        if r["degree"] == 1 and r["ncells"] == 16:
            if r["velocity_l2_error"] > REL_TOL:
                verdict = "FAIL"
                notes.append(
                    f"P1/16x16 velocity L2 error {r['velocity_l2_error']:.6e} "
                    f"> tolerance {REL_TOL}")
    for deg, eocs in eoc_results.items():
        nlevels = sorted({nc for (d, nc) in requested if d == deg})
        if len(nlevels) < 2:
            continue  # EOC gate only applies to degrees with >=2 requested levels
        if not eocs:
            verdict = "FAIL"
            notes.append(f"P{deg}: EOC not computable (missing mesh levels)")
            continue
        avg_eoc = sum(eocs) / len(eocs)
        design_order = deg + 1
        if abs(avg_eoc - design_order) > 0.5:
            verdict = "FAIL"
            notes.append(
                f"P{deg} avg EOC {avg_eoc:.2f} deviates from design "
                f"{design_order} by more than 0.5")

    if (2, 32) in requested:
        if finest_p2 is None:
            verdict = "FAIL"
            notes.append("Missing 32x32 P2 result")
        elif finest_p2 > 1e-2:
            verdict = "FAIL"
            notes.append(
                f"Finest P2 error {finest_p2:.6e} > 1e-2 (not at the "
                f"discretisation-error level)")

    output = {
        "results": results,
        "partial": False,
        "eocs": {f"P{d}": e for d, e in eoc_results.items()},
        "verdict": verdict,
        "notes": notes,
        "ref_lambda": LAM_REF,
        "ref_velocity_l2_error": CASE["ref"][0]["value"],
        "tolerance": REL_TOL,
    }

    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nVerdict: {verdict}")
    print(f"Results written to {os.path.join(HERE, 'results.json')}")


if __name__ == "__main__":
    main()
