#!/usr/bin/env python3
"""Benchmark runner for DG-HEAT-2D-MODE.

2D heat equation u_t = Delta(u) (kappa=1) on the unit square with insulated
(Neumann) boundaries and u0 = cos(pi*x)*cos(pi*y).  The exact solution is the
single eigenmode u = cos(pi*x)*cos(pi*y)*exp(-2*pi^2*t).

Uses TensorDG's SIPG + Crank-Nicolson (theta=0.5) via
tensordg.transient_diffusion_2d.solve_transient_diffusion_2d.

Checks (all must be within rel_tol=0.02 for PASS):
  1. relative L2 error of the modal field at t=0.18 vs the exact eigenmode
     (l2_error_2d with remove_constant=True, the correct pure-Neumann metric);
  2. modal decay rate (eigenvalue of -Delta) vs 2*pi^2 = 19.739208802178716;
  3. heat-balance residual: mean drift of the field (insulated => total heat
     conserved, initial mean is zero for the cosine mode).

Run:  PYTHONPATH=. python3 benchmarks/DG-HEAT-2D-MODE/run.py [--cells N --degree P --steps S --theta T]
Ladder: PYTHONPATH=. python3 benchmarks/DG-HEAT-2D-MODE/run.py --ladder
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Ensure the workspace root is in the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tensordg.transient_diffusion_2d import solve_transient_diffusion_2d
from tensordg.poisson_2d_bc import l2_error_2d

LAMBDA_EXACT = 2.0 * math.pi**2          # 19.739208802178716
AMP_EXACT = math.exp(-LAMBDA_EXACT * 0.18)  # 0.02863694577839452


def cosine_amplitude(x, y, coeff):
    """Project a modal field onto cos(pi*x)*cos(pi*y).

    Returns the mode amplitude a = 4 * int_0^1 int_0^1 u(x,y) cos(pi x) cos(pi y) dx dy
    (the factor 4 normalises the mode, whose squared L2 integral is 1/4).
    """
    degree = coeff.shape[-1] - 1
    nx, ny = coeff.shape[:2]
    hx, hy = 1.0 / nx, 1.0 / ny
    nodes_np, weights_np = np.polynomial.legendre.leggauss(max(2 * degree + 4, 8))
    nodes = torch.as_tensor(nodes_np, device=coeff.device, dtype=coeff.dtype)
    weights = torch.as_tensor(weights_np, device=coeff.device, dtype=coeff.dtype)
    basis = []
    for k in range(degree + 1):
        poly = np.zeros(k + 1)
        poly[-1] = 1.0
        basis.append(torch.as_tensor(
            np.polynomial.legendre.legval(nodes_np, poly),
            device=coeff.device, dtype=coeff.dtype))
    phi = torch.stack(basis, dim=1)
    numerical = torch.einsum("xykl,qk,rl->xyqr", coeff, phi, phi)
    xq = x[:, None, None, None] + 0.5 * hx * nodes[None, None, :, None]
    yq = y[None, :, None, None] + 0.5 * hy * nodes[None, None, None, :]
    quadrature = weights[None, None, :, None] * weights[None, None, None, :]
    weight = 0.25 * hx * hy
    mode = torch.cos(math.pi * xq) * torch.cos(math.pi * yq)
    return 4.0 * float(torch.sum(weight * quadrature * numerical * mode).item())


def field_mean(x, y, coeff):
    """Mean of the modal field over the unit square (total heat / area)."""
    degree = coeff.shape[-1] - 1
    nx, ny = coeff.shape[:2]
    hx, hy = 1.0 / nx, 1.0 / ny
    nodes_np, weights_np = np.polynomial.legendre.leggauss(max(2 * degree + 4, 8))
    nodes = torch.as_tensor(nodes_np, device=coeff.device, dtype=coeff.dtype)
    weights = torch.as_tensor(weights_np, device=coeff.device, dtype=coeff.dtype)
    basis = []
    for k in range(degree + 1):
        poly = np.zeros(k + 1)
        poly[-1] = 1.0
        basis.append(torch.as_tensor(
            np.polynomial.legendre.legval(nodes_np, poly),
            device=coeff.device, dtype=coeff.dtype))
    phi = torch.stack(basis, dim=1)
    numerical = torch.einsum("xykl,qk,rl->xyqr", coeff, phi, phi)
    quadrature = weights[None, None, :, None] * weights[None, None, None, :]
    weight = 0.25 * hx * hy
    return float(torch.sum(weight * quadrature * numerical).item())


def run_case(cells, degree, steps, theta, final_time=0.18, penalty=20.0):
    """Run one configuration; return dict of metrics."""
    times = np.linspace(0.0, final_time, steps + 1)
    bc = {"left": "neumann", "right": "neumann", "bottom": "neumann", "top": "neumann"}

    def u0(x, y):
        return torch.cos(math.pi * x) * torch.cos(math.pi * y)

    t0 = time.time()
    x, y, field = solve_transient_diffusion_2d(
        u0, times, ncells=cells, degree=degree, capacity=1.0,
        theta=theta, reaction=0.0, bc=bc, penalty=penalty,
    )
    wall = time.time() - t0

    coeff0 = field[0]      # t=0
    coeffT = field[-1]     # t=final_time

    def exact_final(xq, yq):
        return torch.cos(math.pi * xq) * torch.cos(math.pi * yq) * AMP_EXACT

    err = l2_error_2d(x, y, coeffT, exact_final, remove_constant=True)
    relative_l2 = err["relative_l2"]
    absolute_l2 = err["absolute_l2"]
    exact_l2 = err["exact_l2"]
    constant_offset = err["constant_offset"]

    a0 = cosine_amplitude(x, y, coeff0)
    aT = cosine_amplitude(x, y, coeffT)
    decay_rate = -math.log(abs(aT) / abs(a0)) / final_time if a0 != 0 else float("nan")

    m0 = field_mean(x, y, coeff0)
    mT = field_mean(x, y, coeffT)
    heat_balance = abs(mT - m0)

    return {
        "cells": cells,
        "degree": degree,
        "steps": steps,
        "theta": theta,
        "dt": final_time / steps,
        "wall_seconds": wall,
        "relative_l2": relative_l2,
        "absolute_l2": absolute_l2,
        "exact_l2": exact_l2,
        "constant_offset": constant_offset,
        "amplitude_t0": a0,
        "amplitude_tT": aT,
        "decay_rate": decay_rate,
        "mean_t0": m0,
        "mean_tT": mT,
        "heat_balance": heat_balance,
    }


def main():
    ap = argparse.ArgumentParser(description="DG-HEAT-2D-MODE benchmark")
    ap.add_argument("--cells", type=int, default=16)
    ap.add_argument("--degree", type=int, default=2)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--ladder", action="store_true",
                    help="run the degree x ncells convergence ladder and write ladder_results.json")
    args = ap.parse_args()

    out_dir = Path(__file__).parent

    if args.ladder:
        ladder = []
        for degree in (1, 2):
            for cells in (8, 16, 32):
                m = run_case(cells, degree, args.steps, args.theta)
                ladder.append(m)
                print(f"ladder d={degree} n={cells}: rel_l2={m['relative_l2']:.6e} "
                      f"decay={m['decay_rate']:.6f} heat_bal={m['heat_balance']:.3e}")
        with open(out_dir / "ladder_results.json", "w", encoding="utf-8") as f:
            json.dump(ladder, f, indent=2)
        print("\nLadder written to benchmarks/DG-HEAT-2D-MODE/ladder_results.json")
        return

    m = run_case(args.cells, args.degree, args.steps, args.theta)

    # --- verdict ---
    rel_err_l2 = abs(m["relative_l2"] - 0.0)  # reference relative_l2 is 0 (exact match)
    rel_err_decay = abs(m["decay_rate"] - LAMBDA_EXACT) / LAMBDA_EXACT
    rel_err_amp = abs(m["amplitude_tT"] - AMP_EXACT) / AMP_EXACT
    # heat balance: reference residual is 0; report absolute residual
    passed_l2 = m["relative_l2"] <= 0.02
    passed_decay = rel_err_decay <= 0.02
    passed_amp = rel_err_amp <= 0.02
    passed_heat = m["heat_balance"] <= 1e-12
    verdict = "PASS" if (passed_l2 and passed_decay and passed_amp and passed_heat) else "FAIL"

    results = {
        "mission_id": "m30232",
        "round": 1,
        "verdict": verdict,
        "ref": {
            "modal_decay_rate": LAMBDA_EXACT,
            "modal_amplitude_t0.18": AMP_EXACT,
            "heat_balance_residual": 0.0,
            "relative_l2": 0.0,
        },
        "got": {
            "relative_l2": m["relative_l2"],
            "absolute_l2": m["absolute_l2"],
            "exact_l2": m["exact_l2"],
            "constant_offset": m["constant_offset"],
            "modal_decay_rate": m["decay_rate"],
            "modal_amplitude_t0.18": m["amplitude_tT"],
            "heat_balance_residual": m["heat_balance"],
            "cells": m["cells"],
            "degree": m["degree"],
            "steps": m["steps"],
            "theta": m["theta"],
            "dt": m["dt"],
            "wall_seconds": m["wall_seconds"],
        },
        "rel_error": {
            "relative_l2": rel_err_l2,
            "modal_decay_rate": rel_err_decay,
            "modal_amplitude_t0.18": rel_err_amp,
            "heat_balance_residual": m["heat_balance"],
        },
        "tolerance": {
            "rel_tol": 0.02,
            "quantity": "relative L2 error of the modal amplitude at t=0.18",
        },
        "repro_cmd": f"PYTHONPATH=. python3 benchmarks/DG-HEAT-2D-MODE/run.py --cells {args.cells} --degree {args.degree} --steps {args.steps} --theta {args.theta}",
        "artifacts": [
            "benchmarks/DG-HEAT-2D-MODE/case.json",
            "benchmarks/DG-HEAT-2D-MODE/run.py",
            "benchmarks/DG-HEAT-2D-MODE/results.json",
            "benchmarks/DG-HEAT-2D-MODE/verdict.json",
        ],
        "notes": (
            f"SIPG+Crank-Nicolson (theta={m['theta']}) on {m['cells']}x{m['cells']} cells, "
            f"P{m['degree']}, {m['steps']} steps, dt={m['dt']:.6f}. "
            f"relative L2 error at t=0.18 = {m['relative_l2']:.6e} (tol 0.02); "
            f"measured decay rate = {m['decay_rate']:.6f} vs 2*pi^2 = {LAMBDA_EXACT:.6f} "
            f"(rel err {rel_err_decay:.3e}); "
            f"modal amplitude = {m['amplitude_tT']:.10f} vs {AMP_EXACT:.10f} "
            f"(rel err {rel_err_amp:.3e}); "
            f"heat-balance residual (mean drift) = {m['heat_balance']:.3e} (ref 0). "
            f"Wall time {m['wall_seconds']:.2f} s."
        ),
    }

    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(out_dir / "verdict.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Verdict: {verdict}")
    print(f"  relative L2 (t=0.18): {m['relative_l2']:.6e}  (tol 0.02)")
    print(f"  decay rate:          {m['decay_rate']:.6f}  vs {LAMBDA_EXACT:.6f}  (rel err {rel_err_decay:.3e})")
    print(f"  modal amplitude:     {m['amplitude_tT']:.10f}  vs {AMP_EXACT:.10f}  (rel err {rel_err_amp:.3e})")
    print(f"  heat balance:        {m['heat_balance']:.3e}  (ref 0)")
    print(f"  wall time:           {m['wall_seconds']:.2f} s")
    if verdict == "FAIL":
        sys.exit(1)


if __name__ == "__main__":
    main()
