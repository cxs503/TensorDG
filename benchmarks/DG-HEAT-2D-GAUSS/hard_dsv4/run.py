#!/usr/bin/env python3
"""hard_dsv4 runner for DG-HEAT-2D-GAUSS (m33604, DeepSeek-V4-Flash).

Reproduces the committed benchmark, applies the ``hard_dsv4`` fix module at
runtime (restoring the full SIPG operator pack + periodic BC support), and
measures the solver against **both** the committed free-space reference and
the independently derived true period-1 reference, across a resolution
ladder (16/32 cells, P2) and a polynomial ladder (P1/P2/P3 at 32 cells),
10 Crank-Nicolson steps to t=0.1.

Key numbers are written to ``results.json`` (zero hand-copying); the verdict
is computed from those numbers in ``verdict.py``.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
sys.path.insert(0, ROOT)

# ---- apply the hard_dsv4 fix (restore operator pack + periodic BC) --------
from fix_heat import install_poisson_2d_bc, periodic_exact, free_space_exact
install_poisson_2d_bc()

from tensordg.transient_diffusion_2d import solve_transient_diffusion_2d
from tensordg.poisson_2d import _operators

# --------------------------------------------------------------------------- #
# case parameters (single source of truth: the committed case.json)
# --------------------------------------------------------------------------- #
with open(os.path.join(HERE, "..", "case.json")) as fh:
    CASE = json.load(fh)
P = CASE["params"]
SIGMA0 = float(P["sigma0"])
CENTER = [float(v) for v in P["center"]]
FINAL_T = float(P["final_time"])
NSTEPS = 10                      # dt = 0.01 (time error negligible vs spatial)
THETA = 0.5                      # Crank-Nicolson


def initial_temp(x, y):
    return free_space_exact(x, y, 0.0, sigma0=SIGMA0, center=CENTER)


def _rel_l2(numerical, reference, weights, hx, hy):
    w2 = weights[None, None, :, None] * weights[None, None, None, :]
    scale = 0.25 * hx * hy
    err2 = scale * torch.sum(w2 * (numerical - reference) ** 2)
    ref2 = scale * torch.sum(w2 * reference ** 2)
    return float(torch.sqrt(err2).item()) / float(torch.sqrt(ref2).item())


def _run(ncells, degree, nsteps):
    times = np.linspace(0.0, FINAL_T, nsteps + 1)
    bc = {"left": "periodic", "right": "periodic",
          "bottom": "periodic", "top": "periodic"}
    x, y, coeffs = solve_transient_diffusion_2d(
        initial_temperature=initial_temp, times=times,
        ncells=ncells, degree=degree, capacity=1.0, theta=THETA,
        bc=bc, return_history_heat=False,
    )
    coeff_final = coeffs[-1]
    dev, dtype = x.device, x.dtype
    nodes, weights, phi, *_ = _operators(degree, dev, dtype)
    hx = hy = 1.0 / ncells
    xq = x[:, None, None, None] + 0.5 * hx * nodes[None, None, :, None]
    yq = y[None, :, None, None] + 0.5 * hy * nodes[None, None, None, :]
    numerical = torch.einsum("xykl,ak,bl->xyab", coeff_final, phi, phi)
    ref_periodic = periodic_exact(xq, yq, FINAL_T, sigma0=SIGMA0, center=CENTER)
    ref_free = free_space_exact(xq, yq, FINAL_T, sigma0=SIGMA0, center=CENTER)
    return {
        "ncells": ncells, "degree": degree, "nsteps": nsteps,
        "dt": FINAL_T / nsteps,
        "rel_l2_vs_free_space": _rel_l2(numerical, ref_free, weights, hx, hy),
        "rel_l2_vs_true_periodic": _rel_l2(numerical, ref_periodic, weights, hx, hy),
        "peak_numerical": float(numerical.max().item()),
        "peak_free_space": float(ref_free.max().item()),
        "peak_true_periodic": float(ref_periodic.max().item()),
        "mass": float((coeff_final[:, :, 0, 0].sum() * hx * hy).item()),
    }


def main() -> int:
    mesh_ladder = [_run(n, 2, NSTEPS) for n in (16, 32)]
    poly_ladder = [_run(32, d, NSTEPS) for d in (1, 2, 3)]
    results = {
        "case": CASE["code"],
        "mesh_ladder": mesh_ladder,
        "poly_ladder": poly_ladder,
    }
    out = os.path.join(HERE, "results.json")
    with open(out, "w") as fh:
        json.dump(results, fh, indent=2)
    print("== mesh ladder (P2, 10 steps) ==")
    for r in mesh_ladder:
        print(f"  ncells={r['ncells']:3d}  vs free-space {r['rel_l2_vs_free_space']*100:8.4f}%  "
              f"vs true periodic {r['rel_l2_vs_true_periodic']*100:8.4f}%  peak={r['peak_numerical']:.6f}")
    print("== poly ladder (32 cells, 10 steps) ==")
    for r in poly_ladder:
        print(f"  degree={r['degree']}  vs free-space {r['rel_l2_vs_free_space']*100:8.4f}%  "
              f"vs true periodic {r['rel_l2_vs_true_periodic']*100:8.4f}%  peak={r['peak_numerical']:.6f}")
    print(f"results -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
