#!/usr/bin/env python3
"""One-click reproduction for benchmark DG-ADVECT-2D-GUST.

2D linear advection of a smooth anisotropic (elliptical) gust profile under
rigid-body rotation on the periodic unit square:

    u_t + div(a u) = 0,
    a(x, y) = omega * (-(y - 0.5), x - 0.5),   omega = 2*pi  =>  period T = 1,
    u0(x, y) = exp(-((x-0.5)^2/(2*0.1^2) + (y-0.5)^2/(2*0.2^2)))
               * (1 + 0.5*sin(2*pi*x)).

The gust is centred at the rotation centre (0.5, 0.5), so it rotates in place.
After exactly one revolution (T = 1) every characteristic is a closed circle
and the exact solution equals the initial condition:

    u(x, y, T=1) = u0(x, y).

This makes the case a *self-anchored* reference (LeVeque 2002, Ch. 19).

Metric choice (disk-restricted L2)
-----------------------------------
The rigid-rotation velocity is **not** periodic across the seam x=0==1 /
y=0==1: it jumps by omega there.  The DG numerical flux on the seam faces
exchanges data with a velocity that disagrees by omega, injecting an O(1)
error layer at the domain edges.  A global L2 norm is therefore polluted.
Following the established repo convention (see
``benchmarks/solid_body_rotation_case_pool.py``), the *gate* metric is the
relative L2 error restricted to the disk |x - (0.5, 0.5)| <= 0.45, which
contains the whole gust (sigma_x=0.1, sigma_y=0.2, centred at the rotation
centre) and excludes the corner/edge strips.  The global norm is still
computed and reported (never gated).

Gate semantics for a self-anchored ref (ref = 0.0)
--------------------------------------------------
The spec's rel_error = |got - ref| / |ref| is undefined at ref = 0; the
standard reading for self-anchored benchmarks is that the reported quantity
*is* the error norm, so the gate is ``got <= rel_tol`` (rel_error := got).

Quantities checked against the refs in case.json:
  * relative L2 error of u at T=1 (disk-restricted, r<=0.45): ref 0.0, tol 0.02
  * mass conservation error (relative drift): ref 0.0 (reported, not gated)

Reuses the existing TensorDG capability (tensordg.advection_2d_var.
DGAdvection2D: modal DG + upwind flux + RK4); no new solver is introduced.

Usage (from the repository root):
    PYTHONPATH=. python3 benchmarks/DG-ADVECT-2D-GUST/run.py \
        --cells 100 --degree 2 --cfl 0.5 --t 1.0 \
        --json benchmarks/DG-ADVECT-2D-GUST/results.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

CASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CASE_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from tensordg.advection_2d_var import (  # noqa: E402
    DGAdvection2D,
    rotated_profile,
    solid_body_rotation,
)

# ---------------------------------------------------------------------------
# Case definition (fixed by the spec; CLI can override for sensitivity runs)
# ---------------------------------------------------------------------------
OMEGA = 2.0 * math.pi          # period T = 1
CENTER = (0.5, 0.5)
SIGMA_X = 0.1
SIGMA_Y = 0.2
DISK_RADIUS = 0.45             # repo convention for solid-body rotation gates
REL_TOL = 0.02


def gust_profile(x: torch.Tensor, y: torch.Tensor, t: float = 0.0) -> torch.Tensor:
    """LeVeque gust: anisotropic Gaussian modulated by (1 + 0.5 sin(2*pi*x))."""
    del t
    return (
        torch.exp(
            -((x - 0.5) ** 2) / (2.0 * SIGMA_X ** 2)
            - ((y - 0.5) ** 2) / (2.0 * SIGMA_Y ** 2)
        )
        * (1.0 + 0.5 * torch.sin(2.0 * math.pi * x))
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=100)
    parser.add_argument("--degree", type=int, default=2)
    parser.add_argument("--cfl", type=float, default=0.5)
    parser.add_argument("--t", type=float, default=1.0)
    parser.add_argument("--disk-radius", type=float, default=DISK_RADIUS)
    parser.add_argument("--rel-tol", type=float, default=REL_TOL)
    parser.add_argument("--json", type=str, default=None,
                        help="path to write results JSON")
    parser.add_argument("--fig-dir", type=str, default=None,
                        help="directory for output figures (default: case dir)")
    args = parser.parse_args()

    device = "cpu"
    dtype = torch.float64

    # -- solver setup -------------------------------------------------------
    solver = DGAdvection2D(
        degree=args.degree, ncells=args.cells, device=device, dtype=dtype
    )

    # -- initial condition --------------------------------------------------
    coeff0 = solver.project(gust_profile, t=0.0)
    mass0 = solver.mass(coeff0)

    # -- velocity field -----------------------------------------------------
    velocity = solid_body_rotation(omega=OMEGA, center=CENTER)

    # -- time integration ---------------------------------------------------
    t_start = time.perf_counter()
    result = solver.solve(
        coeff0, velocity, args.t, cfl=args.cfl, record_mass=True
    )
    wall_s = time.perf_counter() - t_start

    coeff = result["coeff"]
    meta = result["meta"]

    # -- exact solution at final time (rotated initial condition) ----------
    exact = rotated_profile(gust_profile, omega=OMEGA, center=CENTER)

    # -- error norms --------------------------------------------------------
    # Disk-restricted (gate metric, repo convention for solid-body rotation)
    l2_disk = solver.l2_error(
        coeff, exact, t=args.t,
        radius=args.disk_radius, center=CENTER,
    )
    # Global (reported, never gated)
    l2_global = solver.l2_error(coeff, exact, t=args.t)

    # -- mass conservation --------------------------------------------------
    mass1 = solver.mass(coeff)
    mass_drift_rel = abs(mass1 - mass0) / abs(mass0) if mass0 else 0.0

    # -- coverage: fraction of analytic L2 mass inside the disk ------------
    # (auditable masking, per solid_body_rotation_case_pool.py convention)
    nq = 256
    xx = (torch.arange(nq, dtype=dtype) + 0.5) / nq
    XX, YY = xx[None, :].repeat(nq, 1), xx[:, None].repeat(1, nq)
    u0_vals = gust_profile(XX, YY, 0.0)
    total_mass2 = float((u0_vals ** 2).sum().item()) / (nq * nq)
    mask = ((XX - 0.5) ** 2 + (YY - 0.5) ** 2) <= args.disk_radius ** 2
    disk_mass2 = float((u0_vals ** 2 * mask).sum().item()) / (nq * nq)
    coverage = disk_mass2 / total_mass2 if total_mass2 else 0.0

    # -- gate (self-anchored: ref = 0, so rel_error := got) -----------------
    got = l2_disk["relative_l2"]
    gate_passed = got <= args.rel_tol

    # -- assemble results ---------------------------------------------------
    results = {
        "benchmark": "DG-ADVECT-2D-GUST",
        "mission_id": 32951,
        "round": 1,
        "params": {
            "cells": args.cells,
            "degree": args.degree,
            "cfl": args.cfl,
            "t_end": args.t,
            "disk_radius": args.disk_radius,
            "sigma_x": SIGMA_X,
            "sigma_y": SIGMA_Y,
            "omega": OMEGA,
        },
        "solver": {
            "ncells": meta["ncells"],
            "degree": meta["degree"],
            "dt": meta["dt"],
            "steps": meta["steps"],
            "dofs": meta["dofs"],
            "max_speed": meta["max_speed"],
            "wall_time_s": wall_s,
        },
        "metrics": {
            "relative_l2_disk": l2_disk["relative_l2"],
            "absolute_l2_disk": l2_disk["absolute_l2"],
            "reference_l2_disk": l2_disk["reference_l2"],
            "relative_l2_global": l2_global["relative_l2"],
            "absolute_l2_global": l2_global["absolute_l2"],
            "reference_l2_global": l2_global["reference_l2"],
            "mass_initial": mass0,
            "mass_final": mass1,
            "mass_drift_rel": mass_drift_rel,
            "disk_coverage_of_l2_mass": coverage,
        },
        "gate": {
            "quantity": "relative_l2_disk",
            "ref": 0.0,
            "rel_tol": args.rel_tol,
            "got": got,
            "rel_error": got,  # self-anchored: the quantity is the error itself
            "passed": gate_passed,
        },
    }

    # -- write JSON ---------------------------------------------------------
    out_path = Path(args.json) if args.json else CASE_DIR / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"Results written to {out_path}")

    # -- figures -------------------------------------------------------------
    fig_dir = Path(args.fig_dir) if args.fig_dir else CASE_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _make_figures(solver, coeff, exact, args.t, fig_dir, args)

    # -- console summary ------------------------------------------------------
    print(json.dumps(results["metrics"], indent=2))
    print(f"\nGATE: relative_l2_disk = {got:.6e} (tol {args.rel_tol}) "
          f"-> {'PASS' if gate_passed else 'FAIL'}")
    print(f"      relative_l2_global = {l2_global['relative_l2']:.6e} (reported only)")
    print(f"      mass_drift_rel    = {mass_drift_rel:.6e} (reported only)")


def _make_figures(
    solver: DGAdvection2D,
    coeff: torch.Tensor,
    exact,
    t: float,
    fig_dir: Path,
    args: argparse.Namespace,
) -> None:
    """Generate contour plots: numerical vs exact at final time."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; skipping figures")
        return

    n = 200
    xx = (torch.arange(n, dtype=solver.dtype) + 0.5) / n
    XX, YY = xx[None, :].repeat(n, 1), xx[:, None].repeat(1, n)

    num_vals = _evaluate_modal_on_grid(solver, coeff, XX, YY)
    exact_vals = exact(XX, YY, t)
    err = num_vals - exact_vals

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    im0 = axes[0].contourf(XX.numpy(), YY.numpy(), num_vals.numpy(),
                           levels=30, cmap="viridis")
    axes[0].set_title(f"Numerical u(T={t})\nP{args.degree}, {args.cells}x{args.cells}")
    axes[0].set_xlim(0, 1); axes[0].set_ylim(0, 1)
    axes[0].set_aspect("equal")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].contourf(XX.numpy(), YY.numpy(), exact_vals.numpy(),
                           levels=30, cmap="viridis")
    axes[1].set_title("Exact u(T) = u(0)")
    axes[1].set_xlim(0, 1); axes[1].set_ylim(0, 1)
    axes[1].set_aspect("equal")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)

    im2 = axes[2].contourf(XX.numpy(), YY.numpy(), err.numpy(),
                           levels=30, cmap="RdBu_r")
    axes[2].set_title("Error u_num - u_exact")
    axes[2].set_xlim(0, 1); axes[2].set_ylim(0, 1)
    axes[2].set_aspect("equal")
    fig.colorbar(im2, ax=axes[2], fraction=0.046)

    fig.suptitle(
        f"DG-ADVECT-2D-GUST: P{args.degree}, {args.cells}x{args.cells}, "
        f"CFL={args.cfl}, T={t}",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "gust_rotation_T1.png", dpi=150)
    plt.close(fig)
    print(f"Figure saved to {fig_dir / 'gust_rotation_T1.png'}")


def _evaluate_modal_on_grid(
    solver: DGAdvection2D,
    coeff: torch.Tensor,
    XX: torch.Tensor,
    YY: torch.Tensor,
) -> torch.Tensor:
    """Exact evaluation of the modal DG solution on an arbitrary grid.

    For each grid point, locate its cell, map to reference coordinates
    (xi, eta) in [-1, 1], and evaluate the tensor-product Legendre expansion
    sum_{k,l} c_{kl} P_k(xi) P_l(eta)  --  exact, no interpolation error.
    """
    b = solver.basis
    nx, ny = solver.nx, solver.ny
    hx, hy = solver.hx, solver.hy

    # cell index (periodic wrap)
    ix = torch.remainder(XX / hx, nx).long()
    iy = torch.remainder(YY / hy, ny).long()

    # reference coordinates
    xc = (ix.to(solver.dtype) + 0.5) * hx
    yc = (iy.to(solver.dtype) + 0.5) * hy
    xi = (XX - xc) / (0.5 * hx)
    eta = (YY - yc) / (0.5 * hy)

    # Legendre values at (xi, eta): P_k(xi) for k = 0..p
    p = solver.degree
    px = torch.stack([_legendre(k, xi) for k in range(p + 1)], dim=-1)  # (..., p+1)
    py = torch.stack([_legendre(k, eta) for k in range(p + 1)], dim=-1)

    # gather cell coefficients: coeff[ix, iy, k, l]
    c = coeff[iy, ix].reshape(-1, p + 1, p + 1)  # (n*n, p+1, p+1)
    vals = torch.einsum("nkl,nk,nl->n", c, px.reshape(-1, p + 1),
                        py.reshape(-1, p + 1))
    return vals.reshape(XX.shape)


def _legendre(k: int, x: torch.Tensor) -> torch.Tensor:
    """Legendre polynomial P_k(x) via three-term recurrence."""
    if k == 0:
        return torch.ones_like(x)
    if k == 1:
        return x
    p0 = torch.ones_like(x)
    p1 = x
    for n in range(1, k):
        p2 = ((2 * n + 1) * x * p1 - n * p0) / (n + 1)
        p0, p1 = p1, p2
    return p1


if __name__ == "__main__":
    main()
