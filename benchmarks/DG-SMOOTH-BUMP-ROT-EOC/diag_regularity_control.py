#!/usr/bin/env python3
"""Regularity control ladder for DG-SMOOTH-BUMP-ROT-EOC (diagnostic only).

Runs the *same* solver ``DGAdvection2D``, the *same* rigid rotation and the
*same* disk-relative L1/L2 norms as ``run.py`` on three initial profiles of
increasing regularity:

    c1    declared ``smooth_bump``   u = (1-(r/R)^2)^2   -> C^1 (u'' jumps at r=R)
    c3    same bump to the 4th power u = (1-(r/R)^2)^4   -> C^3 (u'''' jumps)
    gauss Gaussian bump, sigma=0.075                     -> C^infinity

Purpose: separate "solver defect" from "solution regularity cap".  With the
declared C^1 profile the DG truncation error on the elements cut by the
support boundary (where u'' is discontinuous) is O(h^2) elementwise, which
caps the observed EOC far below the design order p+1.  A C^infinity profile
on the identical code path reaches design order, proving the solver is
sound; the C^3 profile pins the minimum regularity needed for P2/P3.

Also decomposes the disk L1 error into a fixed annulus |r_bump - R| < 0.02
around the support boundary and the rest, and records the t=0 projection
error, so the regularity argument is quantified instead of asserted.

Usage (from the repository root):
    PYTHONPATH=. python3 benchmarks/DG-SMOOTH-BUMP-ROT-EOC/diag_regularity_control.py \
        --out benchmarks/DG-SMOOTH-BUMP-ROT-EOC/artifacts/diag_regularity.json
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

import sys

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))

from tensordg.advection_2d_var import (  # noqa: E402
    DGAdvection2D,
    _sample_profile,
    basis_1d,
    gaussian_bump,
    rotated_profile,
    smooth_bump,
    solid_body_rotation,
)

ROT_CENTER = (0.5, 0.5)
BUMP_CENTER = (0.5, 0.35)
BUMP_RADIUS = 0.15
DISK_RADIUS = 0.28
OMEGA = 2.0 * math.pi


def make_profile(kind: str):
    if kind == "c1":
        return lambda x, y, t=0.0: smooth_bump(
            x, y, t, center=BUMP_CENTER, radius=BUMP_RADIUS, peak=1.0)
    if kind == "c3":
        def prof(x, y, t=0.0):
            r = torch.sqrt((x - BUMP_CENTER[0]) ** 2 + (y - BUMP_CENTER[1]) ** 2)
            q = r / BUMP_RADIUS
            return torch.where(q <= 1.0, (1.0 - q ** 2) ** 4, torch.zeros_like(r))
        return prof
    if kind == "gauss":
        return lambda x, y, t=0.0: gaussian_bump(
            x, y, t, center=BUMP_CENTER, sigma=0.075, peak=1.0)
    raise ValueError(f"unknown profile kind {kind!r}")


def decomposition(solver, coeff, exact, t: float) -> dict:
    """Disk L1 error split into the kink annulus and the rest (fixed geometry)."""
    p = solver.degree
    b = basis_1d(p, max(2 * p + 6, 10), solver.device, solver.dtype)
    num = torch.einsum("xykl,qk,rl->xyqr", coeff, b.phi, b.phi)
    xq = torch.as_tensor(
        [(i + 0.5) * solver.hx for i in range(solver.nx)], device=solver.device,
        dtype=solver.dtype)[:, None] + 0.5 * solver.hx * b.nodes[None, :]
    yq = torch.as_tensor(
        [(j + 0.5) * solver.hy for j in range(solver.ny)], device=solver.device,
        dtype=solver.dtype)[:, None] + 0.5 * solver.hy * b.nodes[None, :]
    X = xq[:, None, :, None]
    Y = yq[None, :, None, :]
    ref = _sample_profile(exact, X, Y, t)
    wq = b.weights[None, None, :, None] * b.weights[None, None, None, :]
    jac = 0.25 * solver.hx * solver.hy
    disk = ((X - ROT_CENTER[0]) ** 2 + (Y - ROT_CENTER[1]) ** 2
            <= DISK_RADIUS ** 2)
    e = jac * wq * disk * (num - ref).abs()
    rb = torch.sqrt((X - BUMP_CENTER[0]) ** 2 + (Y - BUMP_CENTER[1]) ** 2)
    ann = (rb - BUMP_RADIUS).abs() < 0.02
    total = float(e.sum().item())
    in_ann = float(e[ann.expand_as(e)].sum().item())
    return {"abs_l1": total, "annulus_share": in_ann / total if total else 0.0}


def run_one(kind: str, p: int, n: int, cfl: float, final_time: float) -> dict:
    profile = make_profile(kind)
    solver = DGAdvection2D(degree=p, ncells=n, device="cpu", dtype=torch.float64)
    coeff0 = solver.project(profile)
    exact = rotated_profile(profile, OMEGA, center=ROT_CENTER)
    l1_proj = solver.l1_error(coeff0, exact, t=0.0, radius=DISK_RADIUS,
                              center=ROT_CENTER)
    velocity = solid_body_rotation(omega=OMEGA, center=ROT_CENTER)
    t0 = time.time()
    result = solver.solve(coeff0, velocity, final_time=final_time, cfl=cfl)
    wall = time.time() - t0
    coeff1 = result["coeff"]
    l1 = solver.l1_error(coeff1, exact, t=final_time, radius=DISK_RADIUS,
                         center=ROT_CENTER)
    l2 = solver.l2_error(coeff1, exact, t=final_time, radius=DISK_RADIUS,
                         center=ROT_CENTER)
    dec = decomposition(solver, coeff1, exact, final_time)
    return {
        "profile": kind, "degree": p, "ncells": n, "h": 1.0 / n,
        "steps": result["meta"]["steps"], "dt": result["meta"]["dt"],
        "mass_drift_rel": result["meta"]["mass_drift_rel"],
        "l1_projection": l1_proj["relative_l1"],
        "l1_relative": l1["relative_l1"],
        "l2_relative": l2["relative_l2"],
        "disk_coverage": l1["coverage"],
        "abs_l1": dec["abs_l1"],
        "kink_annulus_error_share": dec["annulus_share"],
        "wall_s": wall,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", default="c1,c3,gauss")
    ap.add_argument("--degrees", default="1,2,3")
    ap.add_argument("--ncells", default="16,32,64")
    ap.add_argument("--cfl", type=float, default=0.5)
    ap.add_argument("--final-time", type=float, default=1.0)
    ap.add_argument("--out", default=str(CASE_DIR / "artifacts" /
                                         "diag_regularity.json"))
    args = ap.parse_args()

    profiles = args.profiles.split(",")
    degrees = [int(v) for v in args.degrees.split(",")]
    ncells = [int(v) for v in args.ncells.split(",")]

    rows = []
    for kind in profiles:
        for p in degrees:
            for n in ncells:
                row = run_one(kind, p, n, args.cfl, args.final_time)
                rows.append(row)
                print(f"[diag] {kind} P{p} n={n} l1={row['l1_relative']:.4e} "
                      f"proj={row['l1_projection']:.4e} "
                      f"kink_share={row['kink_annulus_error_share']:.3f} "
                      f"wall={row['wall_s']:.1f}s", flush=True)

    eoc = {}
    for kind in profiles:
        eoc[kind] = {}
        for p in degrees:
            errs = {r["ncells"]: r["l1_relative"] for r in rows
                    if r["profile"] == kind and r["degree"] == p}
            intervals = {}
            for n0, n1 in zip(ncells[:-1], ncells[1:]):
                intervals[f"{n0}->{n1}"] = math.log(errs[n0] / errs[n1]) / math.log(n1 / n0)
            full = (math.log(errs[ncells[0]] / errs[ncells[-1]])
                    / math.log(ncells[-1] / ncells[0]))
            eoc[kind][f"P{p}"] = {
                "eoc_full_ladder": full,
                "intervals": intervals,
                "errors": {str(n): errs[n] for n in ncells},
            }

    payload = {
        "description": "Regularity control ladder (same solver/norm as the case): "
                       "c1=declared smooth_bump, c3=(1-(r/R)^2)^4, gauss=C-infinity",
        "params": {"cfl": args.cfl, "final_time": args.final_time,
                   "disk_radius": DISK_RADIUS, "bump_center": list(BUMP_CENTER),
                   "bump_radius": BUMP_RADIUS, "omega": OMEGA},
        "rows": rows,
        "eoc": eoc,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[diag] wrote {out}", flush=True)
    print(json.dumps({k: {kk: round(vv["eoc_full_ladder"], 3)
                          for kk, vv in v.items()} for k, v in eoc.items()}),
          flush=True)


if __name__ == "__main__":
    main()
