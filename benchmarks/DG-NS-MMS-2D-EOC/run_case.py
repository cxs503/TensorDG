#!/usr/bin/env python3
"""Run one MMS case for DG-NS-MMS-2D-EOC and save its result (shard runner).

Each invocation runs a single ``(degree, ncells)`` manufactured-solution case
in a *fresh* process and writes the primitive-field L2 errors plus the
conserved-field errors to ``benchmarks/DG-NS-MMS-2D-EOC/shards/d{degree}_n{ncells}.json``.

Why a shard runner: the monolithic ``run.py`` (all degrees on one ladder in a
single process) has been observed to trigger glibc heap corruption
("free(): corrupted unsorted chunks" / "double free or corruption") on the
cluster nodes after several ``order_case`` + ``primitive_l2_errors`` calls,
while every individual case runs cleanly in a fresh process.  The shard runner
keeps each case isolated; ``combine.py`` assembles the EOC ladder and verdict
from the shard files.

Usage (from the repo root)::

    PYTHONPATH=. python3 benchmarks/DG-NS-MMS-2D-EOC/run_case.py --degree 1 --ncells 32
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

torch.set_num_threads(2)
os.environ.setdefault("OMP_NUM_THREADS", "2")

from benchmarks.verify_ns_mms_order import (  # noqa: E402
    l2_error,
    order_case,
    quadrature_coordinates,
)
from tensordg.euler_dg_2d import legendre_operators  # noqa: E402
from tensordg.mms_ns_2d import GAMMA, mms_primitives  # noqa: E402

PRIMITIVE_FIELDS = ("u", "v", "p")
SHARD_DIR = os.path.join(HERE, "shards")


def primitive_at_quad(case):
    """Primitive fields (u, v, p) at the quadrature nodes from the conserved state."""
    at_quad = case["at_quad"]  # (nx, ny, kx, ky, 4): rho, rho u, rho v, E
    rho = at_quad[..., 0].clamp_min(1e-12)
    u = at_quad[..., 1] / rho
    v = at_quad[..., 2] / rho
    p = (GAMMA - 1.0) * (at_quad[..., 3] - 0.5 * rho * (u * u + v * v))
    return torch.stack((u, v, p), dim=-1)


def primitive_exact(case):
    """Exact primitive fields (u, v, p) at the quadrature nodes."""
    xq, yq, _dx, _dy = quadrature_coordinates(
        case["ncells"], case["degree"], case["quadrature"]
    )
    rho, u, v, p = mms_primitives(
        xq, yq, torch.tensor(case["final_time"], dtype=torch.float64)
    )
    return torch.stack((u, v, p), dim=-1)


def primitive_l2_errors(case):
    """L2 error of each primitive field (u, v, p) vs the exact manufactured state."""
    weights = case["weights"].double()
    dx, dy = case["dxdy"]
    num = primitive_at_quad(case)
    exact = primitive_exact(case)
    out = {}

    def _l2(numerical, exact):
        diff = numerical - exact
        w = weights.double()
        cell_weight = (w.view(-1, 1) * w.view(1, -1)) * (0.25 * dx * dy)
        weight = cell_weight.view(1, 1, *cell_weight.shape)
        err_sq = (diff ** 2 * weight).sum()
        ref_sq = (exact ** 2 * weight).sum()
        return float(torch.sqrt(err_sq)), float(torch.sqrt(ref_sq))

    for i, name in enumerate(PRIMITIVE_FIELDS):
        err, ref = _l2(num[..., i], exact[..., i])
        out[name] = {"l2": err, "relative_l2": err / ref}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree", type=int, required=True)
    parser.add_argument("--ncells", type=int, required=True)
    parser.add_argument("--t", type=float, default=0.1)
    args = parser.parse_args()

    os.makedirs(SHARD_DIR, exist_ok=True)
    t0 = time.time()
    c = order_case(args.degree, args.ncells, final_time=args.t)
    c["final_time"] = args.t
    c["primitive_errors"] = primitive_l2_errors(c)
    wall = time.time() - t0

    record = {
        "degree": args.degree,
        "ncells": args.ncells,
        "final_time": args.t,
        "quadrature": c["quadrature"],
        "steps": c["steps"],
        "diffusive_steps": c["diffusive_steps"],
        "dt": c["dt"],
        "wall_seconds": round(wall, 2),
        "errors": c["errors"],
        "primitive_errors": c["primitive_errors"],
    }
    path = os.path.join(SHARD_DIR, f"d{args.degree}_n{args.ncells}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)
    print(f"d{args.degree}_n{args.ncells} steps={c['steps']} wall={wall:.1f}s | "
          + " ".join(f"{f}:{c['primitive_errors'][f]['relative_l2']:.3e}"
                     for f in PRIMITIVE_FIELDS), flush=True)
    print(f"written: {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
