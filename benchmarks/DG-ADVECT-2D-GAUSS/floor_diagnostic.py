#!/usr/bin/env python3
"""Cross-check the L2 error two independent ways:

1. Fine uniform grid (2048x2048) summation vs the per-cell Gauss quadrature
   used in run.py -- confirms the number is not a quadrature artifact.
2. L2 error at T = 0.25 / 0.5 / 0.75 / 1.0 -- if it grows ~linearly with T
   the floor is upwind-flux numerical diffusion; if flat in T it is not.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))
sys.path.insert(0, str(CASE_DIR))

from tensordg.advection_2d import solve_advection_2d  # noqa: E402
from run import make_exact, make_initial, l2_error, eval_points  # noqa: E402


def fine_grid_l2(coeff, exact, n=2048):
    """Relative L2 via fine uniform grid (independent of per-cell Gauss)."""
    vals = coeff.detach().cpu().numpy()
    nx, ny, modes, _ = vals.shape
    polys = []
    for k in range(modes):
        p = np.zeros(k + 1)
        p[k] = 1.0
        polys.append(p)
    x = (np.arange(n) + 0.5) / n
    y = (np.arange(n) + 0.5) / n
    xx, yy = np.meshgrid(x, y, indexing="ij")
    ix = np.minimum((xx * nx).astype(int), nx - 1)
    iy = np.minimum((yy * ny).astype(int), ny - 1)
    xi = 2.0 * (xx * nx - ix) - 1.0
    eta = 2.0 * (yy * ny - iy) - 1.0
    px = np.stack([np.polynomial.legendre.legval(xi, p) for p in polys], axis=-1)
    py = np.stack([np.polynomial.legendre.legval(eta, p) for p in polys], axis=-1)
    unum = np.einsum("xykl,xyk,xyl->xy", vals[ix, iy], px, py)
    uex = exact(xx, yy)
    dA = (1.0 / n) ** 2
    err2 = float(np.sum((unum - uex) ** 2) * dA)
    ref2 = float(np.sum(uex ** 2) * dA)
    return math.sqrt(err2 / ref2)


def main() -> int:
    case = json.loads((CASE_DIR / "case.json").read_text(encoding="utf-8"))
    p = case["params"]
    sigma0 = p["sigma0"]
    center0 = tuple(p["center"])
    velocity = tuple(p["velocity"])
    runs_dir = CASE_DIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    out = {}
    # --- (1) fine-grid cross-check at T=1.0 --------------------------------
    T = p["final_time"]
    centerT = (center0[0] + velocity[0] * T, center0[1] + velocity[1] * T)
    exact = make_exact(centerT, sigma0)
    _, _, coeff, meta = solve_advection_2d(
        ncells=p["ncells"], degree=p["degree"], final_time=T,
        velocity=velocity, cfl=p["cfl"], device="cpu",
        dtype=torch.float64, initial=make_initial(center0, sigma0),
        lengths=(1.0, 1.0),
    )
    nx, ny = meta["ncells"]
    gauss_l2 = l2_error(coeff, exact, nx, ny, p["degree"])
    fg_l2 = fine_grid_l2(coeff, exact)
    out["crosscheck_T1"] = {
        "per_cell_gauss_l2": gauss_l2, "fine_grid_2048_l2": fg_l2,
    }
    print(f"cross-check T=1: gauss={gauss_l2:.8e}  finegrid={fg_l2:.8e}")

    # --- (2) time dependence -------------------------------------------------
    rows = []
    for Tq in (0.25, 0.5, 0.75, 1.0):
        cT = (center0[0] + velocity[0] * Tq, center0[1] + velocity[1] * Tq)
        exq = make_exact(cT, sigma0)
        t0 = time.time()
        _, _, cq, mq = solve_advection_2d(
            ncells=p["ncells"], degree=p["degree"], final_time=Tq,
            velocity=velocity, cfl=p["cfl"], device="cpu",
            dtype=torch.float64, initial=make_initial(center0, sigma0),
            lengths=(1.0, 1.0),
        )
        l2q = l2_error(cq, exq, nx, ny, p["degree"])
        rows.append({"T": Tq, "relative_l2": l2q,
                     "wall_seconds": time.time() - t0})
        print(f"T={Tq:4.2f}  rel_l2={l2q:.6e}  wall={time.time()-t0:.1f}s")
    out["time_dependence"] = rows

    out_path = runs_dir / "floor_diagnostic.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
