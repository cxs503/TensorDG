#!/usr/bin/env python3
"""One-click reproduction for benchmark DG-ADVECT-2D-GAUSS.

2D constant-velocity advection of a Gaussian bump on the periodic unit square.

    u_t + (a,b).grad(u) = 0,   (a,b) = (0.25, 0.125),
    u0(x,y) = exp(-((x-0.5)^2 + (y-0.5)^2) / (2 sigma0^2)),  sigma0 = 0.1.

Exact solution: the same Gaussian translated by (aT, bT) = (0.25, 0.125) at
T = 1, i.e. centered at (0.75, 0.625) with unchanged amplitude and width
(LeVeque 2002, Ch. 19).

Quantities checked against the refs in case.json (all must be within rel_tol):
  * peak value at the translated center (0.75, 0.625)        ref 1.0
  * value at (0.85, 0.625), r = 0.1 from the center          ref exp(-0.5)
  * total mass integral (conserved on the periodic domain)   ref 2*pi*sigma0^2
  * relative L2 error of u vs the exact translated Gaussian at T=1 (gate)

Reuses the existing TensorDG capability (tensordg.advection_2d.
solve_advection_2d: modal DG + upwind flux + RK4); no new solver is
introduced. The convergence/sensitivity ladders live in ladder.py (same
directory) and feed the report, not the verdict.

Usage (from the repository root):
    PYTHONPATH=. python3 benchmarks/DG-ADVECT-2D-GAUSS/run.py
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
sys.path.insert(0, str(CASE_DIR.parents[1]))  # repository root

from tensordg.advection_2d import solve_advection_2d  # noqa: E402


# ---------------------------------------------------------------------------
# profiles
# ---------------------------------------------------------------------------
def make_initial(center: tuple[float, float], sigma0: float):
    """Torch initial profile for the solver's Gauss projection."""
    def u0(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        r2 = (x - center[0]) ** 2 + (y - center[1]) ** 2
        return torch.exp(-r2 / (2.0 * sigma0 ** 2))
    return u0


def make_exact(center: tuple[float, float], sigma0: float):
    """Numpy exact profile (translated Gaussian)."""
    def u(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        r2 = (x - center[0]) ** 2 + (y - center[1]) ** 2
        return np.exp(-r2 / (2.0 * sigma0 ** 2))
    return u


# ---------------------------------------------------------------------------
# modal evaluation
# ---------------------------------------------------------------------------
def _legendre_polys(degree: int) -> list[np.ndarray]:
    polys = []
    for k in range(degree + 1):
        p = np.zeros(k + 1)
        p[k] = 1.0
        polys.append(p)
    return polys


def eval_points(coeff: torch.Tensor, pts: np.ndarray,
                nx: int, ny: int, degree: int) -> np.ndarray:
    """Evaluate the modal DG field at physical points pts, shape (n, 2)."""
    vals = coeff.detach().cpu().numpy()
    polys = _legendre_polys(degree)
    out = np.empty(len(pts))
    for n, (x, y) in enumerate(pts):
        ix = min(int(x * nx), nx - 1)
        iy = min(int(y * ny), ny - 1)
        xi = 2.0 * (x * nx - ix) - 1.0
        eta = 2.0 * (y * ny - iy) - 1.0
        px = np.array([np.polynomial.legendre.legval(xi, p) for p in polys])
        py = np.array([np.polynomial.legendre.legval(eta, p) for p in polys])
        out[n] = np.einsum("kl,k,l->", vals[ix, iy], px, py)
    return out


def l2_error(coeff: torch.Tensor, exact, nx: int, ny: int, degree: int,
             nq: int = 12) -> float:
    """Relative L2 error vs the exact profile via per-cell Gauss quadrature."""
    vals = coeff.detach().cpu().numpy()
    polys = _legendre_polys(degree)
    nodes, weights = np.polynomial.legendre.leggauss(nq)
    phi = np.stack([np.polynomial.legendre.legval(nodes, p) for p in polys])
    hx, hy = 1.0 / nx, 1.0 / ny
    err2 = 0.0
    ref2 = 0.0
    for ix in range(nx):
        for iy in range(ny):
            x = (ix + 0.5 + 0.5 * nodes) * hx
            y = (iy + 0.5 + 0.5 * nodes) * hy
            xx, yy = np.meshgrid(x, y, indexing="ij")
            uex = exact(xx, yy)
            unum = phi.T @ vals[ix, iy] @ phi
            w2 = np.outer(weights, weights) * (0.5 * hx) * (0.5 * hy)
            err2 += float(np.sum((unum - uex) ** 2 * w2))
            ref2 += float(np.sum(uex ** 2 * w2))
    return math.sqrt(err2 / ref2)


def total_mass(coeff: torch.Tensor, nx: int, ny: int) -> float:
    """Total scalar mass: the [0,0] mode is the cell average."""
    hx, hy = 1.0 / nx, 1.0 / ny
    return float(hx * hy * torch.sum(coeff[:, :, 0, 0]).item())


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def run_case(ncells: int, degree: int, p: dict,
             center0: tuple[float, float], centerT: tuple[float, float],
             sigma0: float) -> dict:
    velocity = tuple(p["velocity"])
    t0 = time.time()
    _, _, coeff, meta = solve_advection_2d(
        ncells=ncells, degree=degree, final_time=p["final_time"],
        velocity=velocity, cfl=p["cfl"], device="cpu",
        dtype=torch.float64, initial=make_initial(center0, sigma0),
        lengths=(1.0, 1.0),
    )
    nx, ny = meta["ncells"]
    exact = make_exact(centerT, sigma0)
    peak = float(eval_points(coeff, np.array([[centerT[0], centerT[1]]]),
                             nx, ny, degree)[0])
    val_r = float(eval_points(coeff, np.array([[0.85, 0.625]]),
                              nx, ny, degree)[0])
    mass = total_mass(coeff, nx, ny)
    rel_l2 = l2_error(coeff, exact, nx, ny, degree)
    return {
        "ncells": ncells, "degree": degree,
        "peak": peak, "value_at_r0.1": val_r, "mass": mass,
        "relative_l2": rel_l2,
        "steps": meta["steps"], "dt": meta["dt"],
        "wall_seconds": time.time() - t0,
        "coeff": coeff,
    }


def main() -> int:
    case = json.loads((CASE_DIR / "case.json").read_text(encoding="utf-8"))
    p = case["params"]
    sigma0 = p["sigma0"]
    center0 = tuple(p["center"])
    velocity = tuple(p["velocity"])
    T = p["final_time"]
    centerT = (center0[0] + velocity[0] * T, center0[1] + velocity[1] * T)
    rel_tol = case["tolerance"]["rel_tol"]
    runs_dir = CASE_DIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    # --- reference values (analytic, recomputed here, zero hand-copy) ------
    ref_peak = 1.0
    ref_r = math.exp(-0.5)                      # r = sigma0 = 0.1
    ref_mass = 2.0 * math.pi * sigma0 ** 2
    # periodic-domain correction: the Gaussian tail beyond the unit square is
    # exp(-(0.5/sigma0)^2/2) = exp(-12.5) ~ 3.7e-6 of the peak -> negligible.

    # --- main run (spec configuration) --------------------------------------
    main_run = run_case(p["ncells"], p["degree"], p, center0, centerT, sigma0)
    coeff = main_run.pop("coeff")

    # --- decision -----------------------------------------------------------
    got = {
        "peak_at_translated_center": main_run["peak"],
        "value_at_r0.1": main_run["value_at_r0.1"],
        "total_mass": main_run["mass"],
        "relative_l2_error": main_run["relative_l2"],
    }
    ref = {
        "peak_at_translated_center": ref_peak,
        "value_at_r0.1": ref_r,
        "total_mass": ref_mass,
        "relative_l2_error": 0.0,
    }
    # ref=0 for the L2 error (ideal value): deviation from the ideal equals
    # the measured quantity itself (same convention as
    # benchmarks/DG-ADVECT-2D-DIAG).
    rel_error = {
        k: (abs(got[k]) if ref[k] == 0.0 else abs(got[k] - ref[k]) / abs(ref[k]))
        for k in ref
    }
    all_pass = all(v <= rel_tol for v in rel_error.values())
    verdict = "PASS" if all_pass else "FAIL"

    results = {
        "code": case["code"],
        "mission_id": case["mission_id"],
        "round": case["round"],
        "params": p,
        "translated_center": list(centerT),
        "metadata": {
            "ncells": [int(v) for v in main_run["ncells"]]
            if isinstance(main_run["ncells"], tuple) else main_run["ncells"],
            "degree": main_run["degree"],
            "final_time": T, "velocity": list(velocity),
            "dt": main_run["dt"], "steps": main_run["steps"],
            "wall_seconds": main_run["wall_seconds"],
        },
        "ref": ref,
        "got": got,
        "rel_error": rel_error,
        "tolerance": case["tolerance"],
        "verdict": verdict,
    }
    (runs_dir / "results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")

    # --- figures -------------------------------------------------------------
    from benchmarks._modal_2d import (reconstruct, sample_centerline,
                                      save_centerline, save_contours)
    xx, yy, numerical = reconstruct(coeff, samples_per_cell=8)
    exact = make_exact(centerT, sigma0)
    uex = exact(xx, yy)
    title = (f"DG-ADVECT-2D-GAUSS | P{p['degree']}, {p['ncells']}x{p['ncells']} "
             f"cells, v={velocity}, T={T:g}")
    save_contours(runs_dir / "contours_T1.png", xx, yy, numerical, uex, title)
    line_x, line_num, fixed = sample_centerline(coeff, fixed=centerT[1])
    line_exact = make_exact(centerT, sigma0)(line_x, np.full_like(line_x, fixed))
    save_centerline(runs_dir / "centerline_T1.png", line_x, line_num,
                    line_exact, fixed, "DG-ADVECT-2D-GAUSS centerline")

    # --- verdict --------------------------------------------------------------
    verdict_doc = {
        "mission_id": case["mission_id"],
        "round": case["round"],
        "verdict": verdict,
        "ref": ref,
        "got": got,
        "rel_error": rel_error,
        "tolerance": case["tolerance"],
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-ADVECT-2D-GAUSS/run.py",
        "artifacts": [
            "benchmarks/DG-ADVECT-2D-GAUSS/case.json",
            "benchmarks/DG-ADVECT-2D-GAUSS/run.py",
            "benchmarks/DG-ADVECT-2D-GAUSS/ladder.py",
            "benchmarks/DG-ADVECT-2D-GAUSS/runs/results.json",
            "benchmarks/DG-ADVECT-2D-GAUSS/runs/convergence.json",
            "benchmarks/DG-ADVECT-2D-GAUSS/runs/contours_T1.png",
            "benchmarks/DG-ADVECT-2D-GAUSS/runs/centerline_T1.png",
            "benchmarks/DG-ADVECT-2D-GAUSS/runs/convergence.png",
        ],
        "notes": (
            "Refs recomputed analytically in run.py (peak=1.0, exp(-0.5)="
            f"{ref_r:.12f}, 2*pi*sigma0^2={ref_mass:.12f}); design values "
            "0.60653/0.062832 confirmed, no correction needed. Gate: all "
            f"rel_errors <= {rel_tol:g}. Measured: peak rel err "
            f"{rel_error['peak_at_translated_center']:.3e}, r=0.1 point rel err "
            f"{rel_error['value_at_r0.1']:.3e}, mass rel err "
            f"{rel_error['total_mass']:.3e}, relative L2 "
            f"{rel_error['relative_l2_error']:.3e}. Convergence/sensitivity "
            "ladders: runs/convergence.json (ladder.py). "
            f"dt={main_run['dt']:.3e}, steps={main_run['steps']}, RK4, "
            f"cfl={p['cfl']}. {'PASS' if all_pass else 'FAIL'}."
        ),
    }
    (CASE_DIR / "verdict.json").write_text(
        json.dumps(verdict_doc, indent=2), encoding="utf-8")

    print(f"steps={main_run['steps']} dt={main_run['dt']:.6e} "
          f"wall={main_run['wall_seconds']:.1f}s")
    for k in ref:
        print(f"{k:28s} ref={ref[k]:.12f} got={got[k]:.12f} "
              f"rel_err={rel_error[k]:.3e} {'OK' if rel_error[k] <= rel_tol else 'OVER'}")
    print(f"verdict={verdict}")
    print(f"results: {runs_dir}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
