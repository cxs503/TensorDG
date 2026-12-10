#!/usr/bin/env python3
"""One-click reproduction for benchmark DG-ADVECT-2D-CONV-ORDER.

2D constant-velocity linear advection on the periodic unit square:

    u_t + a_x u_x + a_y u_y = 0,   (a_x, a_y) = (1.0, -0.5),
    u0(x, y) = sin(2*pi*x) + cos(2*pi*y).

Exact (manufactured) solution: the initial profile translated along the
characteristics,

    u(x, y, t) = u0(x - a_x t, y - a_y t)
                = sin(2*pi*(x - t)) + cos(2*pi*(y + 0.5 t)).

Note: the design spec's "physics" line wrote sin(2*pi*(x+t)) + cos(2*pi*(y-0.5t)),
which is the translation for velocity (-1, +0.5), i.e. the sign-flipped
velocity. The spec's own ``velocity`` parameter (1.0, -0.5) is taken as
authoritative; the convergence order is identical for either sign.

Quantities checked against the refs in case.json (all must be within rel_tol):
  * EOC for P1  ref 2.0   (Kuzmin 2010, Thm 2.1: EOC = p+1)
  * EOC for P2  ref 3.0
  * EOC for P3  ref 4.0

The EOC for a degree is the log-log slope of the relative L2 error over the
whole mesh ladder (8 -> 64 cells); per-interval slopes are reported as well.
The relative L2 error is computed by the solver-native
``tensordg.advection_2d.error_2d`` (Gauss-quadrature L2 norm against the
exact translated profile), so no ad-hoc error code is introduced.

Reuses the existing TensorDG capability (tensordg.advection_2d.
solve_advection_2d: modal DG + upwind flux + RK4); no new solver is
introduced.

Usage (from the repository root):
    PYTHONPATH=. python3 benchmarks/DG-ADVECT-2D-CONV-ORDER/run.py \
        --degrees 1,2,3 --ncells 8,16,32,64 \
        --json benchmarks/DG-ADVECT-2D-CONV-ORDER/results.json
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

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))  # repository root

from tensordg.advection_2d import solve_advection_2d, error_2d  # noqa: E402

VELOCITY = (1.0, -0.5)
LENGTHS = (1.0, 1.0)
FINAL_TIME = 1.0
CFL = 0.5
REL_TOL = 0.075
ABS_TOL_SPEC = 0.15  # spec's alternative criterion: |EOC - (p+1)| <= 0.15
MISSION_ID = 31266
ROUND = 1


def make_initial():
    """Torch initial profile for the solver's Gauss projection."""
    def u0(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.sin(2.0 * math.pi * x) + torch.cos(2.0 * math.pi * y)
    return u0


def run_ladder(degrees: list[int], ncells: list[int]) -> dict:
    """Run the mesh ladder for the given degrees; return raw per-run rows."""
    u0 = make_initial()
    rows = []
    for p in degrees:
        for n in ncells:
            t0 = time.time()
            x, y, coeff, meta = solve_advection_2d(
                ncells=n,
                degree=p,
                final_time=FINAL_TIME,
                velocity=VELOCITY,
                cfl=CFL,
                device="cpu",
                dtype=torch.float64,
                initial=u0,
                lengths=LENGTHS,
            )
            err = error_2d(
                x, y, coeff, FINAL_TIME, VELOCITY,
                initial=u0, lengths=LENGTHS,
            )
            rows.append({
                "degree": p,
                "ncells": n,
                "h": 1.0 / n,
                "relative_l2": err["relative_l2"],
                "absolute_l2": err["absolute_l2"],
                "exact_l2": err["exact_l2"],
                "steps": meta["steps"],
                "dt": meta["dt"],
                "wall_s": time.time() - t0,
            })
    return {"rows": rows}


def eoc_table(rows: list[dict], degrees: list[int], ncells: list[int]) -> dict:
    """Per-interval and overall log-log slopes per degree."""
    out = {}
    for p in degrees:
        errs = {r["ncells"]: r["relative_l2"] for r in rows if r["degree"] == p}
        intervals = {}
        for i in range(len(ncells) - 1):
            n0, n1 = ncells[i], ncells[i + 1]
            intervals[f"{n0}->{n1}"] = (
                math.log(errs[n0] / errs[n1]) / math.log(n1 / n0)
            )
        overall = (
            math.log(errs[ncells[0]] / errs[ncells[-1]])
            / math.log(ncells[-1] / ncells[0])
        )
        out[f"P{p}"] = {"intervals": intervals, "overall": overall}
    return out


def make_figure(results: dict, out_png: Path) -> None:
    """Log-log convergence ladder + field snapshot (numerical vs exact)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = results["rows"]
    eocs = results["eoc"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    colors = {1: "tab:blue", 2: "tab:orange", 3: "tab:green"}
    for p in sorted({r["degree"] for r in rows}):
        pts = sorted((r["h"], r["relative_l2"]) for r in rows if r["degree"] == p)
        hs = [q[0] for q in pts]
        es = [q[1] for q in pts]
        ax1.loglog(hs, es, "o-", color=colors[p],
                   label=f"P{p} (EOC {eocs[f'P{p}']['overall']:.2f})")
        # reference design-order slope through the finest point
        h0, e0 = hs[-1], es[-1]
        ax1.loglog([h0, 1.0 / 8], [e0, e0 * (h0 * 8) ** (p + 1)],
                   "--", color=colors[p], alpha=0.45)
    ax1.set_xlabel("cell size h = 1/n")
    ax1.set_ylabel("relative L2 error at t = 1.0")
    ax1.set_title("Convergence ladder, a = (1.0, -0.5), CFL 0.5, RK4\n"
                  "(dashed: design-order slope p+1)")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend()

    # field snapshot: P2 on 32x32 at t=1, numerical vs exact
    n, p = 32, 2
    u0 = make_initial()
    x, y, coeff, _ = solve_advection_2d(
        ncells=n, degree=p, final_time=FINAL_TIME, velocity=VELOCITY,
        cfl=CFL, device="cpu", dtype=torch.float64, initial=u0,
        lengths=LENGTHS,
    )
    nq = max(2 * p + 4, 6)
    nodes_np, weights_np = np.polynomial.legendre.leggauss(nq)
    nodes = torch.as_tensor(nodes_np, dtype=torch.float64)
    basis = []
    for k in range(p + 1):
        poly = np.zeros(k + 1)
        poly[k] = 1.0
        basis.append(torch.as_tensor(
            np.polynomial.legendre.legval(nodes_np, poly), dtype=torch.float64))
    phi = torch.stack(basis, dim=1)
    num = torch.einsum("xykl,qk,rl->xyqr", coeff, phi, phi)
    hx = hy = 1.0 / n
    xc = x[:, None, None, None] + 0.5 * hx * nodes[None, None, :, None]
    yc = y[None, :, None, None] + 0.5 * hy * nodes[None, None, None, :]
    ax, ay = VELOCITY
    exact = torch.sin(2 * math.pi * (xc - ax * FINAL_TIME)) \
        + torch.cos(2 * math.pi * (yc - ay * FINAL_TIME))
    num_np = num.detach().cpu().numpy()
    ex_np = exact.detach().cpu().numpy()
    # axis i = ix*nq+qx (x points), axis j = iy*nq+qy (y points)
    x1d = xc.cpu().numpy().reshape(n, nq).reshape(n * nq)
    y1d = yc.cpu().numpy().reshape(n, nq).reshape(n * nq)
    X = np.repeat(x1d, n * nq).reshape(n * nq, n * nq)
    Y = np.tile(y1d, (n * nq, 1))
    ax2.contourf(X, Y, num_np.reshape(n * nq, n * nq), levels=18,
                 cmap="viridis", alpha=0.85)
    cs = ax2.contour(X, Y, ex_np.reshape(n * nq, n * nq), levels=18,
                     colors="red", linewidths=0.7)
    ax2.clabel(cs, inline=True, fontsize=6)
    ax2.set_title("t = 1.0, P2, 32x32: numerical (fill) vs exact (red contours)")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)

    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def finalize(results: dict, out_json: Path, fig_path: Path) -> dict:
    """Attach EOC/verdict quantities, write results.json + verdict.json + figure."""
    degrees = sorted({r["degree"] for r in results["rows"]})
    ncells = sorted({r["ncells"] for r in results["rows"]})
    results["eoc"] = eoc_table(results["rows"], degrees, ncells)
    results["params"] = {
        "velocity": list(VELOCITY),
        "cfl": CFL,
        "final_time": FINAL_TIME,
        "profile": "sin(2*pi*x) + cos(2*pi*y)",
        "domain": "unit square, periodic",
        "solver": "tensordg.advection_2d.solve_advection_2d (modal DG, upwind, RK4)",
        "dtype": "float64",
    }

    ref = {f"P{p}": float(p + 1) for p in degrees}
    got = {f"P{p}": results["eoc"][f"P{p}"]["overall"] for p in degrees}
    rel_error = {k: abs(got[k] - ref[k]) / abs(ref[k]) for k in ref}
    abs_dev = {k: abs(got[k] - ref[k]) for k in ref}
    verdict = all(v <= REL_TOL for v in rel_error.values())
    results["ref"] = ref
    results["got"] = got
    results["rel_error"] = rel_error
    results["abs_dev_spec015"] = abs_dev
    results["verdict"] = "PASS" if verdict else "FAIL"

    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2))

    fig_path = Path(fig_path)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    make_figure(results, fig_path)

    v = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": results["verdict"],
        "ref": ref,
        "got": got,
        "rel_error": rel_error,
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "EOC within rel_tol (relative) of design order p+1 per degree; "
                        "spec alternative |EOC-(p+1)|<=0.15 also reported in abs_dev_spec015",
        },
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-ADVECT-2D-CONV-ORDER/run.py "
                     "--degrees 1,2,3 --ncells 8,16,32,64 "
                     "--json benchmarks/DG-ADVECT-2D-CONV-ORDER/results.json",
        "artifacts": [
            "benchmarks/DG-ADVECT-2D-CONV-ORDER/results.json",
            "benchmarks/DG-ADVECT-2D-CONV-ORDER/figures/convergence.png",
        ],
        "notes": "",
    }
    (CASE_DIR / "verdict.json").write_text(json.dumps(v, indent=2))
    return v


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--degrees", default="1,2,3")
    ap.add_argument("--ncells", default="8,16,32,64")
    ap.add_argument("--json", default=str(CASE_DIR / "results.json"))
    ap.add_argument("--figure", default=str(CASE_DIR / "figures" / "convergence.png"))
    args = ap.parse_args()

    degrees = [int(v) for v in args.degrees.split(",")]
    ncells = [int(v) for v in args.ncells.split(",")]

    t_start = time.time()
    results = run_ladder(degrees, ncells)
    results["wall_s_total"] = time.time() - t_start
    v = finalize(results, Path(args.json), Path(args.figure))

    print(json.dumps({
        "verdict": v["verdict"],
        "ref": v["ref"],
        "got": {k: round(x, 4) for k, x in v["got"].items()},
        "rel_error": {k: round(x, 5) for k, x in v["rel_error"].items()},
        "wall_s": round(results["wall_s_total"], 1),
    }, indent=2))
    return 0 if v["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
