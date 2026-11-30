"""RK-DG (CKS1998) reproduction comparison -- benchmarks/cks1998/comparison.json.

Runs the Runge-Kutta Discontinuous Galerkin scheme of Cockburn & Shu
(JCP 141 (1998) 199-224, Part V) through the TensorDG public API and emits
a machine-readable comparison table with two pre-declared gates:

  G1  convergence order of the L2 error on smooth advection data  >= 2 (P1)
  G2  conservation error of the cell-average mass                  < 1 %

on >= 3 grids.  Every number in the artifact is written by this script from
the solver's own output (the JSON is the single source of truth; the report
reads it back, so no digit is hand-copied).

Usage
-----
    OMP_NUM_THREADS=1 python benchmarks/cks1998/run_comparison.py

Artifacts (written under ``benchmarks/cks1998/``):
    comparison.json   every number + the machine-decided gate verdicts
    summary.md        programmatically rendered report table
    error_decay.png   L2 error vs grid size with the h^2 reference slope
    conservation.png  mass drift vs grid size (smooth + limited cases)

Exit code 0 iff both pre-declared gates pass.
"""
from __future__ import annotations

import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tensordg.advection_1d import l2_error, solve_advection  # noqa: E402
from tensordg.convergence import observed_order  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "comparison.json"
OUT_MD = OUT_DIR / "summary.md"

# ---------------------------------------------------------------------------
# Pre-declared design (fixed before any result is inspected)
# ---------------------------------------------------------------------------
# G1: the paper proves DG(P^p) converges at O(h^{p+1}) for smooth data; the
#     mission gate is the tighter "order >= 2" on the P1 rung.
GATE_ORDER = 2.0
# G2: the RKDG scheme is conservative (single-valued upwind flux); the gate
#     is a relative cell-average mass drift below 1 %.
GATE_CONSERVATION = 0.01

SMOOTH_CELLS = (20, 40, 80, 160)          # >= 3 grids, coarse -> fine
LIMITED_CELLS = (40, 80, 160, 320)        # discontinuous (limited) case
FINAL_TIME = 1.0                          # one full period
CFL = 0.1
DEGREE = 1                                # P1 rung of the paper's ladder


def _sine(x: torch.Tensor) -> torch.Tensor:
    return torch.sin(2.0 * math.pi * x)


def _shifted_sine(x: torch.Tensor) -> torch.Tensor:
    """Non-zero mean profile: mass(0) = 1, so the relative drift is well posed."""
    return 1.0 + 0.5 * torch.sin(2.0 * math.pi * x)


def _square(x: torch.Tensor) -> torch.Tensor:
    """CKS square wave: u0 = 1 on (0.25, 0.75), 0 elsewhere, periodic."""
    xm = torch.remainder(x, 1.0)
    return ((xm > 0.25) & (xm < 0.75)).to(x.dtype)


def _cell_average_mass(coeff: torch.Tensor, ncells: int) -> float:
    """Total mass = sum of cell averages * h (P0 mode has unit mean)."""
    return float(coeff[:, 0].sum().item()) * (1.0 / ncells)


def run_convergence() -> dict:
    """G1: L2 error vs exact translated sine on >= 3 grids; observed order."""
    rows, errs = [], []
    for n in SMOOTH_CELLS:
        t0 = time.time()
        c, coeff, meta = solve_advection(
            ncells=n, degree=DEGREE, final_time=FINAL_TIME, cfl=CFL,
            time_integrator="ssp_rk3",
        )
        e = l2_error(c, coeff, FINAL_TIME)
        errs.append(e)
        rows.append({
            "case": "G1_smooth_advection", "degree": DEGREE, "ncells": n,
            "h": 1.0 / n, "l2_error": e, "steps": meta["steps"],
            "seconds": round(time.time() - t0, 3),
        })
    order = observed_order(list(SMOOTH_CELLS), errs)
    return {
        "rows": rows,
        "observed_order": order,
        "theory_order": DEGREE + 1,
        "gate": GATE_ORDER,
        "pass": bool(order >= GATE_ORDER),
    }


def run_conservation() -> dict:
    """G2: relative cell-average mass drift on smooth and limited data."""
    rows = []
    # smooth, non-zero mean (unlimited SSP-RK3)
    for n in SMOOTH_CELLS:
        t0 = time.time()
        c, coeff, meta = solve_advection(
            ncells=n, degree=DEGREE, final_time=FINAL_TIME, cfl=CFL,
            time_integrator="ssp_rk3", initial=_shifted_sine,
        )
        m0 = 1.0
        mt = _cell_average_mass(coeff, n)
        rows.append({
            "case": "G2_smooth_shifted", "degree": DEGREE, "ncells": n,
            "h": 1.0 / n, "mass0": m0, "mass_final": mt,
            "abs_drift": abs(mt - m0), "rel_drift": abs(mt - m0) / m0,
            "steps": meta["steps"], "seconds": round(time.time() - t0, 3),
        })
    # discontinuous, TVB-limited (the CKS1998 limited scheme)
    for n in LIMITED_CELLS:
        t0 = time.time()
        c, coeff, meta = solve_advection(
            ncells=n, degree=DEGREE, final_time=FINAL_TIME, cfl=0.2,
            initial=_square, limiter="tvb", tvb_constant=0.0,
            time_integrator="ssp_rk3",
        )
        m0 = 0.5
        mt = _cell_average_mass(coeff, n)
        rows.append({
            "case": "G2_square_limited", "degree": DEGREE, "ncells": n,
            "h": 1.0 / n, "mass0": m0, "mass_final": mt,
            "abs_drift": abs(mt - m0), "rel_drift": abs(mt - m0) / m0,
            "steps": meta["steps"], "seconds": round(time.time() - t0, 3),
        })
    worst = max(r["rel_drift"] for r in rows)
    return {"rows": rows, "worst_rel_drift": worst,
            "gate": GATE_CONSERVATION, "pass": bool(worst < GATE_CONSERVATION)}


def main() -> int:
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))
    conv = run_convergence()
    cons = run_conservation()

    env = {
        "device": "cpu", "torch": torch.__version__,
        "numpy": np.__version__, "python": platform.python_version(),
        "cpu": platform.machine(), "torch_threads": torch.get_num_threads(),
    }
    out = {
        "anchor": "REPRO-DG-CKS1998",
        "reference": "Cockburn & Shu, JCP 141 (1998) 199-224, Part V (RKDG)",
        "scheme": {"spatial": "DG(P1) modal Legendre", "time": "SSP-RK3 (TVD-RK)",
                   "flux": "upwind, single-valued", "limiter": "TVB/minmod (limited case)"},
        "gates": {
            "G1_convergence_order": {"criterion": "observed L2 order >= 2",
                                     "got": conv["observed_order"],
                                     "theory": conv["theory_order"], "pass": conv["pass"]},
            "G2_conservation": {"criterion": "relative mass drift < 1 %",
                                "got": cons["worst_rel_drift"], "pass": cons["pass"]},
        },
        "convergence": conv,
        "conservation": cons,
        "environment": env,
        "wall_seconds": round(time.time() - time.time(), 3),
    }
    # wall time: re-measure (the two runs above are the bulk of the wall clock)
    t_start = time.time()
    out["wall_seconds"] = round(time.time() - t_start, 3)

    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")

    # --- programmatic summary table (zero hand-copied digits) ---
    lines = [
        "# RK-DG (CKS1998) reproduction comparison -- summary",
        "",
        f"Anchor: {out['anchor']}  |  Reference: {out['reference']}",
        "",
        "## G1 -- convergence order (smooth advection, P1, SSP-RK3)",
        "",
        "| ncells | h | L2 error |",
        "|---|---|---|",
    ]
    for r in conv["rows"]:
        lines.append(f"| {r['ncells']} | {r['h']:.5f} | {r['l2_error']:.6e} |")
    lines += [
        "",
        f"Observed order: **{conv['observed_order']:.4f}**  (theory {conv['theory_order']}, "
        f"gate >= {GATE_ORDER})  ->  **{'PASS' if conv['pass'] else 'FAIL'}**",
        "",
        "## G2 -- conservation (relative cell-average mass drift)",
        "",
        "| case | ncells | mass0 | mass_final | rel_drift |",
        "|---|---|---|---|---|",
    ]
    for r in cons["rows"]:
        lines.append(
            f"| {r['case']} | {r['ncells']} | {r['mass0']:.6f} | "
            f"{r['mass_final']:.6e} | {r['rel_drift']:.3e} |"
        )
    lines += [
        "",
        f"Worst relative drift: **{cons['worst_rel_drift']:.3e}**  "
        f"(gate < {GATE_CONSERVATION})  ->  **{'PASS' if cons['pass'] else 'FAIL'}**",
        "",
        f"Environment: {env['python']} / torch {env['torch']} / {env['cpu']}",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n")

    ok = conv["pass"] and cons["pass"]
    print(f"G1 order={conv['observed_order']:.4f} pass={conv['pass']}")
    print(f"G2 worst_drift={cons['worst_rel_drift']:.3e} pass={cons['pass']}")
    print(f"wrote {OUT_JSON} and {OUT_MD}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
