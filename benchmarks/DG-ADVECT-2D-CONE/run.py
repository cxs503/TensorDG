#!/usr/bin/env python3
"""DG-ADVECT-2D-CONE -- one-click reproduction entry.

LeVeque 2002, *Finite Volume Methods for Hyperbolic Problems*, Ch. 19
(DOI 10.1017/cbo9780511791253): C0 cone (linear ramp, derivative-discontinuous
at the peak and at the support boundary) advected by rigid rotation on the
periodic unit square.  The cone is axisymmetric about the rotation centre
(0.5, 0.5) and the velocity is ``a = 2*pi*(-(y-0.5), (x-0.5))`` (omega=2*pi,
period T=1), so every characteristic is a closed circle and the exact solution
is stationary: ``u(T=1) = u(0)`` identically (self-anchored reference).

This entry reuses the existing TensorDG machinery end to end:
  * solver:   tensordg.advection_2d_var.DGAdvection2D (DG + upwind flux + RK4)
  * profile:  tensordg.advection_2d_var.cone_profile (already implemented)
  * velocity: tensordg.advection_2d_var.solid_body_rotation
  * exact:    tensordg.advection_2d_var.rotated_profile

Outputs (default: this directory / runs/):
  results.json   metric + provenance (machine-readable verdict inputs)
  fields.npz     initial / final / exact nodal fields + node coordinates

Usage:
  PYTHONPATH=. python3 benchmarks/DG-ADVECT-2D-CONE/run.py
  PYTHONPATH=. python3 benchmarks/DG-ADVECT-2D-CONE/run.py --cells 50 --outdir runs/n50
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tensordg.advection_2d_var import (  # noqa: E402
    DGAdvection2D,
    cone_profile,
    rotated_profile,
    solid_body_rotation,
)

# ---------------------------------------------------------------------------
# Case constants -- declared configuration (do not tune).
# ---------------------------------------------------------------------------
OMEGA = 2.0 * math.pi            # period T = 1
CENTER = (0.5, 0.5)              # rotation centre == cone centre
CONE_RADIUS = 0.15
FINAL_TIME = 1.0                 # exactly one revolution
CFL = 0.5
NCELLS, DEGREE = 100, 2          # declared configuration
DISK_RADIUS = 0.45               # cross-comparison mask (COSBELL sibling convention)


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True,
            stderr=subprocess.DEVNULL).strip()
    except Exception:                                    # pragma: no cover
        return "unknown"


def run_case(ncells: int = NCELLS, degree: int = DEGREE, cfl: float = CFL,
             final_time: float = FINAL_TIME,
             dtype: torch.dtype = torch.float64,
             dump_fields: Path | None = None) -> dict:
    """Run one configuration and return the metric block."""
    profile = lambda x, y, t=0.0: cone_profile(  # noqa: E731
        x, y, t, center=CENTER, radius=CONE_RADIUS)
    velocity = solid_body_rotation(OMEGA, CENTER)
    exact = rotated_profile(profile, OMEGA, CENTER)

    solver = DGAdvection2D(degree=degree, ncells=ncells, dtype=dtype)
    coeff0 = solver.project(profile)
    t0 = time.perf_counter()
    out = solver.solve(coeff0, velocity, final_time=final_time, cfl=cfl)
    wall = time.perf_counter() - t0
    coeff, meta = out["coeff"], out["meta"]

    # ---- metric block ----
    glob_l2 = solver.l2_error(coeff, exact, final_time, radius=None, center=CENTER)
    disk_l2 = solver.l2_error(coeff, exact, final_time, radius=DISK_RADIUS, center=CENTER)
    glob_l1 = solver.l1_error(coeff, exact, final_time, radius=None, center=CENTER)
    disk_l1 = solver.l1_error(coeff, exact, final_time, radius=DISK_RADIUS, center=CENTER)
    proj_l2 = solver.l2_error(coeff0, exact, 0.0, radius=None, center=CENTER)
    max_cell, max_nodal = solver.peak(coeff)
    peak_ref = 1.0               # cone peak value at the centre
    # ------------------------------------------------------------------------

    metrics = {
        "relative_l2_global": glob_l2["relative_l2"],
        "absolute_l2_global": glob_l2["absolute_l2"],
        "reference_l2_global": glob_l2["reference_l2"],
        "relative_l2_disk": disk_l2["relative_l2"],
        "relative_l1_global": glob_l1["relative_l1"],
        "relative_l1_disk": disk_l1["relative_l1"],
        "disk_coverage_of_l1": disk_l1["coverage"],
        "projection_relative_l2_global": proj_l2["relative_l2"],
        "mass_drift_rel": float(meta["mass_drift_rel"]),
        "mass_drift_abs": float(meta["mass_drift_abs"]),
        "peak_cell_average": max_cell,
        "peak_nodal": max_nodal,
        "peak_retention": max_nodal / peak_ref if peak_ref else 0.0,
    }

    if dump_fields is not None:
        u0 = solver.nodal(coeff0)
        u1 = solver.nodal(coeff)
        X = solver.xq[:, None, :, None]          # (nx, ny, nq, nq)
        Y = solver.yq[None, :, None, :]
        uex = exact(X, Y, final_time)
        np.savez_compressed(
            dump_fields,
            xq=solver.xq.cpu().numpy(), yq=solver.yq.cpu().numpy(),
            u0=u0.cpu().numpy(), u1=u1.cpu().numpy(), uex=uex.cpu().numpy(),
            cone_radius=np.float64(CONE_RADIUS),
            center=np.float64(CENTER),
        )

    return {
        "ncells": int(ncells),
        "degree": int(degree),
        "cfl": float(cfl),
        "final_time": float(final_time),
        "steps": int(meta["steps"]),
        "dt": float(meta["dt"]),
        "dofs": int(meta["dofs"]),
        "wall_s": round(wall, 3),
        "metrics": metrics,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cells", type=int, default=NCELLS)
    ap.add_argument("--degree", type=int, default=DEGREE)
    ap.add_argument("--cfl", type=float, default=CFL)
    ap.add_argument("--t", type=float, default=FINAL_TIME)
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parent / "runs"))
    ap.add_argument("--json", default=None,
                    help="explicit results.json path (overrides --outdir)")
    args = ap.parse_args(argv)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.json) if args.json else outdir / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rec = run_case(args.cells, args.degree, cfl=args.cfl, final_time=args.t,
                   dump_fields=outdir / "fields.npz")
    rec["provenance"] = {
        "case": "DG-ADVECT-2D-CONE",
        "anchor": "BENCH-DG-ADVECT-2D-CONE",
        "git_commit": _git_commit(),
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "dtype": "float64",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "driver": "benchmarks/DG-ADVECT-2D-CONE/run.py",
        "reference": "LeVeque 2002 Ch.19 (self-anchored u(T=1)=u(0)); "
                     "DOI 10.1017/cbo9780511791253",
    }
    out_path.write_text(json.dumps(rec, indent=2))

    m = rec["metrics"]
    print("=== DG-ADVECT-2D-CONE ===")
    print(f"  config: cells={rec['ncells']} degree={rec['degree']} cfl={rec['cfl']} t={rec['final_time']}")
    print(f"  steps={rec['steps']} dt={rec['dt']:.6e} dofs={rec['dofs']} wall={rec['wall_s']}s")
    print(f"  relative_l2_global        = {m['relative_l2_global']:.6e}  (gate < 2e-2)")
    print(f"  relative_l2_disk          = {m['relative_l2_disk']:.6e}  (cross-check)")
    print(f"  relative_l1_global        = {m['relative_l1_global']:.6e}")
    print(f"  projection_rel_l2_global  = {m['projection_relative_l2_global']:.6e}")
    print(f"  mass_drift_rel            = {m['mass_drift_rel']:.6e}  (gate < 1e-12)")
    print(f"  peak_retention            = {m['peak_retention']:.6f}")
    print(f"  results -> {out_path}")
    print(f"  fields  -> {outdir / 'fields.npz'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
