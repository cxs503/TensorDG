#!/usr/bin/env python3
"""DG-ADVECT-2D-SQUARE -- one-click reproduction entry.

LeVeque 2002, *Finite Volume Methods for Hyperbolic Problems*, Ch. 19
(DOI 10.1017/cbo9780511791253): discontinuous square profile (side 0.3,
center (0.5, 0.75)) advected by rigid rotation on the periodic unit square.
omega = 2*pi => period T = 1, so after exactly one revolution u(T) = u(0)
identically (self-anchored reference).  The sharp corners test the DG
scheme's handling of discontinuities.

This entry reuses the existing TensorDG machinery end to end:
  * solver:  tensordg.advection_2d_var.DGAdvection2D (DG + upwind flux + RK4)
  * velocity: tensordg.advection_2d_var.solid_body_rotation
  * exact:   tensordg.advection_2d_var.rotated_profile (rigidly rotated
             initial field; at t=T the rotation is the identity)
  * metric code: same metric functions (l1_error / l2_error / peak / mass)
                 as the pre-registered driver
                 benchmarks/solid_body_rotation_case_pool.py and the sibling
                 benchmark benchmarks/DG-COSBELL-ROT-100-P2/run.py.

Gate metric (per case spec): disk-restricted relative L2 error after one
revolution, disk |x-(0.5,0.5)| <= 0.45.  The whole square trajectory lies
inside that disk (max corner radius sqrt(0.15^2+0.40^2)=0.4272), so the
disk coverage of the analytic L1 mass is 1.0.  Global norms are reported,
never gated (seam argument, see case.json norm_convention).

Outputs (default: this directory / runs/):
  results.json   metrics + provenance (machine-readable verdict inputs)
  fields.npz     initial / final / exact nodal fields + node coordinates

Usage:
  PYTHONPATH=. python3 benchmarks/DG-ADVECT-2D-SQUARE/run.py
  PYTHONPATH=. python3 benchmarks/DG-ADVECT-2D-SQUARE/run.py --selftest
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
    rotated_profile,
    solid_body_rotation,
)

# ---------------------------------------------------------------------------
# Case constants -- from the case spec (do not tune).
# ---------------------------------------------------------------------------
OMEGA = 2.0 * math.pi            # period T = 1
CENTER = (0.5, 0.5)             # rotation center
SQUARE_CENTER = (0.5, 0.75)
SQUARE_SIDE = 0.3
FINAL_TIME = 1.0                 # exactly one revolution
CFL = 0.5
DISK_RADIUS = 0.45               # contains the whole trajectory (0.4272)
NCELLS, DEGREE = 100, 2          # declared configuration
REL_TOL = 0.05                   # spec tolerance on the relative L2 error


def square_profile(x, y, t: float = 0.0,
                  center: tuple[float, float] = SQUARE_CENTER,
                  side: float = SQUARE_SIDE) -> torch.Tensor:
    """Axis-aligned square indicator: 1 inside, 0 outside (discontinuous)."""
    del t
    x0, y0 = float(center[0]), float(center[1])
    half = side / 2.0
    return torch.where(
        (torch.abs(x - x0) <= half) & (torch.abs(y - y0) <= half),
        torch.ones_like(x), torch.zeros_like(x),
    )


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True,
            stderr=subprocess.DEVNULL).strip()
    except Exception:                                    # pragma: no cover
        return "unknown"


def run_case(ncells: int = NCELLS, degree: int = DEGREE, cfl: float = CFL,
             dtype: torch.dtype = torch.float64,
             dump_fields: Path | None = None) -> dict:
    """Run one configuration and return the metrics record."""
    profile = lambda x, y, t=0.0: square_profile(x, y, t)  # noqa: E731
    velocity = solid_body_rotation(OMEGA, CENTER)
    exact = rotated_profile(profile, OMEGA, CENTER)

    solver = DGAdvection2D(degree=degree, ncells=ncells, dtype=dtype)
    coeff0 = solver.project(profile)
    t0 = time.perf_counter()
    out = solver.solve(coeff0, velocity, final_time=FINAL_TIME, cfl=cfl)
    wall = time.perf_counter() - t0
    coeff, meta = out["coeff"], out["meta"]

    # ---- metric block (same functions as the pre-registered driver) ----
    disk_l2 = solver.l2_error(coeff, exact, FINAL_TIME, radius=DISK_RADIUS, center=CENTER)
    disk_l1 = solver.l1_error(coeff, exact, FINAL_TIME, radius=DISK_RADIUS, center=CENTER)
    glob_l2 = solver.l2_error(coeff, exact, FINAL_TIME, radius=None, center=CENTER)
    glob_l1 = solver.l1_error(coeff, exact, FINAL_TIME, radius=None, center=CENTER)
    proj_l2 = solver.l2_error(coeff0, exact, 0.0, radius=DISK_RADIUS, center=CENTER)
    max_cell, max_node = solver.peak(coeff)
    # initial-condition reference quantities, from the projected field
    u0_nodal = solver.nodal(coeff0)
    max_u0 = float(u0_nodal.max().item())
    l1_u0 = float(solver.l1_error(coeff0, lambda x, y, t=0.0: torch.zeros_like(x),
                                  0.0, radius=None, center=CENTER)["absolute_l1"])
    # ----------------------------------------------------------------------

    metrics = {
        "relative_l2_disk": disk_l2["relative_l2"],
        "absolute_l2_disk": disk_l2["absolute_l2"],
        "reference_l2_disk": disk_l2["reference_l2"],
        "relative_l1_disk": disk_l1["relative_l1"],
        "coverage": disk_l1["coverage"],
        "relative_l2_global": glob_l2["relative_l2"],
        "relative_l1_global": glob_l1["relative_l1"],
        "projection_relative_l2_disk": proj_l2["relative_l2"],
        "mass_drift_rel": float(meta["mass_drift_rel"]),
        "mass_drift_abs": float(meta["mass_drift_abs"]),
        "peak_cell_average": max_cell,
        "peak_nodal": max_node,
        "max_u0_nodal": max_u0,
        "l1_u0_projected": l1_u0,
    }

    if dump_fields is not None:
        u0 = solver.nodal(coeff0)
        u1 = solver.nodal(coeff)
        X = solver.xq[:, None, :, None]          # (nx, ny, nq, nq)
        Y = solver.yq[None, :, None, :]
        uex = exact(X, Y, FINAL_TIME)
        np.savez_compressed(
            dump_fields,
            xq=solver.xq.cpu().numpy(), yq=solver.yq.cpu().numpy(),
            u0=u0.cpu().numpy(), u1=u1.cpu().numpy(), uex=uex.cpu().numpy(),
            disk_radius=np.float64(DISK_RADIUS),
            center=np.float64(CENTER),
        )

    return {
        "ncells": int(ncells),
        "degree": int(degree),
        "cfl": float(cfl),
        "steps": int(meta["steps"]),
        "dt": float(meta["dt"]),
        "dofs": int(meta["dofs"]),
        "wall_s": round(wall, 3),
        "metrics": metrics,
    }


def selftest() -> int:
    """Cheap invariants that must hold before any declared-mesh run.

    1. Self-anchored identity: exact(x,y,T) == profile(x,y) (rotation by
       2*pi is the identity) on a random grid.
    2. Mesh-aligned projection: at n=100 the square edges lie exactly on
       cell boundaries, so the L2 projection is exact (max=1, L1=0.09,
       projection L2 error ~ 0).
    3. Mass conservation: a short 16x16 P1 run conserves mass to round-off.
    """
    ok = True

    # (1) identity of the exact solution at t = T
    profile = lambda x, y, t=0.0: square_profile(x, y, t)  # noqa: E731
    exact = rotated_profile(profile, OMEGA, CENTER)
    g = torch.rand(257, 257, dtype=torch.float64)
    diff = float((exact(g, g, FINAL_TIME) - profile(g, g)).abs().max().item())
    ok1 = diff < 1e-12
    ok &= ok1
    print(f"  [1] self-anchored identity max|exact(T)-profile| = {diff:.3e} "
          f"{'OK' if ok1 else 'FAIL'}")

    # (2) exact projection at the declared mesh (mesh-aligned square)
    solver = DGAdvection2D(degree=DEGREE, ncells=NCELLS, dtype=torch.float64)
    coeff0 = solver.project(profile)
    u0 = solver.nodal(coeff0)
    max_u0 = float(u0.max().item())
    l1_u0 = float(solver.l1_error(
        coeff0, lambda x, y, t=0.0: torch.zeros_like(x), 0.0,
        radius=None, center=CENTER)["absolute_l1"])
    proj_err = solver.l2_error(coeff0, exact, 0.0, radius=DISK_RADIUS,
                               center=CENTER)["relative_l2"]
    ok2 = abs(max_u0 - 1.0) < 1e-12 and abs(l1_u0 - 0.09) < 1e-12 and proj_err < 1e-12
    ok &= ok2
    print(f"  [2] n=100 projection: max={max_u0:.15f} L1={l1_u0:.15f} "
          f"relL2={proj_err:.3e} {'OK' if ok2 else 'FAIL'}")

    # (3) mass conservation on a short coarse run
    s16 = DGAdvection2D(degree=1, ncells=16, dtype=torch.float64)
    c16 = s16.project(profile)
    out = s16.solve(c16, solid_body_rotation(OMEGA, CENTER),
                    final_time=0.1, cfl=CFL)
    drift = float(out["meta"]["mass_drift_rel"])
    ok3 = drift < 1e-12
    ok &= ok3
    print(f"  [3] mass drift (16x16 P1, t=0.1) = {drift:.3e} "
          f"{'OK' if ok3 else 'FAIL'}")

    print("SELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ncells", type=int, default=NCELLS)
    ap.add_argument("--degree", type=int, default=DEGREE)
    ap.add_argument("--cfl", type=float, default=CFL)
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parent / "runs"))
    ap.add_argument("--selftest", action="store_true",
                    help="run the cheap invariant checks and exit")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rec = run_case(args.ncells, args.degree, cfl=args.cfl,
                   dump_fields=outdir / "fields.npz")
    m = rec["metrics"]
    rec["gates"] = {
        "G1_REL_L2_DISK": {
            "got": m["relative_l2_disk"], "op": "<=", "threshold": REL_TOL,
            "status": "PASS" if m["relative_l2_disk"] <= REL_TOL else "FAIL",
        },
        "G2_MAX_U0": {
            "got": m["max_u0_nodal"], "ref": 1.0,
            "rel_error": abs(m["max_u0_nodal"] - 1.0),
            "op": "<=", "threshold": REL_TOL,
            "status": "PASS" if abs(m["max_u0_nodal"] - 1.0) <= REL_TOL else "FAIL",
        },
        "G3_L1_U0": {
            "got": m["l1_u0_projected"], "ref": 0.09,
            "rel_error": abs(m["l1_u0_projected"] - 0.09) / 0.09,
            "op": "<=", "threshold": REL_TOL,
            "status": "PASS" if abs(m["l1_u0_projected"] - 0.09) / 0.09 <= REL_TOL else "FAIL",
        },
    }
    rec["provenance"] = {
        "case": "DG-ADVECT-2D-SQUARE",
        "anchor": "BENCH-DG-ADVECT-2D-SQUARE",
        "git_commit": _git_commit(),
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "dtype": "float64",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "driver": "benchmarks/DG-ADVECT-2D-SQUARE/run.py",
        "reference": "LeVeque 2002 Ch.19 (self-anchored u(T=1)=u(0)); "
                     "DOI 10.1017/cbo9780511791253",
    }
    out_path = outdir / "results.json"
    out_path.write_text(json.dumps(rec, indent=2))

    print("=== DG-ADVECT-2D-SQUARE ===")
    print(f"  config: ncells={rec['ncells']} degree={rec['degree']} cfl={rec['cfl']}")
    print(f"  steps={rec['steps']} dt={rec['dt']:.6e} dofs={rec['dofs']} wall={rec['wall_s']}s")
    print(f"  relative_l2_disk        = {m['relative_l2_disk']:.6e}  (gate <= {REL_TOL})")
    print(f"  relative_l1_disk        = {m['relative_l1_disk']:.6e}")
    print(f"  relative_l2_global      = {m['relative_l2_global']:.6e}  (reported, not gated)")
    print(f"  relative_l1_global      = {m['relative_l1_global']:.6e}  (reported, not gated)")
    print(f"  disk coverage of L1     = {m['coverage']:.6f}")
    print(f"  projection_rel_l2_disk  = {m['projection_relative_l2_disk']:.6e}")
    print(f"  max_u0_nodal            = {m['max_u0_nodal']:.6f}  (ref 1.0, gate <= {REL_TOL})")
    print(f"  l1_u0_projected         = {m['l1_u0_projected']:.6f}  (ref 0.09, gate <= {REL_TOL})")
    print(f"  mass_drift_rel          = {m['mass_drift_rel']:.6e}")
    print(f"  results -> {out_path}")
    print(f"  fields  -> {outdir / 'fields.npz'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
