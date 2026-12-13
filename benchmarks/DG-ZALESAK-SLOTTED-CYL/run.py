#!/usr/bin/env python3
"""DG-ZALESAK-SLOTTED-CYL -- one-click reproduction entry.

Zalesak 1979, J. Comput. Phys. 31:335-344; LeVeque 2002, *Finite Volume
Methods for Hyperbolic Problems*, Ch. 19 (DOI 10.1017/cbo9780511791253):
the discontinuous slotted cylinder (disk radius 0.15 centred at
(0.5, 0.75), slot width 0.05, nominal slot length 0.25) advected by rigid
rotation on the periodic unit square.  omega = 2*pi => period T = 1, so
after exactly one revolution u(T) = u(0) identically (self-anchored
reference).

This entry reuses the existing TensorDG machinery end to end:
  * solver:  tensordg.advection_2d_var.DGAdvection2D (DG + upwind flux + RK4)
  * profile: tensordg.advection_2d_var.slotted_cylinder
  * velocity: tensordg.advection_2d_var.solid_body_rotation
  * exact:   tensordg.advection_2d_var.rotated_profile
  * metric code: same metric block as the sibling benchmark
                 benchmarks/DG-COSBELL-ROT-100-P2/run.py (disk-restricted
                 L1/L2 norms, mass drift, peak retention), gated by the
                 pre-registered thresholds G1/G2/G3 of
                 benchmarks/solid_body_rotation_case_pool.py.

Outputs (default: this directory / runs/):
  results.json   metrics + provenance (machine-readable verdict inputs)
  fields.npz     initial / final / exact nodal fields + node coordinates

Usage:
  PYTHONPATH=. python3 benchmarks/DG-ZALESAK-SLOTTED-CYL/run.py
  PYTHONPATH=. python3 benchmarks/DG-ZALESAK-SLOTTED-CYL/run.py --ncells 25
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
    slotted_cylinder,
    solid_body_rotation,
)

# ---------------------------------------------------------------------------
# Case constants -- classic Zalesak geometry, declared configuration
# (100x100, P2, CFL 0.5, one revolution).  Do not tune.
# ---------------------------------------------------------------------------
OMEGA = 2.0 * math.pi            # period T = 1
CENTER = (0.5, 0.5)             # rotation centre
CYL_CENTER = (0.5, 0.75)        # slotted-cylinder centre
CYL_RADIUS = 0.15
SLOT_WIDTH = 0.05
SLOT_X_START = 0.5              # slot = [0.5, 0.75] x [0.725, 0.775] (nominal)
FINAL_TIME = 1.0                 # exactly one revolution
CFL = 0.5
DISK_RADIUS = 0.45               # contains the trajectory annulus r in [0.10, 0.40]
NCELLS, DEGREE = 100, 2          # declared configuration

# Pre-registered gates (benchmarks/solid_body_rotation_case_pool.py GATES,
# fixed before any declared-mesh run; same thresholds as the sibling
# DG-COSBELL-ROT-100-P2 case).
G1_L1_MAX = 0.05                 # relative_l1_disk < 0.05
G2_MASS_MAX = 1e-12              # mass_drift_rel < 1e-12
G3_PEAK_MIN = 0.95               # peak_retention > 0.95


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
    """Run one configuration; metric block identical to the sibling
    benchmark (same solver calls, same metric functions, same dtype)."""
    profile = lambda x, y, t=0.0: slotted_cylinder(  # noqa: E731
        x, y, t, center=CYL_CENTER, radius=CYL_RADIUS,
        slot_width=SLOT_WIDTH, slot_x_start=SLOT_X_START)
    velocity = solid_body_rotation(OMEGA, CENTER)
    exact = rotated_profile(profile, OMEGA, CENTER)

    solver = DGAdvection2D(degree=degree, ncells=ncells, dtype=dtype)
    coeff0 = solver.project(profile)
    t0 = time.perf_counter()
    out = solver.solve(coeff0, velocity, final_time=FINAL_TIME, cfl=cfl)
    wall = time.perf_counter() - t0
    coeff, meta = out["coeff"], out["meta"]

    # ---- metric block (same as benchmarks/DG-COSBELL-ROT-100-P2/run.py) ----
    disk_l1 = solver.l1_error(coeff, exact, FINAL_TIME, radius=DISK_RADIUS, center=CENTER)
    disk_l2 = solver.l2_error(coeff, exact, FINAL_TIME, radius=DISK_RADIUS, center=CENTER)
    glob_l1 = solver.l1_error(coeff, exact, FINAL_TIME, radius=None, center=CENTER)
    proj_l1 = solver.l1_error(coeff0, exact, 0.0, radius=DISK_RADIUS, center=CENTER)
    max_cell, max_node = solver.peak(coeff)
    # Exact nodal max = profile height = 1.0; evaluate at a point inside the
    # disk but outside the slot (the cylinder centre itself lies on the slot).
    peak_ref = float(profile(torch.tensor([[0.45]]), torch.tensor([[CYL_CENTER[1]]])).item())
    # ------------------------------------------------------------------------

    metrics = {
        "relative_l1_disk": disk_l1["relative_l1"],
        "absolute_l1_disk": disk_l1["absolute_l1"],
        "reference_l1_disk": disk_l1["reference_l1"],
        "coverage": disk_l1["coverage"],
        "relative_l2_disk": disk_l2["relative_l2"],
        "relative_l1_global": glob_l1["relative_l1"],
        "global_minus_disk_rel_l1": glob_l1["relative_l1"] - disk_l1["relative_l1"],
        "projection_relative_l1_disk": proj_l1["relative_l1"],
        "mass_drift_rel": float(meta["mass_drift_rel"]),
        "mass_drift_abs": float(meta["mass_drift_abs"]),
        "peak_cell_average": max_cell,
        "peak_nodal": max_node,
        "peak_retention": max_node / peak_ref if peak_ref else 0.0,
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ncells", type=int, default=NCELLS)
    ap.add_argument("--degree", type=int, default=DEGREE)
    ap.add_argument("--cfl", type=float, default=CFL)
    ap.add_argument("--outdir", default=str(Path(__file__).resolve().parent / "runs"))
    args = ap.parse_args(argv)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rec = run_case(args.ncells, args.degree, cfl=args.cfl,
                   dump_fields=outdir / "fields.npz")
    m = rec["metrics"]
    gates = {
        "G1_DECLARED": m["relative_l1_disk"] < G1_L1_MAX,
        "G2_MASS": m["mass_drift_rel"] < G2_MASS_MAX,
        "G3_PEAK": m["peak_retention"] > G3_PEAK_MIN,
    }
    rec["gates"] = gates
    rec["provenance"] = {
        "case": "DG-ZALESAK-SLOTTED-CYL",
        "anchor": "BENCH-DG-ZALESAK-SLOTTED-CYL",
        "git_commit": _git_commit(),
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "dtype": "float64",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "driver": "benchmarks/DG-ZALESAK-SLOTTED-CYL/run.py",
        "reference": "Zalesak 1979 JCP 31:335-344; LeVeque 2002 Ch.19 "
                     "(self-anchored u(T=1)=u(0)); DOI 10.1017/cbo9780511791253",
    }
    out_path = outdir / "results.json"
    out_path.write_text(json.dumps(rec, indent=2))

    print("=== DG-ZALESAK-SLOTTED-CYL ===")
    print(f"  config: ncells={rec['ncells']} degree={rec['degree']} cfl={rec['cfl']}")
    print(f"  steps={rec['steps']} dt={rec['dt']:.6e} dofs={rec['dofs']} wall={rec['wall_s']}s")
    print(f"  relative_l1_disk        = {m['relative_l1_disk']:.6e}  (gate < {G1_L1_MAX})")
    print(f"  relative_l2_disk        = {m['relative_l2_disk']:.6e}")
    print(f"  relative_l1_global      = {m['relative_l1_global']:.6e}  (reported, not gated)")
    print(f"  disk coverage of L1     = {m['coverage']:.6f}")
    print(f"  projection_rel_l1_disk  = {m['projection_relative_l1_disk']:.6e}")
    print(f"  mass_drift_rel          = {m['mass_drift_rel']:.6e}  (gate < {G2_MASS_MAX})")
    print(f"  peak_retention          = {m['peak_retention']:.6f}  (gate > {G3_PEAK_MIN})")
    print(f"  gates: {gates}")
    print(f"  results -> {out_path}")
    print(f"  fields  -> {outdir / 'fields.npz'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
