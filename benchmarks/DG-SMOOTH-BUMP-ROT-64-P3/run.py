#!/usr/bin/env python3
"""DG-SMOOTH-BUMP-ROT-64-P3 -- one-click reproduction entry.

LeVeque 2002, *Finite Volume Methods for Hyperbolic Problems*, Ch. 19
(DOI 10.1017/cbo9780511791253): C1 compact smooth bump
``u = (1-(r/R)^2)^2`` (R=0.15, centre (0.5,0.35), peak 1.0) advected by
rigid rotation on the periodic unit square.  omega = 2*pi => period T = 1,
so after exactly one revolution u(T) = u(0) identically (self-anchored
reference).

This entry reuses the existing TensorDG machinery end to end (no new solver
code):
  * solver:  tensordg.advection_2d_var.DGAdvection2D (modal DG, upwind flux,
             classical RK4, periodic)
  * profile: tensordg.advection_2d_var.smooth_bump
  * velocity: tensordg.advection_2d_var.solid_body_rotation
  * exact:   tensordg.advection_2d_var.rotated_profile (identity at T=1)

Declared configuration: 64x64, degree 3, CFL 0.5, gate = 3% on the
disk-relative L1 error (disk r=0.28 about (0.5,0.5)); peak retention and
global mass (closed form pi*R^2/3) are also compared at the same 3% level.

Outputs (default: this directory / runs/):
  results.json   metrics + provenance (machine-readable verdict inputs)
  fields.npz     initial / final / exact nodal fields + node coordinates

Usage:
  PYTHONPATH=. python3 benchmarks/DG-SMOOTH-BUMP-ROT-64-P3/run.py
  PYTHONPATH=. python3 benchmarks/DG-SMOOTH-BUMP-ROT-64-P3/run.py --selftest
  PYTHONPATH=. python3 benchmarks/DG-SMOOTH-BUMP-ROT-64-P3/run.py --ncells 32 --degree 3 --outdir runs/ladder32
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
    smooth_bump,
    solid_body_rotation,
)

# ---------------------------------------------------------------------------
# Case constants -- identical to the declared spec (do not tune).
# ---------------------------------------------------------------------------
OMEGA = 2.0 * math.pi            # period T = 1
BUMP_CENTER = (0.5, 0.35)
BUMP_RADIUS = 0.15
DISK_CENTER = (0.5, 0.5)
DISK_RADIUS = 0.28
FINAL_TIME = 1.0                 # exactly one revolution
CFL = 0.5
NCELLS, DEGREE = 64, 3           # declared configuration
GATE = 0.03                      # declared 3% gate
MASS_CLOSED_FORM = math.pi * BUMP_RADIUS ** 2 / 3.0
PEAK_EXACT = 1.0                 # exact nodal max of the declared profile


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
    """Run one configuration; returns metrics + run metadata."""
    t0 = time.time()

    solver = DGAdvection2D(degree=degree, ncells=ncells, device="cpu",
                           dtype=dtype)
    coeff0 = solver.project(smooth_bump)
    velocity = solid_body_rotation(omega=OMEGA)
    out = solver.solve(coeff0, velocity, final_time=FINAL_TIME, cfl=cfl,
                       record_mass=True)
    coeff, meta = out["coeff"], out["meta"]
    exact = rotated_profile(smooth_bump, OMEGA)

    # ---- metric block -----------------------------------------------------
    disk_l1 = solver.l1_error(coeff, exact, FINAL_TIME,
                              radius=DISK_RADIUS, center=DISK_CENTER)
    disk_l2 = solver.l2_error(coeff, exact, FINAL_TIME,
                              radius=DISK_RADIUS, center=DISK_CENTER)
    glob_l1 = solver.l1_error(coeff, exact, FINAL_TIME,
                              radius=None, center=DISK_CENTER)
    proj_l1 = solver.l1_error(coeff0, exact, 0.0,
                              radius=DISK_RADIUS, center=DISK_CENTER)
    max_cell, max_node = solver.peak(coeff)
    _, max_node0 = solver.peak(coeff0)
    l2_diff = solver.l2_difference(coeff, coeff0)
    mass0 = float(meta["mass_initial"])
    mass1 = float(meta["mass_final"])
    # ------------------------------------------------------------------------

    wall = time.time() - t0
    metrics = {
        "relative_l1_disk": disk_l1["relative_l1"],
        "absolute_l1_disk": disk_l1["absolute_l1"],
        "reference_l1_disk": disk_l1["reference_l1"],
        "coverage": disk_l1["coverage"],
        "relative_l2_disk": disk_l2["relative_l2"],
        "relative_l1_global": glob_l1["relative_l1"],
        "global_minus_disk_rel_l1": glob_l1["relative_l1"] - disk_l1["relative_l1"],
        "projection_relative_l1_disk": proj_l1["relative_l1"],
        "mass_initial": mass0,
        "mass_final": mass1,
        "mass_closed_form": MASS_CLOSED_FORM,
        "mass_initial_rel_error": abs(mass0 - MASS_CLOSED_FORM) / MASS_CLOSED_FORM,
        "mass_drift_rel": float(meta["mass_drift_rel"]),
        "mass_drift_abs": float(meta["mass_drift_abs"]),
        "peak_cell_average": max_cell,
        "peak_nodal": max_node,
        "peak_nodal_initial": max_node0,
        "peak_retention": max_node / PEAK_EXACT,
        "l2_diff_final_vs_initial": l2_diff["absolute_l2"],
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
            center=np.float64(DISK_CENTER),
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
    ap.add_argument("--outdir",
                    default=str(Path(__file__).resolve().parent / "runs"))
    ap.add_argument("--selftest", action="store_true",
                    help="run 16:3 and check the metric block is self-consistent")
    args = ap.parse_args(argv)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if args.selftest:
        rec = run_case(16, 3, cfl=CFL)
        m = rec["metrics"]
        checks = {
            "mass_drift_rel < 1e-12": m["mass_drift_rel"] < 1e-12,
            "mass_initial_rel_error < 1e-4 (16x16 quadrature floor)": m["mass_initial_rel_error"] < 1e-4,
            "relative_l1_disk < 0.05": m["relative_l1_disk"] < 0.05,
            "peak_retention > 0.95": m["peak_retention"] > 0.95,
            "finite all": all(math.isfinite(v) for v in m.values()),
        }
        ok = True
        for name, passed in checks.items():
            ok &= passed
            print(f"  {name:32s} {'OK' if passed else 'FAIL'}")
        print(f"  config 16:3 -> relative_l1_disk={m['relative_l1_disk']:.6e} "
              f"mass_drift_rel={m['mass_drift_rel']:.2e} "
              f"peak_retention={m['peak_retention']:.6f}")
        print("SELFTEST:", "PASS" if ok else "FAIL")
        return 0 if ok else 1

    rec = run_case(args.ncells, args.degree, cfl=args.cfl,
                   dump_fields=outdir / "fields.npz")
    rec["provenance"] = {
        "case": "DG-SMOOTH-BUMP-ROT-64-P3",
        "anchor": "BENCH-DG-SMOOTH-BUMP-ROT-64-P3",
        "git_commit": _git_commit(),
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "dtype": "float64",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "driver": "benchmarks/DG-SMOOTH-BUMP-ROT-64-P3/run.py",
        "reference": "LeVeque 2002 Ch.19 (self-anchored u(T=1)=u(0)); "
                     "DOI 10.1017/cbo9780511791253; "
                     "mass closed form pi*R^2/3 (R=0.15)",
    }
    out_path = outdir / "results.json"
    out_path.write_text(json.dumps(rec, indent=2))

    m = rec["metrics"]
    print("=== DG-SMOOTH-BUMP-ROT-64-P3 ===")
    print(f"  config: ncells={rec['ncells']} degree={rec['degree']} cfl={rec['cfl']}")
    print(f"  steps={rec['steps']} dt={rec['dt']:.6e} dofs={rec['dofs']} wall={rec['wall_s']}s")
    print(f"  relative_l1_disk        = {m['relative_l1_disk']:.6e}  (gate < {GATE})")
    print(f"  relative_l2_disk        = {m['relative_l2_disk']:.6e}")
    print(f"  relative_l1_global      = {m['relative_l1_global']:.6e}  (reported, not gated)")
    print(f"  disk coverage of L1     = {m['coverage']:.6f}")
    print(f"  projection_rel_l1_disk  = {m['projection_relative_l1_disk']:.6e}")
    print(f"  mass_initial            = {m['mass_initial']:.12f}")
    print(f"  mass_closed_form        = {m['mass_closed_form']:.12f}")
    print(f"  mass_initial_rel_error  = {m['mass_initial_rel_error']:.6e}  (gate < {GATE})")
    print(f"  mass_drift_rel          = {m['mass_drift_rel']:.6e}")
    print(f"  peak_retention          = {m['peak_retention']:.9f}  (gate: rel err < {GATE})")
    print(f"  l2_diff_final_vs_init   = {m['l2_diff_final_vs_initial']:.6e}")
    print(f"  results saved to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
