#!/usr/bin/env python3
"""DG-COSBELL-ROT-100-P3 -- one-click reproduction entry.

LeVeque 2002, *Finite Volume Methods for Hyperbolic Problems*, Ch. 19
(DOI 10.1017/cbo9780511791253): cosine bell (C1, compact support) advected
by rigid rotation on the periodic unit square.  omega = 2*pi => period T = 1,
so after exactly one revolution u(T) = u(0) identically (self-anchored
reference).

This entry reuses the existing TensorDG machinery end to end:
  * solver:      tensordg.advection_2d_var.DGAdvection2D (DG + upwind flux + RK4)
  * profile:     tensordg.advection_diffusion.cosine_bell
  * metric code: verbatim copy of the metric block of the pre-registered
                 driver benchmarks/solid_body_rotation_case_pool.py
                 (_norm_pair), so the declared numbers are produced by the
                 same code path as the pre-registered gates (P2 sibling
                 DG-COSBELL-ROT-100-P2 / m30228 already PASSed on the
                 identical configuration at degree 2).

Outputs (default: this directory / runs/):
  results.json   metrics + provenance (machine-readable verdict inputs)
  fields.npz     initial / final / exact nodal fields + node coordinates

Usage:
  PYTHONPATH=. python3 benchmarks/DG-COSBELL-ROT-100-P3/run.py
  PYTHONPATH=. python3 benchmarks/DG-COSBELL-ROT-100-P3/run.py --selftest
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
from tensordg.advection_diffusion import cosine_bell  # noqa: E402

# ---------------------------------------------------------------------------
# Case constants -- identical to the pre-registered driver
# benchmarks/solid_body_rotation_case_pool.py (do not tune).
# ---------------------------------------------------------------------------
OMEGA = 2.0 * math.pi            # period T = 1
CENTER = (0.5, 0.5)
BELL_CENTER = (0.5, 0.75)
BELL_RADIUS = 0.15
FINAL_TIME = 1.0                 # exactly one revolution
CFL = 0.5
DISK_RADIUS = 0.45               # contains the trajectory annulus [0.10, 0.40]
NCELLS, DEGREE = 100, 3          # declared configuration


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
    """Run one configuration; metric block copied verbatim from the
    pre-registered driver's _norm_pair (same solver calls, same metric
    functions, same dtype) so results are bit-identical to the gates."""
    bell = cosine_bell(BELL_CENTER, BELL_RADIUS)
    profile = lambda x, y, t=0.0: bell(x, y)              # noqa: E731
    velocity = solid_body_rotation(OMEGA, CENTER)
    exact = rotated_profile(profile, OMEGA, CENTER)

    solver = DGAdvection2D(degree=degree, ncells=ncells, dtype=dtype)
    coeff0 = solver.project(profile)
    t0 = time.perf_counter()
    out = solver.solve(coeff0, velocity, final_time=FINAL_TIME, cfl=cfl)
    wall = time.perf_counter() - t0
    coeff, meta = out["coeff"], out["meta"]

    # ---- metric block (verbatim from solid_body_rotation_case_pool.py) ----

    # P3-specific extra diagnostics (not part of the pre-registered gates):
    # nodal max of the *initial* field (projection) for a clean peak-retention
    # decomposition, and the L2 difference between final and initial modal
    # fields (exact polynomial norm, zero quadrature error).
    _, max_node0 = solver.peak(coeff0)
    l2_diff = solver.l2_difference(coeff, coeff0)

    disk_l1 = solver.l1_error(coeff, exact, FINAL_TIME, radius=DISK_RADIUS, center=CENTER)
    disk_l2 = solver.l2_error(coeff, exact, FINAL_TIME, radius=DISK_RADIUS, center=CENTER)
    glob_l1 = solver.l1_error(coeff, exact, FINAL_TIME, radius=None, center=CENTER)
    proj_l1 = solver.l1_error(coeff0, exact, 0.0, radius=DISK_RADIUS, center=CENTER)
    max_cell, max_node = solver.peak(coeff)
    peak_ref = float(bell(torch.tensor([[BELL_CENTER[0]]]), torch.tensor([[BELL_CENTER[1]]])).item())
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
        "peak_nodal_initial": max_node0,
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
    ap.add_argument("--selftest", action="store_true",
                    help="run 25:3 and check the metric block is self-consistent "
                         "(mass conservation + finite error + peak retention)")
    args = ap.parse_args(argv)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if args.selftest:
        # Self-consistency check on a small P3 config (25:3): the metric block
        # must produce finite, physically-sane numbers (mass conserved to
        # round-off, disk L1 error well below 5%, peak retention > 0.95).
        # This is a code-path smoke test, not a gate on the declared mesh.
        rec = run_case(25, 3, cfl=CFL)
        m = rec["metrics"]
        ok = True
        checks = {
            "mass_drift_rel < 1e-12": m["mass_drift_rel"] < 1e-12,
            "relative_l1_disk < 0.05": m["relative_l1_disk"] < 0.05,
            "peak_retention > 0.95": m["peak_retention"] > 0.95,
            "coverage == 1.0": m["coverage"] == 1.0,
            "finite all": all(math.isfinite(v) for v in m.values()),
        }
        for name, passed in checks.items():
            ok &= passed
            print(f"  {name:32s} {'OK' if passed else 'FAIL'}")
        print(f"  config 25:3 -> relative_l1_disk={m['relative_l1_disk']:.6e} "
              f"mass_drift_rel={m['mass_drift_rel']:.2e} "
              f"peak_retention={m['peak_retention']:.6f}")
        print("SELFTEST:", "PASS" if ok else "FAIL")
        return 0 if ok else 1

    rec = run_case(args.ncells, args.degree, cfl=args.cfl,
                   dump_fields=outdir / "fields.npz")
    rec["provenance"] = {
        "case": "DG-COSBELL-ROT-100-P3",
        "anchor": "BENCH-DG-COSBELL-ROT-100-P3",
        "git_commit": _git_commit(),
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "dtype": "float64",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "driver": "benchmarks/DG-COSBELL-ROT-100-P3/run.py",
        "reference": "LeVeque 2002 Ch.19 (self-anchored u(T=1)=u(0)); "
                     "DOI 10.1017/cbo9780511791253",
    }
    out_path = outdir / "results.json"
    out_path.write_text(json.dumps(rec, indent=2))

    m = rec["metrics"]
    print("=== DG-COSBELL-ROT-100-P3 ===")
    print(f"  config: ncells={rec['ncells']} degree={rec['degree']} cfl={rec['cfl']}")
    print(f"  steps={rec['steps']} dt={rec['dt']:.6e} dofs={rec['dofs']} wall={rec['wall_s']}s")
    print(f"  relative_l1_disk        = {m['relative_l1_disk']:.6e}  (gate < 5e-2)")
    print(f"  relative_l2_disk        = {m['relative_l2_disk']:.6e}")
    print(f"  relative_l1_global      = {m['relative_l1_global']:.6e}  (reported, not gated)")
    print(f"  disk coverage of L1     = {m['coverage']:.6f}")
    print(f"  projection_rel_l1_disk  = {m['projection_relative_l1_disk']:.6e}")
    print(f"  mass_drift_rel          = {m['mass_drift_rel']:.6e}  (gate < 1e-12)")
    print(f"  peak_retention          = {m['peak_retention']:.6f}  (gate > 0.95)")
    print(f"  results -> {out_path}")
    print(f"  fields  -> {outdir / 'fields.npz'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
