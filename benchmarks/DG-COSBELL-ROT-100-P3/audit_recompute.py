#!/usr/bin/env python3
"""Independent metric recomputation for DG-COSBELL-ROT-100-P3 (audit m30708).

Recomputes the three gated quantities from the RAW nodal fields
(runs/fields.npz) using an independently implemented Gauss-Legendre
quadrature (numpy.polynomial.legendre.leggauss), NOT the solver's own
l1_error/l2_error/peak methods.  Then compares against runs/results.json
and the previous verdict.json.

Quantities:
  * disk-relative L1 error after one revolution  (disk r=0.45 about (0.5,0.5))
  * peak retention = nodal max(u1) / exact bell peak
  * global mass drift = |mass(u1) - mass(u0)| / mass(u0)

Usage:
  python3 benchmarks/DG-COSBELL-ROT-100-P3/audit_recompute.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"


def main() -> int:
    npz = np.load(RUNS / "fields.npz")
    xq, yq = npz["xq"], npz["yq"]            # (nx, nq), (ny, nq)
    u0, u1, uex = npz["u0"], npz["u1"], npz["uex"]
    R = float(npz["disk_radius"])
    cx, cy = (float(v) for v in npz["center"])

    nx, nq = xq.shape
    ny = yq.shape[0]
    assert u0.shape == (nx, ny, nq, nq), u0.shape

    # --- verify the stored nodes are Gauss-Legendre nodes on each cell ---
    gl_nodes, gl_w = np.polynomial.legendre.leggauss(nq)
    hx = 1.0 / nx
    hy = 1.0 / ny
    x_ref = np.array([(i + 0.5) * hx for i in range(nx)])[:, None] + 0.5 * hx * gl_nodes[None, :]
    y_ref = np.array([(j + 0.5) * hy for j in range(ny)])[:, None] + 0.5 * hy * gl_nodes[None, :]
    node_ok = (np.max(np.abs(xq - x_ref)) < 1e-14 and
               np.max(np.abs(yq - y_ref)) < 1e-14)
    print(f"nodes are Gauss-Legendre on each cell: {node_ok}")
    assert node_ok, "stored quadrature nodes are not GL nodes -- independent check invalid"

    X = xq[:, None, :, None]
    Y = yq[None, :, None, :]
    w2 = (gl_w[None, None, :, None] * gl_w[None, None, None, :]) * 0.25 * hx * hy
    mask = ((X - cx) ** 2 + (Y - cy) ** 2 <= R ** 2).astype(np.float64)

    # --- disk-relative L1 error (independent quadrature) ---
    abs_l1 = float(np.sum(w2 * mask * np.abs(u1 - uex)))
    ref_l1 = float(np.sum(w2 * mask * np.abs(uex)))
    rel_l1_disk = abs_l1 / ref_l1

    # --- global mass drift from nodal fields ---
    mass0 = float(np.sum(w2 * u0))
    mass1 = float(np.sum(w2 * u1))
    mass_drift_rel = abs(mass1 - mass0) / abs(mass0)

    # --- peak retention (nodal max vs analytic bell peak = 1.0 at center) ---
    peak_nodal = float(u1.max())
    peak_ref = 1.0  # cosine bell amplitude 1.0, 0.5*(1+cos(0)) = 1 at center
    peak_retention = peak_nodal / peak_ref

    # --- global (unmasked) relative L1, for the seam-pollution record ---
    abs_l1_g = float(np.sum(w2 * np.abs(u1 - uex)))
    ref_l1_g = float(np.sum(w2 * np.abs(uex)))
    rel_l1_global = abs_l1_g / ref_l1_g
    coverage = ref_l1 / ref_l1_g

    out = {
        "node_check": bool(node_ok),
        "nx": int(nx), "ny": int(ny), "nq": int(nq),
        "disk_relative_l1_error": rel_l1_disk,
        "disk_absolute_l1": abs_l1,
        "disk_reference_l1": ref_l1,
        "global_relative_l1_error": rel_l1_global,
        "disk_coverage_of_l1": coverage,
        "global_mass_drift": mass_drift_rel,
        "mass0": mass0, "mass1": mass1,
        "peak_nodal": peak_nodal,
        "peak_retention": peak_retention,
    }
    print(json.dumps(out, indent=2))

    # --- compare with results.json (solver's own metric block) ---
    res = json.loads((RUNS / "results.json").read_text())
    m = res["metrics"]
    cmp = {
        "disk_relative_l1_error": (out["disk_relative_l1_error"], m["relative_l1_disk"]),
        "global_relative_l1_error": (out["global_relative_l1_error"], m["relative_l1_global"]),
        "disk_coverage_of_l1": (out["disk_coverage_of_l1"], m["coverage"]),
        "global_mass_drift": (out["global_mass_drift"], m["mass_drift_rel"]),
        "peak_retention": (out["peak_retention"], m["peak_retention"]),
    }
    print("== independent vs solver metric block ==")
    ok = True
    for k, (a, b) in cmp.items():
        d = abs(a - b)
        rel = d / max(abs(b), 1e-300)
        good = rel < 1e-9
        ok &= good
        print(f"  {k:28s} indep={a:.12e} solver={b:.12e} rel_diff={rel:.2e} {'OK' if good else 'MISMATCH'}")
    print("RECOMPUTE:", "PASS" if ok else "FAIL")
    (HERE / "audit_recompute.json").write_text(json.dumps(out, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
