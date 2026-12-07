#!/usr/bin/env python3
"""High-order independent L1 check for DG-COSBELL-ROT-100-P3 (audit m30708).

The solver's metric block evaluates the L1 norm with nq=12 Gauss-Legendre
points per dimension; the raw field dump stores nodal values at nq=9.  To
settle which is closer to the true value, this script:

  1. reconstructs the per-cell bivariate cubic (tensor-product P3) of the
     numerical final field u1 from its 81 stored nodal values (independent
     least-squares fit -- exact up to round-off since the data come from a
     cubic),
  2. evaluates the disk L1 error |u1 - uex| and the reference mass |uex|
     with nq=32 Gauss-Legendre quadrature (independent of the solver code),
  3. compares against the solver's nq=12 metric and the nq=9 dump-based value.

Usage:
  python3 benchmarks/DG-COSBELL-ROT-100-P3/audit_recompute_hi.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
NQH = 32  # high-order quadrature for the independent norm


def main() -> int:
    npz = np.load(RUNS / "fields.npz")
    xq, yq = npz["xq"], npz["yq"]
    u1, uex = npz["u1"], npz["uex"]
    R = float(npz["disk_radius"])
    cx, cy = (float(v) for v in npz["center"])
    nx, nq = xq.shape
    ny = yq.shape[0]
    hx, hy = 1.0 / nx, 1.0 / ny

    # --- 1. per-cell cubic reconstruction of u1 --------------------------
    gl9, _ = np.polynomial.legendre.leggauss(nq)
    # local coordinates in [-1, 1]
    lx = (xq - ((np.arange(nx) + 0.5) * hx)[:, None]) / (0.5 * hx)   # (nx, nq)
    ly = (yq - ((np.arange(ny) + 0.5) * hy)[:, None]) / (0.5 * hy)   # (ny, nq)
    assert np.max(np.abs(lx - gl9[None, :])) < 1e-13
    assert np.max(np.abs(ly - gl9[None, :])) < 1e-13

    # Vandermonde for tensor-product cubic: 16 basis functions
    lx0, ly0 = lx[0], ly[0]                          # (nq,) -- same GL nodes in every cell
    k = np.arange(4)
    Vx = lx0[:, None] ** k[None, :]                  # (nq, 4)
    Vy = ly0[:, None] ** k[None, :]                  # (nq, 4)
    # build 16-column design matrix for the 81 nodal values
    cols = []
    for a in range(4):
        for b in range(4):
            cols.append((Vx[:, a][:, None] * Vy[:, b][None, :]).ravel())
    D = np.stack(cols, axis=1)                       # (81, 16)
    Dinv = np.linalg.pinv(D)                         # (16, 81)

    # --- 2. high-order quadrature evaluation ------------------------------
    glh, wh = np.polynomial.legendre.leggauss(NQH)
    Xh = ((np.arange(nx) + 0.5) * hx)[:, None] + 0.5 * hx * glh[None, :]  # (nx, NQH)
    Yh = ((np.arange(ny) + 0.5) * hy)[:, None] + 0.5 * hy * glh[None, :]  # (ny, NQH)
    X = Xh[:, None, :, None]
    Y = Yh[None, :, None, :]
    w2 = (wh[None, None, :, None] * wh[None, None, None, :]) * 0.25 * hx * hy
    mask = ((X - cx) ** 2 + (Y - cy) ** 2 <= R ** 2).astype(np.float64)

    # evaluate reconstructed u1 on the high-order grid, cell by cell
    u1h = np.empty((nx, ny, NQH, NQH), dtype=np.float64)
    for i in range(nx):
        for j in range(ny):
            c = Dinv @ u1[i, j].ravel()              # (16,)
            vals = np.zeros((NQH, NQH))
            for a in range(4):
                for b in range(4):
                    vals += c[a * 4 + b] * (glh[:, None] ** a) * (glh[None, :] ** b)
            u1h[i, j] = vals

    # exact solution at T=1 is the analytic bell itself (rotation by 2*pi = identity)
    r = np.sqrt((X - 0.5) ** 2 + (Y - 0.75) ** 2)
    uex_hi = np.where(r < 0.15, 0.5 * (1.0 + np.cos(np.pi * r / 0.15)), 0.0)

    abs_l1 = float(np.sum(w2 * mask * np.abs(u1h - uex_hi)))
    ref_l1 = float(np.sum(w2 * mask * np.abs(uex_hi)))
    rel_l1_disk = abs_l1 / ref_l1

    # global (unmasked) for the record
    abs_l1_g = float(np.sum(w2 * np.abs(u1h - uex_hi)))
    ref_l1_g = float(np.sum(w2 * np.abs(uex_hi)))

    # exact reference mass of the analytic bell (independent, nq=64)
    gl64, w64 = np.polynomial.legendre.leggauss(64)
    X64 = ((np.arange(nx) + 0.5) * hx)[:, None] + 0.5 * hx * gl64[None, :]
    Y64 = ((np.arange(ny) + 0.5) * hy)[:, None] + 0.5 * hy * gl64[None, :]
    X6 = X64[:, None, :, None]
    Y6 = Y64[None, :, None, :]
    w6 = (w64[None, None, :, None] * w64[None, None, None, :]) * 0.25 * hx * hy
    r6 = np.sqrt((X6 - 0.5) ** 2 + (Y6 - 0.75) ** 2)
    uex_64 = np.where(r6 < 0.15, 0.5 * (1.0 + np.cos(np.pi * r6 / 0.15)), 0.0)
    mask64 = ((X6 - cx) ** 2 + (Y6 - cy) ** 2 <= R ** 2).astype(np.float64)
    ref_l1_64 = float(np.sum(w6 * mask64 * np.abs(uex_64)))

    res = json.loads((RUNS / "results.json").read_text())
    m = res["metrics"]
    out = {
        "nq_high": NQH,
        "disk_relative_l1_error_nq32": rel_l1_disk,
        "disk_reference_l1_nq32": ref_l1,
        "disk_reference_l1_nq64": ref_l1_64,
        "global_relative_l1_error_nq32": abs_l1_g / ref_l1_g,
        "solver_nq12_disk_rel_l1": m["relative_l1_disk"],
        "solver_nq12_disk_abs_l1": m["absolute_l1_disk"],
        "solver_nq12_disk_ref_l1": m["reference_l1_disk"],
    }
    print(json.dumps(out, indent=2))
    d9 = abs(rel_l1_disk - m["relative_l1_disk"]) / m["relative_l1_disk"]
    print(f"rel diff (nq32 indep vs solver nq12): {d9:.3e}")
    (HERE / "audit_recompute_hi.json").write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
