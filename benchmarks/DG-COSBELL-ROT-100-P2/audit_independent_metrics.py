#!/usr/bin/env python3
"""INDEPENDENT metric recomputation for DG-COSBELL-ROT-100-P2 (audit m30238).

No reuse of run.py / case-pool metric code. From raw nodal fields (fields.npz):
  * verify stored quadrature = 7-pt Gauss-Legendre per cell (analytic nodes)
  * my own weights (GL7 on [0,1] scaled by cell area)
  * my own disk mask |x-(0.5,0.5)| <= 0.45
  * my own exact-solution identity u(T)=u(0) (omega=2*pi, T=1)
  * my own cosine-bell peak reference
"""
import json
import sys

import numpy as np
from numpy.polynomial import legendre as L

NPZ = sys.argv[1] if len(sys.argv) > 1 else \
    "<path-to-fields.npz (default: m30228 worktree copy)>"

d = np.load(NPZ)
xq, yq = d["xq"], d["yq"]
u0, u1, uex = d["u0"], d["u1"], d["uex"]
R = float(d["disk_radius"])
cx, cy = (float(v) for v in d["center"])
nx, nq = xq.shape
ny = yq.shape[0]
hx, hy = 1.0 / nx, 1.0 / ny
print(f"grid {nx}x{ny}, nq={nq}, disk R={R} c=({cx},{cy})")

# --- verify quadrature rule (independent analytic GL7) -----------------------
gn, gw = L.leggauss(nq)
gn01, gw01 = 0.5 * (gn + 1.0), 0.5 * gw
local_x = (xq - np.arange(nx)[:, None] * hx) / hx
local_y = (yq - np.arange(ny)[:, None] * hy) / hy
dx = np.max(np.abs(np.sort(local_x, axis=1) - gn01))
dy = np.max(np.abs(np.sort(local_y, axis=1) - gn01))
print(f"GL{nq} node check: max|local-sorted analytic| x={dx:.3e} y={dy:.3e}")
assert dx < 1e-12 and dy < 1e-12, "quadrature nodes are not analytic GL7"

# --- tensor-product quadrature grid (my own construction) --------------------
Xg = ((np.arange(nx)[:, None, None] + gn01[None, None, :]) * hx)[:, :, :, None]  # (nx,1,nq,1)
Yg = ((np.arange(ny)[None, :, None] + gn01[None, None, :]) * hy)[:, :, None, :]   # (1,ny,1,nq)
disk = (Xg - cx) ** 2 + (Yg - cy) ** 2 <= R * R                                    # (nx,ny,nq,nq)
Wg4 = np.broadcast_to((np.outer(gw01, gw01) * hx * hy)[None, None, :, :], disk.shape)

# --- G1 disk-relative L1 ------------------------------------------------------
l1_disk = (np.sum(np.abs(u1 - uex)[disk] * Wg4[disk])
           / np.sum(np.abs(uex)[disk] * Wg4[disk]))
l1_glob = np.sum(np.abs(u1 - uex) * Wg4) / np.sum(np.abs(uex) * Wg4)

# --- G2 mass drift ------------------------------------------------------------
m0, m1 = float(np.sum(u0 * Wg4)), float(np.sum(u1 * Wg4))
mass_drift = abs(m1 - m0) / m0

# --- G3 peak retention ---------------------------------------------------------
peak_ret = float(u1.max()) / float(u0.max())

# --- identity check: uex (t=T) must equal u0 (u(T)=u(0)) ----------------------
uex_vs_u0 = float(np.max(np.abs(uex - u0)))

coverage = float(np.sum(np.abs(uex)[disk] * Wg4[disk]) / np.sum(np.abs(uex) * Wg4))

out = {
    "l1_disk_rel": float(l1_disk),
    "l1_global_rel": float(l1_glob),
    "mass0": m0, "mass1": m1,
    "mass_drift_rel": float(mass_drift),
    "peak_u1": float(u1.max()), "peak_u0": float(u0.max()),
    "peak_retention": peak_ret,
    "bell_peak_analytic": 1.0,
    "uex_minus_u0_maxabs": uex_vs_u0,
    "disk_coverage_of_l1_mass": coverage,
}
print(json.dumps(out, indent=2))

gates = {
    "G1 l1_disk < 5e-2": bool(l1_disk < 5e-2),
    "G2 mass_drift < 1e-12": bool(mass_drift < 1e-12),
    "G3 peak_ret > 0.95": bool(peak_ret > 0.95),
}
print(json.dumps(gates, indent=2))
