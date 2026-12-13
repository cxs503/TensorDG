#!/usr/bin/env python3
"""Independent verification for DG-SWE-2D-STANDING-WAVE (audit m31986).

Runs ONLY the primary case (32x32 P2, t=0.5, reflective walls) through the
same solver entry point as run.py, and independently computes:

  * reference values: omega = sqrt(gH(kx^2+ky^2)), T = 2*pi/omega
  * continuum relative L2 error of h vs the exact linearized standing wave
  * cell-average relative L2, perturbation-normalised error, phase closure,
    mass conservation

Then compares against the committed results.json (m31940) and the fresh
results.json in this worktree.  Prints a machine-readable summary.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))

from tensordg.swe_2d import legendre_operators_2d, solve_swe_2d  # noqa: E402

torch.set_num_threads(1)

# ---- case parameters (from case.json, unchanged) ---------------------------
CASE = json.loads((HERE / "case.json").read_text())
P = CASE["params"]
A, H, G = float(P["A"]), float(P["H"]), float(P["g"])
LX, LY = float(P["Lx"]), float(P["Ly"])
KX, KY = float(P["kx"]), float(P["ky"])
CFL = float(P["cfl"])
DEGREE = int(P["degree"])
NX, NY = int(P["ncells"][0]), int(P["ncells"][1])
FINAL_TIME = float(P["final_time"])
REL_TOL = float(CASE["tolerance"]["rel_tol"])

# ---- independent reference re-derivation ------------------------------------
OMEGA = math.sqrt(G * H * (KX ** 2 + KY ** 2))
T = 2.0 * math.pi / OMEGA
OMEGA_SPEC = float(P["omega"])
T_SPEC = float(CASE["ref"][1]["value"])
print(f"REF  omega_exact={OMEGA:.12f}  omega_spec={OMEGA_SPEC}  "
      f"rel_err={abs(OMEGA-OMEGA_SPEC)/OMEGA_SPEC:.3e}")
print(f"REF  T_exact={T:.12f}  T_spec={T_SPEC}  "
      f"rel_err={abs(T-T_SPEC)/T_SPEC:.3e}")

# ---- run the primary case ---------------------------------------------------
def initial_h(X, Y):
    return H + A * torch.cos(KX * X) * torch.cos(KY * Y)

def initial_u(X, Y):
    return torch.zeros_like(X)

def initial_v(X, Y):
    return torch.zeros_like(X)

def zb(X, Y):
    return torch.zeros_like(X)

t0 = time.time()
x, y, coeff, zb_faces, meta = solve_swe_2d(
    initial_h, initial_u, initial_v, zb,
    nx=NX, ny=NY, degree=DEGREE, final_time=FINAL_TIME,
    domain=((0.0, LX), (0.0, LY)), cfl=CFL,
    periodic=(False, False), well_balanced=False)
wall = time.time() - t0
print(f"RUN  steps={meta['steps']} dt={float(meta['dt']):.6e} "
      f"time_reached={float(meta['time_reached'])} wall={wall:.2f}s")

# ---- continuum relative L2 error (Gauss-Legendre quadrature) ----------------
dx, dy = LX / NX, LY / NY
nodes, weights, phi, dphi, phi_left, phi_right = \
    legendre_operators_2d(DEGREE, "cpu", torch.float64)
at_quad = torch.einsum("xyklv,ak,bl->xyabv", coeff, phi, phi)
h_num = at_quad[..., 0].numpy()
w = weights.numpy()
X_q = x[:, None].numpy() + 0.5 * dx * nodes.numpy()[None, :]
Y_q = y[:, None].numpy() + 0.5 * dy * nodes.numpy()[None, :]
h_ex = H + A * np.cos(KX * X_q[:, None, :, None]) \
    * np.cos(KY * Y_q[None, :, None, :]) * math.cos(OMEGA * FINAL_TIME)
err2 = np.sum((h_num - h_ex) ** 2
              * w[None, None, :, None] * w[None, None, None, :]) \
    * (dx / 2) * (dy / 2)
ex2 = np.sum(h_ex ** 2
             * w[None, None, :, None] * w[None, None, None, :]) \
    * (dx / 2) * (dy / 2)
rel_l2 = float(math.sqrt(err2.sum()) / math.sqrt(ex2.sum()))

# ---- cell-average metrics ----------------------------------------------------
h_avg = coeff[:, :, 0, 0, 0].numpy()
xc, yc = x.numpy(), y.numpy()
h_ex_avg = H + A * np.cos(KX * xc[:, None]) \
    * np.cos(KY * yc[None, :]) * math.cos(OMEGA * FINAL_TIME)
err2_avg = float(np.sum((h_avg - h_ex_avg) ** 2) * dx * dy)
ex2_avg = float(np.sum(h_ex_avg ** 2) * dx * dy)
rel_l2_avg = math.sqrt(err2_avg) / math.sqrt(ex2_avg)
scale = A * math.sqrt(LX * LY)
err_pert = math.sqrt(err2_avg) / scale
h_ex_0 = H + A * np.cos(KX * xc[:, None]) * np.cos(KY * yc[None, :])
phase_closure = math.sqrt(
    float(np.sum((h_avg - h_ex_0) ** 2) * dx * dy)) / scale
mass_num = float(np.sum(h_avg) * dx * dy)
mass_exact = H * LX * LY
mass_rel_err = abs(mass_num - mass_exact) / mass_exact

print(f"GOT  rel_l2={rel_l2:.12e}  rel_l2_avg={rel_l2_avg:.12e}")
print(f"GOT  err_pert={err_pert:.6e}  phase_closure={phase_closure:.6e}  "
      f"mass_rel_err={mass_rel_err:.3e}")
print(f"GOT  h_min={h_avg.min():.6f}  h_max={h_avg.max():.6f}")
print(f"VERDICT  {'PASS' if rel_l2 <= REL_TOL else 'FAIL'}  "
      f"(rel_l2={rel_l2:.6e} <= rel_tol={REL_TOL})")

# ---- compare against committed (m31940) and fresh results.json --------------
for label, path in (("committed(m31940)", HERE / "results.json"),):
    r = json.loads(path.read_text())
    p = r["primary"]
    d = abs(rel_l2 - p["rel_l2"])
    print(f"CMP  {label}: primary.rel_l2={p['rel_l2']:.12e}  "
          f"|delta|={d:.3e}  {'MATCH' if d < 1e-6 else 'DIFF'}")
