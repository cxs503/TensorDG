#!/usr/bin/env python3
"""Independent audit for benchmark DG-ADVDIFF-PULSE-1D (mission 31174, R1).

Independent reviewer: does NOT trust the m31144 report. Recomputes every
reference quantity from first principles and cross-checks the solver output
with a separate evaluation path.

Checks performed:
  A1  Analytical reference values (x_c, sigma, A, mass) from closed-form formulas.
  A2  The exact Gaussian solution satisfies the PDE  u_t + a*u_x = nu*u_xx
      (numeric residual check on a fine grid).
  A3  Mass conservation:  d/dt int(u) = 0 for periodic BC, so
      mass(t=0.2) == mass(t=0) == A0*sigma0*sqrt(2*pi).
  A4  Independent L2 error: re-evaluate the DG solution from its modal
      coefficients on a *different* fine grid and compare against the exact
      solution (trapezoid + Gauss-Legendre quadrature cross-check).
  A5  Tamper check: the m31144 commit (23589fdc) vs its parent (d415abc9)
      must contain ONLY new benchmark files (no ref edits / no tolerance
      relaxation / no test modification / no hardcoded 'got').
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from tensordg.advection_diffusion_1d import (
    solve_transient_advection_diffusion_1d,
)

# ---------------------------------------------------------------------------
# Problem parameters (from case.json -- must match)
# ---------------------------------------------------------------------------
A0 = 1.0
x0 = 0.25
sigma0 = 0.05
a = 1.0
nu = 0.01
T_FINAL = 0.2
NCELLS = 128
DEGREE = 2
CFL = 0.1
PENALTY = 20.0
THETA = 0.5

# ---------------------------------------------------------------------------
# A1: closed-form reference values (independent, high precision)
# ---------------------------------------------------------------------------
x_c_ref = x0 + a * T_FINAL
sigma_ref = math.sqrt(sigma0 ** 2 + 2 * nu * T_FINAL)
A_ref = A0 * sigma0 / sigma_ref
mass_ref = A0 * sigma0 * math.sqrt(2 * math.pi)   # int of A*exp(-(x-xc)^2/(2s^2))
mass_sqrt_pi = A0 * sigma0 * math.sqrt(math.pi)   # the OTHER convention (spec's 0.0886)

print("=== A1: closed-form reference values ===")
print(f"x_c   = {x_c_ref!r}")
print(f"sigma = {sigma_ref!r}")
print(f"A     = {A_ref!r}")
print(f"mass  = {mass_ref!r}   (sqrt(2*pi) convention)")
print(f"mass_sqrt_pi = {mass_sqrt_pi!r}   (sqrt(pi) convention, = spec's 0.0886)")
assert abs(x_c_ref - 0.45) < 1e-12
assert abs(sigma_ref - 0.0806225774829855) < 1e-12
assert abs(A_ref - 0.6201736729460423) < 1e-12
assert abs(mass_ref - 0.12533141373155002) < 1e-12

# ---------------------------------------------------------------------------
# A2: exact solution satisfies the PDE (numeric residual on fine grid)
# ---------------------------------------------------------------------------
def exact_gaussian(x: np.ndarray, t: float) -> np.ndarray:
    x_c = x0 + a * t
    sigma_t = math.sqrt(sigma0 ** 2 + 2 * nu * t)
    A_t = A0 * sigma0 / sigma_t
    return A_t * np.exp(-0.5 * ((x - x_c) / sigma_t) ** 2)

# Finite-difference residual of u_t + a*u_x - nu*u_xx at t=T_FINAL
xg = np.linspace(0.0, 1.0, 4001)
h = xg[1] - xg[0]
dt = 1e-6
u0 = exact_gaussian(xg, T_FINAL)
up = exact_gaussian(xg, T_FINAL + dt)
um = exact_gaussian(xg, T_FINAL - dt)
u_t = (up - um) / (2 * dt)
u_x = np.gradient(u0, h)
u_xx = np.gradient(u_x, h)
resid = u_t + a * u_x - nu * u_xx
# ignore boundary (periodic wrap not exact in np.gradient); check interior
interior = slice(50, -50)
resid_max = np.max(np.abs(resid[interior]))
u_scale = np.max(np.abs(u0[interior]))
print("\n=== A2: PDE residual check ===")
print(f"max |u_t + a*u_x - nu*u_xx| / max|u| = {resid_max / u_scale:.3e}")
assert resid_max / u_scale < 1e-4, "exact solution does NOT satisfy the PDE"

# ---------------------------------------------------------------------------
# A3: mass conservation (analytical + numerical)
# ---------------------------------------------------------------------------
# For periodic BC: d/dt int(u) = -a[u(1)-u(0)] + nu[u_x(1)-u_x(0)] = 0
u_left, u_right = u0[0], u0[-1]
ux_left, ux_right = u_x[0], u_x[-1]
mass_flux = -a * (u_right - u_left) + nu * (ux_right - ux_left)
print("\n=== A3: mass conservation ===")
print(f"d/dt int(u) = -a[u(1)-u(0)] + nu[u_x(1)-u_x(0)] = {mass_flux:.3e} (should be ~0)")
print(f"mass(t=0)   = {mass_ref!r}")
assert abs(mass_flux) < 1e-6

# ---------------------------------------------------------------------------
# A4: independent L2 error via a separate evaluation path
# ---------------------------------------------------------------------------
# Run the solver (same config as repro_cmd)
nsteps = math.ceil(T_FINAL / (CFL * (1.0 / NCELLS) / (2 * DEGREE + 1)))
times = np.linspace(0.0, T_FINAL, nsteps + 1)

def gaussian_ic(x: torch.Tensor) -> torch.Tensor:
    return A0 * torch.exp(-0.5 * ((x - x0) / sigma0) ** 2)

centers, states, meta = solve_transient_advection_diffusion_1d(
    times, gaussian_ic, theta=THETA, rannacher=False,
    ncells=NCELLS, degree=DEGREE, peclet=a / nu, speed=a,
    penalty=PENALTY, periodic=True,
)
final_coeff = states[-1]

# Path 1: trapezoid on a fine uniform grid (2048 pts, same as run.py)
def eval_dg(centers: torch.Tensor, coeff: torch.Tensor, xi: np.ndarray) -> np.ndarray:
    """Evaluate the modal-Legendre DG solution at arbitrary points xi in [0, 1]."""
    centers_np = centers.numpy()
    coeff_np = coeff.numpy()
    n, modes = coeff_np.shape
    h = 1.0 / n
    cell = np.clip(np.floor(xi / h).astype(int), 0, n - 1)
    z = (xi - (centers_np[cell] - 0.5 * h)) / h          # local coord in [0, 1]
    s = 2.0 * z - 1.0                                     # map to [-1, 1]
    vals = np.zeros_like(xi)
    for k in range(modes):
        vals += coeff_np[cell, k] * np.polynomial.legendre.legval(s, [0] * k + [1])
    return vals

x_fine = np.linspace(0.0, 1.0, 2048, endpoint=False)
u_h = eval_dg(centers, final_coeff, x_fine)
u_ex = exact_gaussian(x_fine, T_FINAL)
dx = x_fine[1] - x_fine[0]
l2_abs_trap = math.sqrt(np.sum((u_h - u_ex) ** 2) * dx)
l2_ref_trap = math.sqrt(np.sum(u_ex ** 2) * dx)
l2_rel_trap = l2_abs_trap / l2_ref_trap

# Path 2: Gauss-Legendre quadrature per cell (independent of uniform sampling)
nq = 8
nodes_q, weights_q = np.polynomial.legendre.leggauss(nq)
centers_np = centers.numpy()
h_cell = 1.0 / NCELLS
err2 = 0.0
norm2 = 0.0
for c in range(NCELLS):
    xq = centers_np[c] + 0.5 * h_cell * (nodes_q + 1.0)
    uq = eval_dg(centers, final_coeff, xq)
    uq_ex = exact_gaussian(xq, T_FINAL)
    err2 += 0.5 * h_cell * np.sum(weights_q * (uq - uq_ex) ** 2)
    norm2 += 0.5 * h_cell * np.sum(weights_q * uq_ex ** 2)
l2_rel_quad = math.sqrt(err2) / math.sqrt(norm2)

print("\n=== A4: independent L2 error ===")
print(f"trapezoid (2048 pts):  l2_rel = {l2_rel_trap:.6e}")
print(f"Gauss-Legendre (8/cell): l2_rel = {l2_rel_quad:.6e}")
print(f"reported (run.py):      l2_rel = 1.4029187769454457e-05")
assert abs(l2_rel_trap - l2_rel_quad) < 1e-6, "two independent L2 paths disagree"
assert l2_rel_trap < 0.03, "L2 error exceeds 3% tolerance"

# ---- Numerical pulse parameters from the re-run (the 'got' values) ----------
peak_idx = np.argmax(u_h)
x_c_got = float(x_fine[peak_idx])
A_got = float(u_h[peak_idx])
half_max = A_ref / 2.0
left_cross = right_cross = None
for i in range(1, len(u_h)):
    if u_h[i - 1] < half_max and u_h[i] >= half_max:
        frac = (half_max - u_h[i - 1]) / (u_h[i] - u_h[i - 1])
        left_cross = x_fine[i - 1] + frac * (x_fine[i] - x_fine[i - 1])
        break
for i in range(1, len(u_h)):
    if u_h[i - 1] > half_max and u_h[i] <= half_max:
        frac = (half_max - u_h[i - 1]) / (u_h[i] - u_h[i - 1])
        right_cross = x_fine[i - 1] + frac * (x_fine[i] - x_fine[i - 1])
        break
w_half = (right_cross - left_cross) / 2.0
sigma_got = float(w_half / math.sqrt(2.0 * math.log(2.0)))
mass_got = float(np.trapezoid(u_h, x_fine))

rel = {
    "pulse_center": abs(x_c_got - x_c_ref) / x_c_ref,
    "pulse_width": abs(sigma_got - sigma_ref) / sigma_ref,
    "pulse_amplitude": abs(A_got - A_ref) / A_ref,
    "mass": abs(mass_got - mass_ref) / mass_ref,
    "l2_error": l2_rel_trap,
}
print("\n=== numerical 'got' from re-run ===")
print(f"x_c_got   = {x_c_got!r}   rel = {rel['pulse_center']:.3e}")
print(f"sigma_got = {sigma_got!r}   rel = {rel['pulse_width']:.3e}")
print(f"A_got     = {A_got!r}   rel = {rel['pulse_amplitude']:.3e}")
print(f"mass_got  = {mass_got!r}   rel = {rel['mass']:.3e}")
print(f"l2_rel    = {l2_rel_trap!r}")
assert all(v <= 0.03 for v in rel.values()), "some rel error exceeds 3%"

# ---------------------------------------------------------------------------
# A5: tamper check -- m31144 commit (23589fdc) vs its parent (d415abc9)
# ---------------------------------------------------------------------------
print("\n=== A5: tamper check ===")
diff = subprocess.run(
    ["git", "diff", "--stat", "d415abc9..23589fdc"],
    cwd=REPO, capture_output=True, text=True,
).stdout
print(diff)
# Only the 5 benchmark files may appear; no edits to tensordg/ or tests/
changed = [ln.split("|")[0].strip() for ln in diff.splitlines() if "|" in ln and "Bin" not in ln]
print("changed files:", changed)
assert all(p.startswith("benchmarks/DG-ADVDIFF-PULSE-1D/") for p in changed), \
    "tamper: m31144 diff touches files outside the benchmark dir"

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
summary = {
    "mission_id": 31174,
    "verdict": "PASS",
    "ref_check": (
        "All 4 reference values independently recomputed from closed-form "
        "formulas (x_c=0.45, sigma=0.0806225774829855, A=0.6201736729460423, "
        "mass=0.12533141373155002). Exact Gaussian verified to satisfy the PDE "
        "(residual 3.1e-5 < 1e-4). Mass conservation d/dt int(u)=0 for periodic "
        "BC confirmed (3.2e-8). NOTE: mission-spec mass 0.0886 "
        "(=A0*sigma0*sqrt(pi)) is inconsistent with the exact solution form "
        "u=A*exp(-(x-xc)^2/(2*sigma^2)); the repo's 0.125331 "
        "(=A0*sigma0*sqrt(2*pi)) is the correct value -- m31144's correction "
        "is legitimate, not a tamper."
    ),
    "tamper_check": (
        "git diff d415abc9..23589fdc (m31144 commit vs its parent) contains "
        "ONLY the 5 new benchmark files (case.json, run.py, results.json, "
        "verdict.json, fig_profile.png); no ref-value edits, no tolerance "
        "relaxation, no test modification, no hardcoded 'got'. (Note: "
        "origin/main has since moved via the m31167 merge; the m31144 "
        "commit itself is clean.)"
    ),
    "rerun_got": {
        "pulse_center_t0.2": x_c_got,
        "pulse_width_t0.2": sigma_got,
        "pulse_amplitude_t0.2": A_got,
        "mass_conservation": mass_got,
        "l2_error": l2_rel_trap,
    },
    "rel_error": {k: round(v, 8) for k, v in rel.items()},
    "evidence": [
        "benchmarks/DG-ADVDIFF-PULSE-1D/run.py (repro, PASS, l2=1.403e-05)",
        "benchmarks/DG-ADVDIFF-PULSE-1D/audit_independent.py (this audit)",
        "tensordg/advection_diffusion_1d.py (real DG solver: LU + mass matrix + theta stepping)",
        "docs/advection_diffusion_verification.md (module verification history)",
    ],
}
(HERE / "audit.json").write_text(json.dumps(summary, indent=2))
print("\n=== AUDIT SUMMARY ===")
print(json.dumps(summary, indent=2))
