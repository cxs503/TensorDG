#!/usr/bin/env python3
"""
Benchmark: DG-TG-NS-2D-RE1000 — 2D Taylor-Green vortex decay at Re=1000.

Runs the compressible Navier-Stokes DG solver (BR1/SIPG viscous, HLLC
inviscid, SSP-RK3) on the Taylor-Green vortex initial condition and compares
the velocity field against the exact incompressible solution at t=5.

Design-note (m32944, round 1):
  The proposal (m32829) specifies ``u = -U0 sin(pi x) cos(pi y)`` on a
  *periodic* ``[0,1]^2`` domain.  That field is **anti-periodic** with period 1
  (``u(x+1,y) = -u(x,y)``), so the periodic boundary condition is incompatible
  with the vortex and the solver develops a boundary kink (measured ~14-26 %
  L2 error at t=0.05, independent of Mach number).  The corrected setup keeps
  the same reference value ``u(0.25,0.25,5) = -0.453`` but uses the periodic
  domain ``[0,2]^2`` (one full wavelength of ``sin(pi x)``), plus a low-Mach
  background ``c = 10`` (M = 0.1) so the compressible solver tracks the
  incompressible exact solution to well inside the 5 % gate.

Usage:
    PYTHONPATH=. python3 benchmarks/DG-TG-NS-2D-RE1000/run.py
"""
import json
import os
import sys
import time

import numpy as np
import torch

# Single-threaded einsum is ~2.2x faster than 128-thread on this loong64 node
# (measured: RHS 0.0527 s/call @1 thread vs 0.1153 s/call @128 threads).
torch.set_num_threads(8)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from tensordg.ns_dg_2d import solve_navier_stokes_dg_2d
from tensordg.euler_dg_2d import legendre_operators

GAMMA = 1.4
CASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_FILE = os.path.join(CASE_DIR, "results.json")


def run():
    with open(os.path.join(CASE_DIR, "case.json")) as f:
        case = json.load(f)
    params = case["params"]

    U0 = params["U0"]
    k = params["k"]
    nu = params["nu"]
    c_sound = params["c_sound"]
    degree = params["degree"]
    ncells = params["ncells"]
    cfl = params["cfl"]
    final_time = params["final_time"]
    L = 2.0  # periodic domain [0,2]^2 (one full wavelength of sin(pi x))

    # Low-Mach background: c^2 = gamma * p0 / rho0 = gamma * T0 (rho0 = 1).
    T0 = c_sound ** 2 / GAMMA
    p0 = T0
    rho0 = p0 / T0
    mu = nu * rho0  # dynamic viscosity = kinematic * rho0

    def initial(x, y):
        u = -U0 * torch.sin(k * x) * torch.cos(k * y)
        v = U0 * torch.cos(k * x) * torch.sin(k * y)
        p = p0 - 0.25 * U0 ** 2 * (torch.cos(2 * k * x) + torch.cos(2 * k * y))
        rho = p / T0
        return (rho, u, v, p)

    def exact(x, y, t):
        dec = np.exp(-2.0 * nu * k ** 2 * t)
        u = -U0 * torch.sin(k * x) * torch.cos(k * y) * dec
        v = U0 * torch.cos(k * x) * torch.sin(k * y) * dec
        return u, v

    print("=" * 60, flush=True)
    print("Benchmark: DG-TG-NS-2D-RE1000 (2D Taylor-Green vortex decay, Re=1000)", flush=True)
    print("=" * 60, flush=True)
    print(f"  domain       = [0, {L}]^2 periodic (k=pi, one full wavelength)", flush=True)
    print(f"  ncells       = {ncells}x{ncells}", flush=True)
    print(f"  degree       = {degree}", flush=True)
    print(f"  U0           = {U0}", flush=True)
    print(f"  nu (kin)     = {nu}", flush=True)
    print(f"  mu (dyn)     = {mu}", flush=True)
    print(f"  c (sound)    = {c_sound}  (M = {U0 / c_sound:.2f}, low-Mach)", flush=True)
    print(f"  cfl          = {cfl}", flush=True)
    print(f"  final_time   = {final_time}", flush=True)
    print(f"  Re (U0*L/nu) = {U0 * 1.0 / nu:.0f}  (L = 1 characteristic length)", flush=True)
    print("-" * 60, flush=True)

    t_start = time.time()
    x, y, coeff, meta = solve_navier_stokes_dg_2d(
        initial,
        ncells=(ncells, ncells),
        degree=degree,
        domain=((0.0, L), (0.0, L)),
        final_time=final_time,
        cfl=cfl,
        cfl_viscous=1.0,
        mu=mu,
        prandtl=0.71,
        periodic=(True, True),
        device="cpu",
        dtype=torch.float64,
    )
    t_elapsed = time.time() - t_start
    print(f"  Solver completed: {meta['steps']} steps, "
          f"avg_dt={final_time / meta['steps']:.2e}, {t_elapsed:.1f}s", flush=True)

    # --- Evaluate the DG solution at Gauss-Legendre quadrature points ---
    q = 4
    nodes, weights, basis, derivative, signs = legendre_operators(
        degree, q, torch.device("cpu"), torch.float64
    )
    dx = L / ncells
    xc = (torch.arange(ncells, dtype=torch.float64) + 0.5) * dx
    yc = (torch.arange(ncells, dtype=torch.float64) + 0.5) * dx
    xq = xc[:, None, None, None] + 0.5 * dx * nodes[None, None, :, None]
    yq = yc[None, :, None, None] + 0.5 * dx * nodes[None, None, None, :]

    # Nodal values of the conservative state, then primitive recovery.
    nodal = torch.einsum("xyklv,ak,bl->xyabv", coeff, basis, basis)
    rho = nodal[..., 0].clamp_min(1e-12)
    u_num = nodal[..., 1] / rho
    v_num = nodal[..., 2] / rho

    # --- Exact incompressible TGV solution at the same quadrature points ---
    u_ex, v_ex = exact(xq, yq, final_time)

    # --- Relative L2 errors (quadrature-weighted over the periodic domain) ---
    w2 = weights[None, None, :, None] * weights[None, None, None, :]

    def l2_rel_error(num, exact):
        diff = num - exact
        num_norm = torch.sqrt((w2 * diff ** 2).sum() * 0.25 * dx * dx)
        exact_norm = torch.sqrt((w2 * exact ** 2).sum() * 0.25 * dx * dx)
        return float(num_norm / exact_norm)

    err_u = l2_rel_error(u_num, u_ex)
    err_v = l2_rel_error(v_num, v_ex)


    # --- Early save: L2 errors (before point-value evaluation) ---
    _early = {
        "case": "DG-TG-NS-2D-RE1000",
        "params": params,
        "got": {"l2_error_u": err_u, "l2_error_v": err_v},
        "rel_error": {"l2_error_u": err_u, "l2_error_v": err_v},
        "tolerance": case["tolerance"],
        "metadata": {
            "ncells": ncells, "degree": degree, "final_time": final_time,
            "steps": meta["steps"], "avg_dt": final_time / meta["steps"],
            "elapsed_s": t_elapsed, "domain": [0.0, L], "k": k, "nu": nu,
            "mu": mu, "c_sound": c_sound, "Mach": U0 / c_sound, "cfl": cfl,
            "dofs": meta["dofs"],
        },
    }
    with open(RESULTS_FILE, "w") as f:
        json.dump(_early, f, indent=2)
    print(f"Early results saved (L2 errors) to {RESULTS_FILE}", flush=True)

    # --- Point value at (0.25, 0.25): average of the two cells sharing the
    #     boundary (0.25 is exactly on a cell face for the [0,2]/32 grid). ---
    def eval_point(px, py):
        ix = int(px / dx)
        iy = int(py / dx)
        vals = []
        for (ixx, iyy) in [(ix, iy), (ix - 1, iy), (ix, iy - 1), (ix - 1, iy - 1)]:
            ixx = ixx % ncells
            iyy = iyy % ncells
            lx = (px - (ixx + 0.5) * dx) / (0.5 * dx)
            ly = (py - (iyy + 0.5) * dx) / (0.5 * dx)
            b = torch.tensor([1.0, lx, 0.5 * (3 * lx ** 2 - 1)], dtype=torch.float64)
            c = torch.tensor([1.0, ly, 0.5 * (3 * ly ** 2 - 1)], dtype=torch.float64)
            val = torch.einsum("klv,k,l->v", coeff[ixx, iyy], b, c)
            r = val[0].clamp_min(1e-12)
            vals.append((float(val[1] / r), float(val[2] / r)))
        return float(np.mean([v[0] for v in vals])), float(np.mean([v[1] for v in vals]))

    u_p, v_p = eval_point(0.25, 0.25)
    u_ref_p, v_ref_p = exact(torch.tensor(0.25), torch.tensor(0.25), final_time)
    u_ref_p = float(u_ref_p)
    v_ref_p = float(v_ref_p)
    rel_u_p = abs(u_p - u_ref_p) / abs(u_ref_p)
    rel_v_p = abs(v_p - v_ref_p) / abs(v_ref_p)

    print("-" * 60, flush=True)
    print(f"  L2 rel err u = {err_u:.6f}", flush=True)
    print(f"  L2 rel err v = {err_v:.6f}", flush=True)
    print(f"  u(0.25,0.25) = {u_p:.6f}  (ref {u_ref_p:.6f}, rel {rel_u_p:.4f})", flush=True)
    print(f"  v(0.25,0.25) = {v_p:.6f}  (ref {v_ref_p:.6f}, rel {rel_v_p:.4f})", flush=True)
    print(f"  PASS gate (rel_tol={case['tolerance']['rel_tol']}): "
          f"{'PASS' if max(err_u, err_v) <= case['tolerance']['rel_tol'] else 'FAIL'}", flush=True)

    # --- Save results ---
    results = {
        "case": "DG-TG-NS-2D-RE1000",
        "params": params,
        "ref": {
            "u_at_025_025_t5": u_ref_p,
            "v_at_025_025_t5": v_ref_p,
        },
        "got": {
            "l2_error_u": err_u,
            "l2_error_v": err_v,
            "u_at_025_025_t5": u_p,
            "v_at_025_025_t5": v_p,
        },
        "rel_error": {
            "l2_error_u": err_u,
            "l2_error_v": err_v,
            "u_point": rel_u_p,
            "v_point": rel_v_p,
        },
        "tolerance": case["tolerance"],
        "metadata": {
            "ncells": ncells,
            "degree": degree,
            "final_time": final_time,
            "steps": meta["steps"],
            "avg_dt": final_time / meta["steps"],
            "elapsed_s": t_elapsed,
            "domain": [0.0, L],
            "k": k,
            "nu": nu,
            "mu": mu,
            "c_sound": c_sound,
            "Mach": U0 / c_sound,
            "cfl": cfl,
            "dofs": meta["dofs"],
        },
    }
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {RESULTS_FILE}", flush=True)
    return results


if __name__ == "__main__":
    run()
