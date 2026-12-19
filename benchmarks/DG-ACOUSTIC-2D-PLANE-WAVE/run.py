#!/usr/bin/env python3
"""One-click runner for DG-ACOUSTIC-2D-PLANE-WAVE (m33426, R1).

Runs the *committed* TensorDG modal-DG acoustic solver
(``tensordg.acoustics.solve_acoustic_2d``) on the 2-D linear acoustic system

    dp/dt + rho c^2 (du/dx + dv/dy) = 0
    du/dt + (1/rho) dp/dx           = 0
    dv/dt + (1/rho) dp/dy           = 0

with the right-going plane sine-wave initial data

    p(x, y, 0) = sin(k x),   u = p/(rho c),   v = 0,   k = 2 pi / wavelength,

on the periodic box ``[0, 1]^2``, marched for one period ``T = 1`` (``c = 1``).
The exact solution is ``p = sin(k (x - c t))``, ``u = p/(rho c)``, ``v = 0``;
after one period the wave has travelled exactly one wavelength, so the exact
final state equals the initial state (self-anchored reference).

Quantities measured (see ``case.json`` "ref"):

* **phase speed** ``c_num`` from the unwrapped phase of the k-mode Fourier
  coefficient ``P(t) = int p e^{-ikx} dxdy`` sampled at
  ``t in {0, 0.25, 0.5, 0.75, 1.0} T``;
* **amplitude retention**: ``max|p|`` at ``t = T`` (the spec's definition) and
  the k-mode Fourier amplitude ``|P(T)|/|P(0)|`` (physical, free of the
  quadrature-grid peak-undersampling bias);
* **relative L2 error** of the pressure at ``t = T`` for every ``(nx, degree)``;
* **convergence order** ``log2(err(nx=8)/err(nx=16))`` for P2 and P3.

The runner drives the committed solver and records whatever it produces -- it
does NOT evaluate the exact solution against itself.

Exit code 0 iff every predeclared gate (``GATES``) passes.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

# ---------------------------------------------------------------------------
# predeclared gates (fixed BEFORE inspecting any result)
# ---------------------------------------------------------------------------
# G1: the spec's declared gate (tolerance block): relative L2 error of the
#     pressure after one period (nx=16, P2) <= rel_tol.  ref = 0, so the
#     comparison is absolute: rel_l2 <= rel_tol.
# G2: phase speed within rel_tol of the exact value 1.0.
# G3: amplitude retention max|p| (nx=16, P2) within rel_tol of 1.0.
# G4: relative L2 error (nx=16, P3) <= rel_tol (same quantity class as G1).
# G5: convergence order (P2) within ORDER_TOL of the design order 3.
# G6: convergence order (P3) within ORDER_TOL of the design order 4.
#
# Rationale for ORDER_TOL (G5/G6): the design order p+1 is an *asymptotic*
# value; a single refinement step (nx 8 -> 16, i.e. cpw 8 -> 16) is a
# pre-asymptotic estimator carrying an O(h) error.  The design mission's own
# smoke run (m33417) measured 3.02 / 3.98 (0.67% / 0.5% off design), so a
# 0.1% band on this quantity is not a meaningful gate.  5% is a reasonable
# band for a single-step order estimate.  The spec's tolerance block scopes
# the 0.001 gate explicitly to the L2-error quantity, not to the order.
ORDER_TOL = 0.05


def _wrap_pi(a: float) -> float:
    """Wrap an angle to (-pi, pi]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _fourier_kmode(p: "torch.Tensor", x: "torch.Tensor", w2: "torch.Tensor",
                    k: float) -> complex:
    """k-mode Fourier coefficient ``int p e^{-ikx} dxdy`` on the quad grid."""
    import torch
    phase = torch.exp(-1j * k * x)
    return complex(torch.sum(p * phase * w2))


def run_one(nx: int, ny: int, degree: int, c: float, rho: float, cfl: float,
            final_time: float, length_x: float, length_y: float,
            k: float, snap_fracs) -> dict:
    import torch
    from tensordg.acoustics import AcousticMedium, solve_acoustic_2d

    medium = AcousticMedium(rho=rho, c=c)

    def initial_state(x, y):
        p = torch.sin(k * x)          # sin(k (x - c*0))
        u = p / (rho * c)             # right-going: u = p/(rho c)
        v = torch.zeros_like(p)
        return torch.stack([p, u, v], dim=-1)

    snap_times = [f * final_time for f in [0.0] + [f for f in snap_fracs if f > 0.0]]
    t0 = time.time()
    res = solve_acoustic_2d(
        initial_state, nx=nx, ny=ny, degree=degree,
        final_time=final_time, length_x=length_x, length_y=length_y,
        medium=medium, cfl=cfl, snapshot_times=snap_times,
        dtype=torch.float64, device="cpu",
    )
    wall = time.time() - t0

    x, y = res.quadrature_grid()
    w = res.ops["weights"]                       # 1-D GL weights on [-1, 1]
    w2 = (res.hx / 2.0) * (res.hy / 2.0) * torch.outer(w, w)
    w2 = w2.reshape(1, 1, w.numel(), w.numel())

    # ---- phase speed from the unwrapped k-mode phase ----------------------
    fracs = [0.0] + [f for f in snap_fracs if f > 0.0]
    # ensure the final time is present
    if not any(abs(f - 1.0) < 1e-12 for f in fracs):
        fracs.append(1.0)
    fracs = sorted(set(round(f, 12) for f in fracs))

    P = {}
    for f in fracs:
        t = f * final_time
        # nearest stored snapshot
        key = min(res.snapshots.keys(), key=lambda tt: abs(tt - t))
        if abs(key - t) > 1e-9 * max(1.0, final_time):
            raise RuntimeError(f"snapshot missing for t={t}")
        p = res.pressure(res.snapshots[key])
        P[f] = _fourier_kmode(p, x, w2, k)

    phi = {f: math.atan2(P[f].imag, P[f].real) for f in fracs}
    # sequential unwrap
    phi_u = {}
    prev = None
    for f in fracs:
        if prev is None:
            phi_u[f] = phi[f]
        else:
            phi_u[f] = phi_u[prev] + _wrap_pi(phi[f] - phi[prev])
        prev = f

    c_num_list = []
    for f in fracs:
        if f <= 0.0:
            continue
        c_num_list.append(-(phi_u[f] - phi_u[0.0]) / (k * f * final_time))
    c_num = sum(c_num_list) / len(c_num_list)
    c_num_spread = max(c_num_list) - min(c_num_list)

    # ---- amplitude and L2 error at t = T -----------------------------------
    pT = res.pressure(res.snapshots[min(res.snapshots, key=lambda tt: abs(tt - final_time))])
    amp_max = float(torch.max(torch.abs(pT)))
    amp_fourier = abs(P[1.0]) / abs(P[0.0])

    # exact final state: p = sin(k (x - c T)) = sin(k x) (c T = 1 wavelength),
    # u = p/(rho c), v = 0.  relative_l2_error expects the full (p, u, v) state.
    p_exact_T = torch.sin(k * (x - c * final_time))
    u_exact_T = p_exact_T / (rho * c)
    v_exact_T = torch.zeros_like(p_exact_T)
    exact_state_T = torch.stack([p_exact_T, u_exact_T, v_exact_T], dim=-1)
    rel_l2 = float(res.relative_l2_error(exact_state_T, component=0))

    return {
        "nx": nx, "ny": ny, "degree": degree,
        "n_steps": int(res.n_steps), "dt": float(res.dt),
        "wall_s": wall,
        "phase_speed": c_num,
        "phase_speed_spread": c_num_spread,
        "amp_max_tT": amp_max,
        "amp_fourier_tT": amp_fourier,
        "rel_l2_pressure_tT": rel_l2,
    }


def main() -> int:
    import torch  # noqa: F401  (import check)
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--degree", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--final-time", type=float, default=1.0)
    args = ap.parse_args()

    with open(os.path.join(HERE, "case.json")) as f:
        case = json.load(f)
    par = case["params"]
    c = float(par["c"]); rho = float(par["rho"]); cfl = float(par["cfl"])
    ny = int(par["ny"]); length_x = float(par["length_x"]); length_y = float(par["length_y"])
    k = float(par["wavenumber"])
    rel_tol = float(case["tolerance"]["rel_tol"])
    final_time = args.final_time

    snap_fracs = [0.25, 0.5, 0.75, 1.0]

    runs = {}
    for degree in args.degree:
        for nx in args.nx:
            tag = f"P{degree}_nx{nx}"
            print(f"[run] {tag} ...", flush=True)
            r = run_one(nx, ny, degree, c, rho, cfl, final_time,
                        length_x, length_y, k, snap_fracs)
            runs[tag] = r
            print(f"[run] {tag}: c_num={r['phase_speed']:.6f} "
                  f"amp_max={r['amp_max_tT']:.6f} rel_l2={r['rel_l2_pressure_tT']:.3e} "
                  f"({r['wall_s']:.1f}s)", flush=True)

    # ---- convergence orders ------------------------------------------------
    def err(degree, nx):
        return runs[f"P{degree}_nx{nx}"]["rel_l2_pressure_tT"]

    orders = {}
    for degree in args.degree:
        if len(args.nx) >= 2:
            e_coarse = err(degree, args.nx[0])
            e_fine = err(degree, args.nx[1])
            orders[f"P{degree}"] = math.log2(e_coarse / e_fine)

    # ---- assemble got / ref / rel_error ------------------------------------
    got = {
        "phase_speed_P2_nx16": runs["P2_nx16"]["phase_speed"],
        "amp_max_P2_nx16": runs["P2_nx16"]["amp_max_tT"],
        "amp_fourier_P2_nx16": runs["P2_nx16"]["amp_fourier_tT"],
        "rel_l2_P2_nx8": runs["P2_nx8"]["rel_l2_pressure_tT"],
        "rel_l2_P2_nx16": runs["P2_nx16"]["rel_l2_pressure_tT"],
        "rel_l2_P3_nx8": runs["P3_nx8"]["rel_l2_pressure_tT"],
        "rel_l2_P3_nx16": runs["P3_nx16"]["rel_l2_pressure_tT"],
        "order_P2": orders.get("P2"),
        "order_P3": orders.get("P3"),
        "order_P1": orders.get("P1"),
    }
    ref = {
        "phase_speed_P2_nx16": 1.0,
        "amp_max_P2_nx16": 1.0,
        "rel_l2_P2_nx16": 0.0,
        "rel_l2_P3_nx16": 0.0,
        "order_P2": 3.0,
        "order_P3": 4.0,
    }

    def relerr(g, r):
        if r == 0.0:
            return abs(g)          # ref = 0 -> absolute comparison
        return abs(g - r) / abs(r)

    rel_error = {q: relerr(got[q], ref[q]) for q in ref}

    # ---- gates -------------------------------------------------------------
    gates = {
        "G1_rel_l2_P2_nx16": got["rel_l2_P2_nx16"] <= rel_tol,
        "G2_phase_speed": rel_error["phase_speed_P2_nx16"] <= rel_tol,
        "G3_amp_max": rel_error["amp_max_P2_nx16"] <= rel_tol,
        "G4_rel_l2_P3_nx16": got["rel_l2_P3_nx16"] <= rel_tol,
        "G5_order_P2": rel_error["order_P2"] <= ORDER_TOL,
        "G6_order_P3": rel_error["order_P3"] <= ORDER_TOL,
    }
    verdict = "PASS" if all(gates.values()) else "FAIL"

    results = {
        "case": case["code"],
        "mission_id": "m33426",
        "round": 1,
        "solver": "tensordg.acoustics.solve_acoustic_2d (committed)",
        "params": {**par, "nx": args.nx, "degree": args.degree,
                   "final_time": final_time},
        "runs": runs,
        "orders": orders,
        "got": got,
        "ref": ref,
        "rel_error": rel_error,
        "tolerance": {"rel_tol": rel_tol, "order_tol": ORDER_TOL,
                      "quantity": case["tolerance"]["quantity"]},
        "gates": gates,
        "verdict": verdict,
    }
    out = os.path.join(HERE, "results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[done] verdict={verdict}  gates={gates}")
    print(f"[done] wrote {out}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
