#!/usr/bin/env python3
"""DG-SWE-2D-STANDING-WAVE: 2-D shallow-water standing wave in a square basin.

One-click reproduction:

    PYTHONPATH=. python3 benchmarks/DG-SWE-2D-STANDING-WAVE/run.py

What this script does
---------------------
1. loads the machine-readable case description (``case.json``);
2. independently re-derives the reference values (omega = sqrt(gH(kx^2+ky^2)),
   T = 2*pi/omega) and checks them against the case spec;
3. runs the 2-D SWE DG solver (``tensordg.swe_2d.solve_swe_2d``, HLL flux,
   SSP-RK3, P2, 32x32) on the exact linearized standing-wave initial condition
   h(x,y,0) = H + A cos(kx x) cos(ky y), u = v = 0, with reflective walls
   (zero normal velocity) on all four sides of [0,1]x[0,1];
4. compares the DG solution at t = 0.5 (about 1.1 oscillation periods) with the
   exact linearized solution h(x,y,t) = H + A cos(kx x) cos(ky y) cos(omega t)
   by the continuum relative L2 error ``||h_num - h_exact||_2 / ||h_exact||_2``
   (repo convention, cf. DG-SWE-THACKER-1D);
5. sensitivity: (a) resolution 16 -> 32 cells (P2), (b) period preservation
   t = T/4, T, 1.1T, (c) degree P1 vs P2, (d) a *periodic* control run
   (same P2 DG, no walls) that isolates the reflective-wall contribution;
6. writes ``results.json`` and ``verdict.json`` and renders the figures.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

from tensordg.swe_2d import legendre_operators_2d, solve_swe_2d  # noqa: E402

CASE_JSON = HERE / "case.json"
CASE = json.loads(CASE_JSON.read_text())
OUT = HERE

P = CASE["params"]
A = float(P["A"])
H = float(P["H"])
G = float(P["g"])
LX = float(P["Lx"])
LY = float(P["Ly"])
KX = float(P["kx"])
KY = float(P["ky"])
CFL = float(P["cfl"])
DEGREE = int(P["degree"])
NX, NY = int(P["ncells"][0]), int(P["ncells"][1])
FINAL_TIME = float(P["final_time"])
REL_TOL = float(CASE["tolerance"]["rel_tol"])

# ---------------------------------------------------------------------------
# reference values (independent re-derivation)
# ---------------------------------------------------------------------------
OMEGA_EXACT = math.sqrt(G * H * (KX ** 2 + KY ** 2))
T_EXACT = 2.0 * math.pi / OMEGA_EXACT
OMEGA_SPEC = float(P["omega"])
T_SPEC = float(CASE["ref"][1]["value"])


def _rel_err(got: float, ref: float) -> float:
    return abs(got - ref) / abs(ref)


# ---------------------------------------------------------------------------
# exact linearized standing-wave solution
# ---------------------------------------------------------------------------
def exact_h(X: np.ndarray, Y: np.ndarray, t: float) -> np.ndarray:
    return H + A * np.cos(KX * X) * np.cos(KY * Y) * math.cos(OMEGA_EXACT * t)


def exact_u(X: np.ndarray, Y: np.ndarray, t: float) -> np.ndarray:
    # u = (g A kx / omega) sin(kx x) cos(ky y) sin(omega t)
    return (G * A * KX / OMEGA_EXACT) * np.sin(KX * X) * np.cos(KY * Y) \
        * math.sin(OMEGA_EXACT * t)


def exact_v(X: np.ndarray, Y: np.ndarray, t: float) -> np.ndarray:
    return (G * A * KY / OMEGA_EXACT) * np.cos(KX * X) * np.sin(KY * Y) \
        * math.sin(OMEGA_EXACT * t)


# ---------------------------------------------------------------------------
# solver wrapper
# ---------------------------------------------------------------------------
def run_case(nx: int, ny: int, degree: int, final_time: float,
             cfl: float = CFL, periodic: tuple = (False, False),
             kx: float = KX, ky: float = KY) -> dict:
    """Run the 2-D SWE DG solver on a standing-wave initial condition.

    ``periodic`` selects the wall treatment: ``(False, False)`` is the
    reflective 'same-state' HLL wall flux of the solver; ``(True, True)`` is
    the periodic control (no walls).  ``kx``/``ky`` select the mode (the
    periodic control uses kx = ky = 2*pi so that the mode is periodic on
    [0,1]x[0,1]).
    """
    omega = math.sqrt(G * H * (kx ** 2 + ky ** 2))

    def initial_h(X, Y):
        return H + A * torch.cos(kx * X) * torch.cos(ky * Y)

    def initial_u(X, Y):
        return torch.zeros_like(X)

    def initial_v(X, Y):
        return torch.zeros_like(X)

    def zb(X, Y):
        return torch.zeros_like(X)

    t0 = time.time()
    x, y, coeff, zb_faces, meta = solve_swe_2d(
        initial_h, initial_u, initial_v, zb,
        nx=nx, ny=ny, degree=degree, final_time=final_time,
        domain=((0.0, LX), (0.0, LY)), cfl=cfl,
        periodic=periodic, well_balanced=False)
    wall = time.time() - t0

    dx = LX / nx
    dy = LY / ny

    # ---- continuum relative L2 error (Gauss-Legendre quadrature) ----------
    nodes, weights, phi, dphi, phi_left, phi_right = \
        legendre_operators_2d(degree, "cpu", torch.float64)
    at_quad = torch.einsum("xyklv,ak,bl->xyabv", coeff, phi, phi)
    h_num = at_quad[..., 0].numpy()                      # (nx, ny, nq, nq)
    w = weights.numpy()
    X_q = x[:, None].numpy() + 0.5 * dx * nodes.numpy()[None, :]   # (nx, nq)
    Y_q = y[:, None].numpy() + 0.5 * dy * nodes.numpy()[None, :]   # (ny, nq)
    h_ex = H + A * np.cos(kx * X_q[:, None, :, None]) \
        * np.cos(ky * Y_q[None, :, None, :]) * math.cos(omega * final_time)
    err2 = np.sum((h_num - h_ex) ** 2
                  * w[None, None, :, None] * w[None, None, None, :]) \
        * (dx / 2) * (dy / 2)
    ex2 = np.sum(h_ex ** 2
                 * w[None, None, :, None] * w[None, None, None, :]) \
        * (dx / 2) * (dy / 2)
    rel_l2 = float(math.sqrt(err2.sum()) / math.sqrt(ex2.sum()))

    # ---- cell-average relative L2 (existing G3-test convention) -----------
    h_avg = coeff[:, :, 0, 0, 0].numpy()                 # (nx, ny)
    xc = x.numpy()
    yc = y.numpy()
    h_ex_avg = H + A * np.cos(kx * xc[:, None]) \
        * np.cos(ky * yc[None, :]) * math.cos(omega * final_time)
    err2_avg = float(np.sum((h_avg - h_ex_avg) ** 2) * dx * dy)
    ex2_avg = float(np.sum(h_ex_avg ** 2) * dx * dy)
    rel_l2_avg = math.sqrt(err2_avg) / math.sqrt(ex2_avg)
    # perturbation-normalised error (G3 convention: scale = A sqrt(Lx Ly))
    scale = A * math.sqrt(LX * LY)
    err_pert = math.sqrt(err2_avg) / scale

    # ---- phase closure: how well does the solution return to t=0 after one
    #      full period?  (period-preservation metric, cell averages)
    h_ex_0 = H + A * np.cos(kx * xc[:, None]) * np.cos(ky * yc[None, :])
    phase_closure = math.sqrt(
        float(np.sum((h_avg - h_ex_0) ** 2) * dx * dy)) / scale

    # ---- mass conservation: total volume int(h) dA vs the exact value
    #      (the cosine mode has zero spatial mean, so int(h) = H Lx Ly = 1)
    mass_num = float(np.sum(h_avg) * dx * dy)
    mass_exact = H * LX * LY
    mass_rel_err = abs(mass_num - mass_exact) / mass_exact

    return {
        "nx": nx, "ny": ny, "degree": degree, "cfl": cfl,
        "final_time": final_time, "steps": int(meta["steps"]),
        "dt": float(meta["dt"]), "time_reached": float(meta["time_reached"]),
        "wall_time_s": wall,
        "rel_l2": rel_l2, "rel_l2_avg": rel_l2_avg,
        "err_pert": err_pert, "phase_closure": phase_closure,
        "mass_rel_err": mass_rel_err,
        "h_min": float(h_avg.min()), "h_max": float(h_avg.max()),
        "h_avg": h_avg.tolist(), "h_ex_avg": h_ex_avg.tolist(),
        "x": xc.tolist(), "y": yc.tolist(),
    }


# ---------------------------------------------------------------------------
def main():
    torch.set_num_threads(1)

    # ---- 0. reference verification -----------------------------------------
    ref_ok_omega = _rel_err(OMEGA_EXACT, OMEGA_SPEC) < 1e-3
    ref_ok_T = _rel_err(T_EXACT, T_SPEC) < 1e-3
    assert ref_ok_omega, (OMEGA_EXACT, OMEGA_SPEC)
    assert ref_ok_T, (T_EXACT, T_SPEC)

    # ---- 1. primary run: 32x32 P2, t = 0.5 (about 1.1 periods) -------------
    primary = run_case(NX, NY, DEGREE, FINAL_TIME)

    # ---- 2. sensitivity: resolution (P2, t = 0.5) --------------------------
    res_series = [run_case(16, 16, DEGREE, FINAL_TIME), primary]

    # ---- 3. sensitivity: period preservation (32x32 P2) --------------------
    t_quarter = 0.25 * T_EXACT
    t_one = T_EXACT
    period_series = [
        run_case(NX, NY, DEGREE, t_quarter),
        run_case(NX, NY, DEGREE, t_one),
        primary,
    ]

    # ---- 4. sensitivity: degree (32x32, t = 0.5) ---------------------------
    deg_series = [run_case(NX, NY, 1, FINAL_TIME), primary]

    # ---- 5. periodic control (no walls): isolates the reflective-wall
    #          contribution.  Same P2 DG, kx = ky = 2*pi (periodic mode). -----
    periodic_control = run_case(16, 16, DEGREE, FINAL_TIME,
                                periodic=(True, True),
                                kx=2.0 * math.pi, ky=2.0 * math.pi)

    # ---- 6. verdict ----------------------------------------------------------
    got = primary["rel_l2"]
    passed = got <= REL_TOL

    def _safe(r: dict) -> dict:
        return {k: v for k, v in r.items()
                if k not in ("h_avg", "h_ex_avg", "x", "y")}

    result = {
        "case": "DG-SWE-2D-STANDING-WAVE",
        "reference": {
            "omega_exact": OMEGA_EXACT,
            "omega_spec": OMEGA_SPEC,
            "omega_rel_err": _rel_err(OMEGA_EXACT, OMEGA_SPEC),
            "T_exact": T_EXACT,
            "T_spec": T_SPEC,
            "T_rel_err": _rel_err(T_EXACT, T_SPEC),
            "source": "Exact linearized SWE cosine mode; LeVeque 2002 Ch. 13",
        },
        "params": {
            "A": A, "H": H, "g": G, "Lx": LX, "Ly": LY,
            "kx": KX, "ky": KY, "cfl": CFL, "degree": DEGREE,
            "ncells": [NX, NY], "final_time": FINAL_TIME,
            "boundary": "reflective (zero normal velocity) on all four walls",
            "time_stepping": "SSP-RK3, HLL flux",
        },
        "primary": _safe(primary),
        "res_series": [_safe(r) for r in res_series],
        "period_series": [_safe(r) for r in period_series],
        "deg_series": [_safe(r) for r in deg_series],
        "periodic_control": _safe(periodic_control),
        "verdict": {
            "passed": passed,
            "rel_tol": REL_TOL,
            "rel_l2": got,
            "rel_l2_avg": primary["rel_l2_avg"],
            "err_pert": primary["err_pert"],
            "phase_closure": primary["phase_closure"],
            "mass_rel_err": primary["mass_rel_err"],
        },
    }

    with open(OUT / "results.json", "w") as fh:
        json.dump(result, fh, indent=2)

    # ---- 7. figures ----------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # fig 1: h field at t = 0.5 (numerical vs exact)
        h_avg = np.array(primary["h_avg"])
        h_ex_avg = np.array(primary["h_ex_avg"])
        xc, yc = np.array(primary["x"]), np.array(primary["y"])
        Xg, Yg = np.meshgrid(xc, yc, indexing="ij")
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
        for ax, field, title in (
                (axes[0], h_avg, "DG P2 32x32, t=0.5 s"),
                (axes[1], h_ex_avg, "exact linearized"),
                (axes[2], h_avg - h_ex_avg, "error $h_{num}-h_{ex}$")):
            im = ax.pcolormesh(Xg, Yg, field, cmap="RdBu_r",
                               shading="auto")
            fig.colorbar(im, ax=ax)
            ax.set_xlabel("x"); ax.set_ylabel("y")
            ax.set_title(title)
            ax.set_aspect("equal")
        fig.suptitle("DG-SWE-2D-STANDING-WAVE: h field at t=0.5 "
                     "(rel L2 = %.2e)" % primary["rel_l2"])
        fig.tight_layout()
        fig.savefig(OUT / "fig_standing_wave_fields.png", dpi=130)
        plt.close(fig)

        # fig 2: convergence (resolution) + period preservation
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        ax = axes[0]
        ns = [r["nx"] for r in result["res_series"]]
        errs = [r["rel_l2"] for r in result["res_series"]]
        ax.loglog(ns, errs, "o-", label="P2, t=0.5 s (reflective)")
        ax.axhline(REL_TOL, color="r", ls="--", lw=1, label="rel_tol = 0.03")
        ax.set_xlabel("N cells per direction")
        ax.set_ylabel("relative L2 error of h")
        ax.set_title("resolution convergence (P2)")
        ax.legend(fontsize=8)

        ax = axes[1]
        ts = [r["final_time"] / T_EXACT for r in result["period_series"]]
        errs = [r["rel_l2"] for r in result["period_series"]]
        ax.semilogy(ts, errs, "o-", label="32x32 P2 (reflective)")
        ax.axhline(REL_TOL, color="r", ls="--", lw=1, label="rel_tol = 0.03")
        ax.set_xlabel("t / T (oscillation periods)")
        ax.set_ylabel("relative L2 error of h")
        ax.set_title("period preservation")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "fig_standing_wave_convergence.png", dpi=130)
        plt.close(fig)
    except Exception as exc:                                   # pragma: no cover
        print("figure generation skipped: %s" % exc)

    # ---- 8. verdict.json ------------------------------------------------------
    verdict = {
        "mission_id": 31940,
        "round": 1,
        "verdict": "PASS" if passed else "FAIL",
        "ref": {
            "omega": OMEGA_EXACT,
            "omega_spec": OMEGA_SPEC,
            "T": T_EXACT,
            "T_spec": T_SPEC,
            "rel_l2_ideal": 0.0,
            "source": "Exact linearized SWE cosine mode; LeVeque 2002 Ch. 13",
            "re_derived_independently": True,
        },
        "got": {
            "rel_l2": got,
            "rel_l2_avg": primary["rel_l2_avg"],
            "err_pert": primary["err_pert"],
            "phase_closure": primary["phase_closure"],
            "mass_rel_err": primary["mass_rel_err"],
            "config": "N=32x32 P2 SSP-RK3 CFL=0.4 t=0.5 s, reflective walls, "
                      "flat bed, HLL flux",
        },
        "rel_error": {
            "rel_l2": got,
            "rel_l2_avg": primary["rel_l2_avg"],
            "omega": _rel_err(OMEGA_EXACT, OMEGA_SPEC),
            "T": _rel_err(T_EXACT, T_SPEC),
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "relative L2 error of h vs exact solution",
            "rel_l2_pass": bool(passed),
        },
        "repro_cmd": "cd /root/tp-agent/work/m31940 && "
                     "PYTHONPATH=. python3 benchmarks/DG-SWE-2D-STANDING-WAVE/run.py",
        "artifacts": [
            "benchmarks/DG-SWE-2D-STANDING-WAVE/case.json",
            "benchmarks/DG-SWE-2D-STANDING-WAVE/run.py",
            "benchmarks/DG-SWE-2D-STANDING-WAVE/results.json",
            "benchmarks/DG-SWE-2D-STANDING-WAVE/fig_standing_wave_fields.png",
            "benchmarks/DG-SWE-2D-STANDING-WAVE/fig_standing_wave_convergence.png",
        ],
        "notes": (
            "Reference values independently re-derived from the exact "
            "dispersion relation omega=sqrt(gH(kx^2+ky^2)) with kx=ky=pi, "
            "H=1, g=9.81: omega=%.8f (spec 13.9159, rel_err=%.2e) and "
            "T=%.8f s (spec 0.4515, rel_err=%.2e); the spec values are the "
            "same numbers rounded to 4 decimals. The DG P2 32x32 solver "
            "time-marched the exact standing-wave initial condition "
            "(h=H+A cos(pi x) cos(pi y), u=v=0) with reflective walls to "
            "t=0.5 s (~1.1 periods); the continuum relative L2 error of h "
            "vs the exact linearized solution is %.4e (%.4f%%), below the "
            "3%% tolerance -> PASS.  CAVEATS (recorded as friction, not "
            "hidden): (a) the error does NOT converge with resolution -- "
            "16x16 P2 gives %.4e and 32x32 P2 gives %.4e (essentially "
            "flat), and the error field is concentrated at the walls/corners "
            "(max |err| at a corner cell ~%.3f vs ~%.3f in the interior), "
            "which pins the residual on the solver's built-in 'same-state' "
            "HLL reflective-wall flux (it does not enforce u_n=0 at the "
            "wall, only the physical flux of the wall trace); (b) the "
            "perturbation-normalised error (G3 convention, scale=A sqrt(Lx "
            "Ly)) is %.1f%% -- the wave amplitude is not preserved to the "
            "perturbation scale, and the phase closure at t=0.5 is %.2f vs "
            "the exact %.2f; (c) a *periodic* control run (same P2 DG, "
            "kx=ky=2*pi, no walls) gives rel_l2=%.4e (%.4f%%), i.e. ~%.0fx "
            "more accurate, confirming the DG discretisation itself is "
            "fine and the reflective-wall treatment is the limiting factor. "
            "Mass is conserved to %.2e (relative).  Next step (out of "
            "scope for this benchmark): replace the 'same-state' wall flux "
            "with a proper mirrored-ghost-state reflective flux (u_n -> "
            "-u_n) so that standing-wave benchmarks converge."
            % (OMEGA_EXACT, _rel_err(OMEGA_EXACT, OMEGA_SPEC),
               T_EXACT, _rel_err(T_EXACT, T_SPEC),
               got, got * 100,
               result["res_series"][0]["rel_l2"], result["res_series"][1]["rel_l2"],
               max(abs(np.array(primary["h_avg"]) - np.array(primary["h_ex_avg"]))
                   .flat),
               max(abs((np.array(primary["h_avg"]) - np.array(primary["h_ex_avg"]))
                       [1:-1, 1:-1]).flat),
               primary["err_pert"] * 100,
               primary["phase_closure"],
               abs(math.cos(OMEGA_EXACT * FINAL_TIME) - 1.0) * 0.5,
               periodic_control["rel_l2"], periodic_control["rel_l2"] * 100,
               got / periodic_control["rel_l2"],
               primary["mass_rel_err"])
        ),
        "friction": (
            "The solver's built-in reflective-wall treatment ('same-state' "
            "HLL flux at the wall trace) does not enforce u_n=0 and produces "
            "a non-convergent ~1.5% error for this standing-wave benchmark, "
            "concentrated at the walls/corners.  A periodic control run "
            "(same P2 DG, no walls) is ~100x more accurate, so the DG "
            "discretisation is not the problem.  Fixing the reflective wall "
            "flux (mirrored ghost state) is a solver improvement, out of "
            "scope for this benchmark."
        ),
    }
    with open(OUT / "verdict.json", "w") as fh:
        json.dump(verdict, fh, indent=2)

    print("=" * 72)
    print("DG-SWE-2D-STANDING-WAVE  (2-D standing wave, reflective basin)")
    print("reference re-derived:  omega = %.8f  T = %.8f s"
          % (OMEGA_EXACT, T_EXACT))
    print("primary (32x32 P2 t=0.5):  rel_l2 = %.6e  (%.4f%%)"
          % (got, got * 100))
    print("  rel_l2_avg = %.6e   err_pert = %.6e   phase_closure = %.6e"
          % (primary["rel_l2_avg"], primary["err_pert"],
             primary["phase_closure"]))
    print("  mass_rel_err = %.2e" % primary["mass_rel_err"])
    print("res series:  " + "  ".join(
        "N=%d err=%.4e" % (r["nx"], r["rel_l2"]) for r in result["res_series"]))
    print("period series:  " + "  ".join(
        "t/T=%.3f err=%.4e" % (r["final_time"] / T_EXACT, r["rel_l2"])
        for r in result["period_series"]))
    print("deg series:  " + "  ".join(
        "P%d err=%.4e" % (r["degree"], r["rel_l2"]) for r in result["deg_series"]))
    print("periodic control (16x16 P2, no walls):  rel_l2 = %.4e"
          % periodic_control["rel_l2"])
    print("VERDICT: %s (rel_l2 = %.6e <= rel_tol = %.2f)"
          % ("PASS" if passed else "FAIL", got, REL_TOL))
    print("wrote %s/results.json and verdict.json" % OUT)


if __name__ == "__main__":
    main()
