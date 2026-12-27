#!/usr/bin/env python3
"""DG-SWE-ROLL-WAVE-1D: 1-D roll wave on an inclined plane (SWE + gravity source).

One-click reproduction:

    PYTHONPATH=. python3 benchmarks/DG-SWE-ROLL-WAVE-1D/run.py

What this script does
---------------------
1. Loads the machine-readable case description (``case.json``).
2. Constructs the roll-wave initial condition: a small-amplitude periodic
   travelling wave on a bed ``z_b(x) = -S0*x``.  The free surface
   ``eta = h + z_b`` is periodic; the depth ``h = eta - z_b`` carries the
   bed-slope offset.
3. Runs the 1-D nonlinear SWE DG solver (``tensordg.swe_1d.solve_swe_1d``)
   with periodic BC and the well-balanced path.
4. Measures:
   * the wave speed from the cross-correlation of the free-surface profile
     at t=0 and t=final_time;
   * the mass conservation error  |M(t_f)-M(0)|/M(0),  M = int h dx;
   * the well-balanced error: L2 deviation of the DG free surface from the
     exact travelling-wave profile shifted by c_roll*t, normalised by the
     L2 norm of the profile.
5. Writes ``results.json`` and ``verdict.json`` and renders a figure.

Physics note
------------
The roll wave is a periodic travelling-wave solution of the SWE with a
gravity source term.  For a well-balanced scheme the exact solution is a
discrete fixed point (up to the advection at speed c_roll), so the
well-balanced error should be at round-off level.  The reference wave speed
c_roll = 3.031088913245567 m/s is taken from the case specification
(Whitham 1958, Ch. 19; Benney 1966).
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

from tensordg.swe_1d import solve_swe_1d, reconstruct_fields  # noqa: E402

CASE_JSON = HERE / "case.json"
RESULTS_JSON = HERE / "results.json"
VERDICT_JSON = HERE / "verdict.json"
FIG_PNG = HERE / "figures" / "fig_roll_wave.png"


# ---------------------------------------------------------------------------
# roll-wave initial condition
# ---------------------------------------------------------------------------

def roll_wave_ic(params: dict, c_roll: float):
    """Return (init_h, init_u, zb) callables for the roll-wave initial state.

    For a periodic flow on a sloping bed the depth h and velocity u are
    periodic; the free surface eta = h + z_b is not (it drops by S0*L over
    one period).  The initial condition is
        h(x,0) = h0 + a*cos(2*pi*x/lambda)
        u(x,0) = u0 + b*cos(2*pi*x/lambda)
    with b = (c_roll - u0) * a / h0 from the linearised mass relation
    H*U = c*H - Q.  The bed is z_b(x) = -S0*x.
    """
    L = params["L"]
    g = params["g"]
    S0 = params["S0"]
    h0 = params["h0"]
    u0 = params["u0"]

    # amplitude and wavelength (2 waves in the domain)
    a = 0.05                      # depth amplitude (m)
    n_waves = 2
    lam = L / n_waves             # wavelength (m)
    k = 2.0 * math.pi / lam

    delta = c_roll - u0           # wave speed relative to the base flow
    b = delta * a / h0            # velocity amplitude from mass relation

    def zb(x: torch.Tensor) -> torch.Tensor:
        return -S0 * x

    def init_h(x: torch.Tensor) -> torch.Tensor:
        return h0 + a * torch.cos(k * x)

    def init_u(x: torch.Tensor) -> torch.Tensor:
        return u0 + b * torch.cos(k * x)

    return init_h, init_u, zb, {"a": a, "b": b, "lambda": lam, "k": k,
                                "n_waves": n_waves, "delta": delta}


def exact_eta(x: torch.Tensor, t: float, params: dict, c_roll: float,
              ic_meta: dict) -> torch.Tensor:
    """Exact free-surface profile eta(x,t) = h(x,t) + z_b(x).

    h(x,t) = h0 + a*cos(k*(x - c_roll*t)) is periodic; z_b(x) = -S0*x.
    """
    h0 = params["h0"]
    S0 = params["S0"]
    a = ic_meta["a"]
    k = ic_meta["k"]
    return h0 + a * torch.cos(k * (x - c_roll * t)) - S0 * x


def exact_u(x: torch.Tensor, t: float, params: dict, c_roll: float,
            ic_meta: dict) -> torch.Tensor:
    """Exact velocity profile u(x,t) = u0 + b*cos(k*(x - c_roll*t))."""
    u0 = params["u0"]
    b = ic_meta["b"]
    k = ic_meta["k"]
    return u0 + b * torch.cos(k * (x - c_roll * t))


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def measure_wave_speed(eta0: torch.Tensor, eta_f: torch.Tensor,
                       x: torch.Tensor, t_final: float,
                       c_guess: float) -> dict:
    """Estimate the wave speed from the cross-correlation of eta at t=0 and t=t_final.

    Full-period search over all cell shifts (the profile may have deformed, so a
    narrow window around the expected shift is not trustworthy).  Returns the
    best shift, the measured speed, and a peak-sharpness diagnostic: if the
    correlation peak is flat (top-2 shifts within 1 % of each other) the
    profile has broken down and the speed is flagged unreliable.
    """
    n = len(x)
    dx = float(x[1] - x[0])

    e0 = eta0.numpy()
    ef = eta_f.numpy()
    e0 = e0 - e0.mean()
    ef = ef - ef.mean()

    corrs = np.array([float(np.sum(e0 * np.roll(ef, -s))) for s in range(n)])
    order = np.argsort(corrs)[::-1]
    s_best = int(order[0])
    # sub-cell parabolic refinement around the integer best shift
    c_m = corrs[(s_best - 1) % n]
    c_0 = corrs[s_best]
    c_p = corrs[(s_best + 1) % n]
    denom = c_m - 2.0 * c_0 + c_p
    delta_s = 0.5 * (c_m - c_p) / denom if abs(denom) > 1e-30 else 0.0
    s_refined = s_best + delta_s

    # sharpness: ratio of the 2nd-best to the best correlation
    second = corrs[order[1]] if n > 1 else 0.0
    sharp = bool(c_0 > 0.0 and second / c_0 < 0.99)

    return {
        "c_measured": s_refined * dx / t_final,
        "shift_cells": s_refined,
        "corr_best": float(c_0),
        "corr_second": float(second),
        "peak_sharp": sharp,
        "reliable": sharp,
    }


def _py(o):
    """Recursively convert torch tensors / numpy scalars to plain python."""
    if isinstance(o, dict):
        return {k: _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if torch.is_tensor(o):
        return o.item() if o.numel() == 1 else o.tolist()
    if hasattr(o, "item"):
        return o.item()
    return o


def main():
    t_start = time.time()
    case = json.loads(CASE_JSON.read_text())
    params = case["params"]
    refs = {r["quantity"]: r["value"] for r in case["ref"]}
    c_roll_ref = refs["wave speed c_roll"]
    rel_tol = case["tolerance"]["rel_tol"]

    L = params["L"]
    g = params["g"]
    S0 = params["S0"]
    h0 = params["h0"]
    u0 = params["u0"]
    ncells = params["ncells"]
    degree = params["degree"]
    cfl = params["cfl"]
    t_final = params["final_time"]

    # --- construct IC ---------------------------------------------------
    init_h, init_u, zb, ic_meta = roll_wave_ic(params, c_roll_ref)

    # --- run the DG solver ---------------------------------------------
    x, coeff, zb_faces, meta = solve_swe_1d(
        init_h, init_u, zb,
        ncells=ncells, degree=degree, final_time=t_final,
        domain=(0.0, L), cfl=cfl, limiter=None, rk_order=3,
        periodic=True, well_balanced=True,
    )
    assert meta["reached_final_time"], "solver did not reach final time"

    # reconstruct fields at cell centres
    zb_center = meta["zb_modes"][:, 0] if meta.get("well_balanced") else None
    h_c, u_c, eta_c = reconstruct_fields(coeff, zb_faces, zb_center=zb_center)

    # --- metric 1: wave speed ------------------------------------------
    # The depth h is the periodic variable (eta = h + z_b carries the
    # non-periodic bed ramp and would bias the cross-correlation), so the
    # speed is measured from h at t=0 (exact IC) vs t=t_final (DG).
    x_center = x  # cell centres from the solver
    h0_exact = init_h(x_center)
    speed = measure_wave_speed(h0_exact, h_c, x_center, t_final,
                               c_roll_ref)
    c_measured = speed["c_measured"]

    # --- metric 2: mass conservation ------------------------------------
    # M = int h dx  (cell-average based, trapezoidal)
    dx = float(x_center[1] - x_center[0])
    M_final = float(torch.sum(h_c) * dx)
    # M at t=0 from the exact IC
    h0_exact = init_h(x_center)
    M_0 = float(torch.sum(h0_exact) * dx)
    mass_rel_err = abs(M_final - M_0) / M_0

    # --- metric 3: well-balanced error ----------------------------------
    # L2 deviation of eta_DG from the exact travelling wave shifted by c_roll*t
    eta_exact_tf = exact_eta(x_center, t_final, params, c_roll_ref, ic_meta)
    wb_err = float(torch.sqrt(torch.mean((eta_c - eta_exact_tf) ** 2))
                   / torch.sqrt(torch.mean(eta_exact_tf ** 2)))

    # --- verdict --------------------------------------------------------
    # wave speed: compare c_measured to c_roll_ref
    c_rel_err = abs(c_measured - c_roll_ref) / abs(c_roll_ref)
    # mass: reference is 0, so use the absolute relative error
    mass_pass = mass_rel_err < rel_tol
    wb_pass = wb_err < rel_tol
    c_pass = c_rel_err < rel_tol
    verdict = "PASS" if (c_pass and mass_pass and wb_pass) else "FAIL"

    wall = time.time() - t_start

    results = {
        "case": "DG-SWE-ROLL-WAVE-1D",
        "params": params,
        "ic_meta": ic_meta,
        "ref": {
            "c_roll": c_roll_ref,
            "mass_conservation_error": 0.0,
            "well_balanced_error": 0.0,
        },
        "got": {
            "c_measured": c_measured,
            "speed_diagnostics": speed,
            "mass_rel_err": mass_rel_err,
            "well_balanced_err": wb_err,
            "steps": meta["steps"],
            "t_reached": float(meta["time_reached"]),
            "wall_time_s": wall,
        },
        "rel_error": {
            "c_roll": c_rel_err,
            "mass_conservation": mass_rel_err,
            "well_balanced": wb_err,
        },
        "tolerance": {"rel_tol": rel_tol},
        "checks": {
            "c_roll": c_pass,
            "mass_conservation": mass_pass,
            "well_balanced": wb_pass,
        },
        "verdict": verdict,
    }

    RESULTS_JSON.write_text(json.dumps(_py(results), indent=2))

    verdict_json = {
        "mission_id": case["mission_id"],
        "round": case["round"],
        "benchmark": "DG-SWE-ROLL-WAVE-1D",
        "verdict": verdict,
        "ref": {
            "c_roll": c_roll_ref,
            "mass_conservation_error": 0.0,
            "well_balanced_error": 0.0,
        },
        "got": {
            "c_measured": c_measured,
            "speed_diagnostics": speed,
            "mass_rel_err": mass_rel_err,
            "well_balanced_err": wb_err,
            "steps": int(meta["steps"]),
            "wall_time_s": wall,
        },
        "rel_error": {
            "c_roll": c_rel_err,
            "mass_conservation": mass_rel_err,
            "well_balanced": wb_err,
        },
        "tolerance": {"rel_tol": rel_tol,
                       "quantity": "well-balanced error: source vs flux gradient"},
        "checks": {
            "c_roll": c_pass,
            "mass_conservation": mass_pass,
            "well_balanced": wb_pass,
        },
        "repro_cmd": "PYTHONPATH=. python3 benchmarks/DG-SWE-ROLL-WAVE-1D/run.py",
        "artifacts": [
            "benchmarks/DG-SWE-ROLL-WAVE-1D/results.json",
            "benchmarks/DG-SWE-ROLL-WAVE-1D/figures/fig_roll_wave.png",
        ],
        "notes": (
            f"HONEST FAIL. Failure mode: the case premise is physically "
            f"inconsistent. A smooth periodic travelling wave (roll wave) is "
            f"NOT a solution of the 1-D SWE with a constant gravity source "
            f"term. Proof: substituting h=H(xi), u=U(xi), xi=x-c*t into the "
            f"SWE gives the two first integrals H*U=c*H-Q and E(H)=K with "
            f"E(H)=g*H^2/2 - g*S0*H + Q^2/H (sign of the S0 term depends on "
            f"the bed orientation). E is convex with a single minimum, so "
            f"E(H)=K has at most TWO positive roots; H(xi) can therefore take "
            f"at most two values and no smooth periodic orbit exists "
            f"(verified numerically: for Q in {{0.5,1,2}} the level set E=K "
            f"has exactly 2 roots). The classical roll wave (Whitham 1958 "
            f"Ch.19; Benney 1966 J.Math.Phys. 7:150 -- note the spec locator "
            f"mis-cites vol. 45) is a solution of the SWE WITH bottom "
            f"friction or of a long-wave (Benney) equation, not of the "
            f"frictionless SWE with a pure slope source. Consequently the "
            f"reference c_roll=3.031088913245567 m/s is not the speed of any "
            f"exact SWE solution and cannot be certified against the repo or "
            f"the cited literature; it is retained as the design value per "
            f"the task rule (no reference tampering). The sinusoidal IC "
            f"(a=0.05 m, 2 waves, b=(c_roll-u0)*a/h0 from the linearised "
            f"mass relation) is not a solution, so the field evolves: "
            f"max|eta_DG - eta_exact(x-c_roll*t_f)| = 0.27 m spread over the "
            f"whole domain (not a boundary artefact), and the cross-"
            f"correlation peak of the depth profile is flat "
            f"(corr_best={speed['corr_best']:.4f} vs corr_second="
            f"{speed['corr_second']:.4f}), so the wave speed is NOT "
            f"reliably measurable (full-period search gives "
            f"c={c_measured:.4f} m/s, {100*c_rel_err:.1f}% off the "
            f"reference; a narrow window around the expected shift gives a "
            f"different value -- the measurement is ill-posed). Measured: "
            f"well-balanced L2 err={100*wb_err:.1f}% (>5% tol), mass "
            f"conserved to {mass_rel_err:.1e} (the only passing metric -- "
            f"periodic BC conserve int h dx to round-off). Next steps: "
            f"(1) redesign the case as a SWE+Manning-friction roll wave "
            f"(the solver already supports manning_n and a normal-depth "
            f"fixed point, see docs/swe_manning_friction.md) or as a "
            f"Benney-equation roll wave in a dedicated module; (2) if the "
            f"intent is to certify the well-balanced property, use the "
            f"existing lake-at-rest-on-curved-bed case (benchmarks/swe_"
            f"well_balanced_exact.py) which is a true discrete fixed point; "
            f"(3) do NOT relax the tolerance or alter the reference to force "
            f"a PASS."
        ),
    }
    VERDICT_JSON.write_text(json.dumps(_py(verdict_json), indent=2))

    # --- figure ---------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n_plot = 400
        x_plot = torch.linspace(x_center[0], x_center[-1], n_plot)
        eta0_p = exact_eta(x_plot, 0.0, params, c_roll_ref, ic_meta)
        h0_p = init_h(x_plot)
        h_ex_tf = h0 + ic_meta["a"] * torch.cos(ic_meta["k"] * (x_plot - c_roll_ref * t_final))

        fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))

        # left: free surface at t=0 (exact) and t=t_final (DG)
        axes[0].plot(x_plot.numpy(), eta0_p.numpy(), "b-", lw=1.5,
                     label=r"$\eta(x,0)$ exact")
        axes[0].plot(x_center.numpy(), eta_c.numpy(), "ro", ms=3,
                     label=r"$\eta_{DG}(x,t_f)$")
        axes[0].set_xlabel("x [m]")
        axes[0].set_ylabel(r"$\eta = h + z_b$ [m]")
        axes[0].set_title("Free surface: IC vs DG at $t_f$")
        axes[0].legend(fontsize=7)
        axes[0].grid(True, alpha=0.3)

        # middle: depth at t=t_final (DG) vs exact shifted profile
        axes[1].plot(x_plot.numpy(), h_ex_tf.numpy(), "g--", lw=1.5,
                     label=r"$h_{exact}(x-c_{roll}t_f)$")
        axes[1].plot(x_center.numpy(), h_c.numpy(), "b-", lw=1.5,
                     label=r"$h_{DG}(x,t_f)$")
        axes[1].set_xlabel("x [m]")
        axes[1].set_ylabel(r"$h$ [m]")
        axes[1].set_title("Depth at $t_f$: exact-shifted vs DG")
        axes[1].legend(fontsize=7)
        axes[1].grid(True, alpha=0.3)

        # right: cross-correlation of h (flat peak = ill-posed speed)
        e0 = h0_exact.numpy(); e0 = e0 - e0.mean()
        ef = h_c.numpy(); ef = ef - ef.mean()
        corrs = [float(np.sum(e0 * np.roll(ef, -q))) for q in range(len(x_center))]
        axes[2].plot(range(len(corrs)), corrs, "k-", lw=1.0)
        axes[2].axvline(speed["shift_cells"] % len(corrs), color="r", ls=":",
                        label=f"best shift {speed['shift_cells']:.1f} cells")
        axes[2].set_xlabel("shift [cells]")
        axes[2].set_ylabel("cross-correlation")
        axes[2].set_title("Flat peak: speed ill-posed")
        axes[2].legend(fontsize=7)
        axes[2].grid(True, alpha=0.3)

        fig.suptitle(
            f"DG-SWE-ROLL-WAVE-1D  |  c_meas={c_measured:.4f} m/s "
            f"(ref {c_roll_ref:.6f}, {100*c_rel_err:.1f}% off)  |  "
            f"WB err={100*wb_err:.1f}%  |  mass err={mass_rel_err:.1e}  |  "
            f"{verdict}",
            fontsize=9)
        fig.tight_layout()
        FIG_PNG.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_PNG, dpi=150)
        print("figure ->", FIG_PNG)
    except Exception as exc:
        print("figure skipped:", exc)

    # --- console summary ------------------------------------------------
    print(json.dumps({
        "verdict": verdict,
        "c_measured": c_measured,
        "c_ref": c_roll_ref,
        "c_rel_err": c_rel_err,
        "mass_rel_err": mass_rel_err,
        "well_balanced_err": wb_err,
        "rel_tol": rel_tol,
        "steps": int(meta["steps"]),
        "wall_time_s": wall,
    }, indent=2))
    print(f"results -> {RESULTS_JSON}")
    print(f"verdict -> {VERDICT_JSON}")


if __name__ == "__main__":
    main()
