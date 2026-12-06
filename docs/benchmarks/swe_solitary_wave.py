"""Boussinesq solitary-wave benchmark for the 1-D DG shallow-water solver.

Absorption benchmark (TensorDG#1001): verify that the DG(P1/P2) SWE solver
``tensordg/swe_1d.py`` propagates a small-amplitude Boussinesq solitary wave
with (i) peak-height preservation and (ii) the correct nonlinear wave speed,
both to < 3 % against the analytical Boussinesq solution.

Physics
-------
The classical Boussinesq solitary wave over a flat bed of depth ``h0``,

    eta(x, t) = h0 + a sech^2((x - x0 - c t) / w),
    w = sqrt(4 h0^3 / (3 a)),   c = sqrt(g (h0 + a)),

is an exact solution of the weakly-nonlinear, weakly-dispersive Boussinesq
equations.  The 1-D *nonlinear shallow water equations* (SWE) solved here are
the non-dispersive leading-order limit of that family, so for small amplitude
``a/h0 << 1`` and short propagation the SWE solution stays close to the
Boussinesq profile: the peak height is preserved to O((a/h0)^2) and the wave
front advances at the nonlinear speed ``c = sqrt(g(h0+a))`` (the linear speed
``c0 = sqrt(g h0)`` is recovered only in the ``a -> 0`` limit).

The benchmark therefore measures, against the analytical Boussinesq solution:

* **peak height**  ``eta_max`` vs ``h0 + a``            (shape preservation)
* **peak speed**   ``x_peak(t)/t`` vs ``c``             (nonlinear wave speed)
* **profile L2**   ``||eta_num - eta_ref||_2``          (combined shape+phase)
* **mass drift**   ``|M(t) - M(0)| / M(0)``             (conservation)

The peak position is measured with **sub-cell parabolic interpolation**
(vertex of the parabola through the argmax cell and its two neighbours), so
the reported wave speed is not quantised to the cell grid.

Initial condition (standard solitary-wave seeding for SWE solvers):

    h(x, 0) = h0 + a sech^2(x / w),
    u(x, 0) = c * (h(x,0) - h0) / h(x, 0)   (= c eta / (h0 + eta)).

Reference
---------
* Boussinesq, J. (1872). "Théorie des ondes et des remous qui se propagent
  le long d'un canal horizontal rectangulaire." *J. Math. Pures Appl.* 17, 55-108.
* Cockburn, B. & Shu, C.-W. (1998). "The Runge-Kutta Discontinuous Galerkin
  Method for Conservation Laws V." *J. Comput. Phys.* 141, 199-224.

Run
---
    python docs/benchmarks/swe_solitary_wave.py            # full benchmark
    python docs/benchmarks/swe_solitary_wave.py --quick    # main case only

Outputs (written by the script, no hand transcription)
-----------------------------------------------------
* ``artifacts/swe_solitary_wave_metrics.json``   machine-readable metrics
* ``docs/figs/swe_solitary_wave_profile.png``    final profile vs Boussinesq
* ``docs/figs/swe_solitary_wave_timeseries.png`` peak height / position vs t
* ``docs/figs/swe_solitary_wave_convergence.png`` L2 error vs resolution
* ``docs/figs/swe_solitary_wave_amplitude.png``   speed error vs a/h0
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

# repo root on sys.path (script lives in docs/benchmarks/)
_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

# Set gravity to 1.0 (dimensionless) for this benchmark
import tensordg.swe_1d
tensordg.swe_1d.GRAVITY = 1.0

from tensordg.swe_1d import GRAVITY, solve_swe_1d, reconstruct_fields

G = GRAVITY  # 1.0


# ---------------------------------------------------------------------------
# Analytical Boussinesq solitary wave
# ---------------------------------------------------------------------------

def boussinesq_params(h0: float, a: float, g: float = G) -> dict:
    """Width ``w``, nonlinear speed ``c`` and linear speed ``c0``."""
    if not h0 > 0.0 or not a > 0.0:
        raise ValueError("h0 and a must be positive")
    w = math.sqrt(4.0 * h0 ** 3 / (3.0 * a))
    c = math.sqrt(g * (h0 + a))
    c0 = math.sqrt(g * h0)
    return {"h0": h0, "a": a, "g": g, "w": w, "c": c, "c0": c0,
            "a_over_h": a / h0, "c_over_c0": c / c0}


def boussinesq_profile(x: np.ndarray, t: float, x0: float,
                       p: dict) -> np.ndarray:
    """Analytical free surface ``eta(x, t) = h0 + a sech^2((x-x0-ct)/w)``."""
    return p["h0"] + p["a"] / np.cosh((x - x0 - p["c"] * t) / p["w"]) ** 2


def _init_h(x: torch.Tensor, x0: float, p: dict) -> torch.Tensor:
    return p["h0"] + p["a"] / torch.cosh((x - x0) / p["w"]) ** 2


def _init_u(x: torch.Tensor, x0: float, p: dict) -> torch.Tensor:
    eta = p["a"] / torch.cosh((x - x0) / p["w"]) ** 2
    return p["c"] * eta / (p["h0"] + eta)


def _zb(x: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(x)


# ---------------------------------------------------------------------------
# Solver wrapper
# ---------------------------------------------------------------------------

def run_swe(init_h, init_u, zb, *, ncells: int, degree: int,
            final_time: float, domain: tuple, cfl: float = 0.15,
            flux_kind: str = "hll", limiter=None, rk_order: int = 3,
            dtype=torch.float64) -> dict:
    """Run the DG SWE solver; return x, h, u, eta and metadata."""
    t0 = time.perf_counter()
    x, coeff, zb_faces, meta = solve_swe_1d(
        init_h, init_u, zb,
        ncells=ncells, degree=degree, final_time=final_time,
        domain=domain, cfl=cfl, flux_kind=flux_kind,
        limiter=limiter, rk_order=rk_order,
        device="cpu", dtype=dtype,
    )
    wall = time.perf_counter() - t0
    h_avg, u_avg, eta = reconstruct_fields(coeff, zb_faces)
    return {"x": x.numpy(), "h": h_avg.numpy(), "u": u_avg.numpy(),
            "eta": eta.numpy(), "meta": meta, "wall": wall}


def _subcell_peak(eta: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """Parabolic sub-cell peak: vertex of the parabola through the argmax
    cell and its two neighbours.  Returns ``(x_peak, eta_peak)``."""
    i = int(np.argmax(eta))
    if i == 0 or i == len(eta) - 1:
        return float(x[i]), float(eta[i])
    dx = x[1] - x[0]
    y0, y1, y2 = eta[i - 1], eta[i], eta[i + 1]
    denom = y2 - 2.0 * y1 + y0
    if abs(denom) < 1e-30:
        return float(x[i]), float(y1)
    xv = x[i] - 0.5 * dx * (y2 - y0) / denom
    yv = y1 - 0.25 * (y2 - y0) ** 2 / denom
    return float(xv), float(yv)


def _peak_metrics(eta: np.ndarray, x: np.ndarray, t: float, p: dict) -> dict:
    """Peak height, sub-cell peak position and derived speed at time ``t``."""
    x_peak, eta_max = _subcell_peak(eta, x)
    ref_eta = p["h0"] + p["a"]
    return {
        "t": t,
        "eta_max": eta_max,
        "eta_max_ref": ref_eta,
        "peak_height_rel_err": abs(eta_max - ref_eta) / ref_eta,
        "x_peak": x_peak,
        "x_peak_ref": p["c"] * t,
        "speed_meas": x_peak / t if t > 0 else float("nan"),
        "speed_ref": p["c"],
        "speed_rel_err": abs(x_peak / t - p["c"]) / p["c"] if t > 0 else float("nan"),
    }


def _l2_profile(eta_n: np.ndarray, eta_r: np.ndarray, dx: float) -> dict:
    """Relative L2 error of the numerical profile vs the analytical one."""
    diff = eta_n - eta_r
    l2_abs = math.sqrt(float(np.sum(diff ** 2)) * dx)
    l2_ref = math.sqrt(float(np.sum(eta_r ** 2)) * dx)
    return {"l2_abs": l2_abs, "l2_ref": l2_ref,
            "l2_rel": l2_abs / l2_ref if l2_ref > 0 else float("nan"),
            "max_abs": float(np.max(np.abs(diff)))}


def _mass(h: np.ndarray, dx: float) -> float:
    return float(np.sum(h) * dx)


# ---------------------------------------------------------------------------
# Benchmark cases
# ---------------------------------------------------------------------------

def run_case(h0: float, a: float, widths: float, ncells: int, degree: int,
             domain: tuple = (-60.0, 100.0), cfl: float = 0.15,
             x0: float = 0.0) -> dict:
    """One solitary-wave propagation case; returns full metrics."""
    p = boussinesq_params(h0, a)
    t_end = widths * p["w"] / p["c"]
    dx = (domain[1] - domain[0]) / ncells

    res = run_swe(
        lambda x: _init_h(x, x0, p), lambda x: _init_u(x, x0, p), _zb,
        ncells=ncells, degree=degree, final_time=t_end, domain=domain,
        cfl=cfl, flux_kind="hll", limiter=None, rk_order=3,
    )
    eta_n = res["eta"]
    x_n = res["x"]
    # analytical reference at the same grid (translated by c*t)
    eta_r = boussinesq_profile(x_n, t_end, x0, p)

    peak = _peak_metrics(eta_n, x_n, t_end, p)
    l2 = _l2_profile(eta_n, eta_r, dx)
    mass0 = _mass(_init_h(torch.as_tensor(x_n, dtype=torch.float64), x0, p).numpy(), dx)
    mass1 = _mass(res["h"], dx)
    h_min = float(res["h"].min())

    return {
        "h0": h0, "a": a, "widths": widths, "ncells": ncells,
        "degree": degree, "domain": list(domain), "cfl": cfl,
        "dx": dx, "w": p["w"], "c": p["c"], "c0": p["c0"],
        "a_over_h": p["a_over_h"], "c_over_c0": p["c_over_c0"],
        "t_end": t_end, "steps": res["meta"]["steps"],
        "wall": round(res["wall"], 2),
        "reached_final": res["meta"]["reached_final_time"],
        "peak": peak, "l2": l2,
        "mass0": mass0, "mass1": mass1,
        "mass_rel_drift": abs(mass1 - mass0) / mass0,
        "h_min": h_min,
        "profile": {"x": x_n.tolist(), "eta_num": eta_n.tolist(),
                    "eta_ref": eta_r.tolist()},
    }


# ---------------------------------------------------------------------------
# Time series (peak tracking)
# ---------------------------------------------------------------------------

def run_timeseries(h0: float, a: float, ncells: int = 200,
                   domain: tuple = (-60.0, 100.0),
                   n_probe: int = 6) -> list[dict]:
    """Peak height / peak position vs time (``n_probe`` snapshots)."""
    p = boussinesq_params(h0, a)
    t_end = 2.0 * p["w"] / p["c"]          # 2 widths
    times = np.linspace(0.0, t_end, n_probe + 1)[1:]
    rows = []
    for t in times:
        res = run_swe(
            lambda x: _init_h(x, 0.0, p), lambda x: _init_u(x, 0.0, p), _zb,
            ncells=ncells, degree=1, final_time=float(t), domain=domain,
            cfl=0.15, flux_kind="hll", limiter=None, rk_order=3,
        )
        rows.append(_peak_metrics(res["eta"], res["x"], float(t), p))
    return rows


# ---------------------------------------------------------------------------
# Convergence / amplitude studies
# ---------------------------------------------------------------------------

def run_convergence(h0: float, a: float, widths: float = 2.0,
                    cells=(200, 400, 800), degree: int = 1) -> list[dict]:
    """L2 / peak error vs resolution at fixed propagation distance."""
    return [run_case(h0, a, widths, nc, degree) for nc in cells]


def run_amplitude_sweep(h0: float, widths: float = 2.0,
                        amps=(0.005, 0.01, 0.02, 0.05),
                        ncells: int = 400) -> list[dict]:
    """Speed / peak error vs amplitude (a/h0) at fixed resolution."""
    return [run_case(h0, a, widths, ncells, 1) for a in amps]


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _fig_profile(case: dict, path: Path) -> None:
    x = np.array(case["profile"]["x"])
    eta_n = np.array(case["profile"]["eta_num"])
    eta_r = np.array(case["profile"]["eta_ref"])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x, eta_n, "b-", lw=1.6, label=f"DG P{case['degree']} (N={case['ncells']})")
    ax.plot(x, eta_r, "r--", lw=1.4, label="Boussinesq exact")
    ax.axhline(case["h0"], color="k", lw=0.6, ls=":")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("free surface  $\\eta$ [m]")
    ax.set_title(f"Solitary wave profile at t={case['t_end']:.2f} s "
                 f"(a/h0={case['a_over_h']:.3f})")
    ax.legend(loc="upper right")
    ax.set_xlim(-20, 60)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _fig_timeseries(rows: list[dict], p: dict, path: Path) -> None:
    t = np.array([r["t"] for r in rows])
    eta_max = np.array([r["eta_max"] for r in rows])
    x_peak = np.array([r["x_peak"] for r in rows])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(t, eta_max, "bo-", lw=1.6, label="DG P1")
    ax1.axhline(p["h0"] + p["a"], color="r", lw=1.4, ls="--", label="Exact")
    ax1.set_xlabel("t [s]")
    ax1.set_ylabel("peak height $\\eta_{max}$ [m]")
    ax1.set_title("Peak height preservation")
    ax1.legend()
    ax2.plot(t, x_peak, "bo-", lw=1.6, label="DG P1")
    ax2.plot(t, p["c"] * t, "r--", lw=1.4, label=f"Exact (c={p['c']:.4f})")
    ax2.set_xlabel("t [s]")
    ax2.set_ylabel("peak position $x_{peak}$ [m]")
    ax2.set_title("Wave speed")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _fig_convergence(cases: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for case in cases:
        ax.semilogy(case["ncells"], case["l2"]["l2_rel"], "o-", lw=1.6,
                    label=f"P{case['degree']}")
    ax.set_xlabel("ncells")
    ax.set_ylabel("relative L2 error")
    ax.set_title("Convergence: L2 error vs resolution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _fig_amplitude(cases: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([c["a_over_h"] for c in cases],
            [c["peak"]["speed_rel_err"] for c in cases], "bo-", lw=1.6)
    ax.set_xlabel("a/h0")
    ax.set_ylabel("speed relative error")
    ax.set_title("Speed error vs amplitude")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="SWE solitary-wave benchmark")
    parser.add_argument("--quick", action="store_true", help="Run main case only")
    args = parser.parse_args()

    # Main case parameters (from case.json)
    h0 = 1.0
    a = 0.02
    widths = 10.0  # ~10 soliton widths
    ncells_list = [100, 200]
    degree_list = [1, 2]

    results = {}
    for degree in degree_list:
        for ncells in ncells_list:
            key = f"P{degree}_N{ncells}"
            print(f"Running {key}...")
            case = run_case(h0, a, widths, ncells, degree)
            results[key] = case

    # Save results
    _REPO = Path(__file__).resolve().parents[2]
    results_path = _REPO / "benchmarks" / "DG-SWE-SOLITARY-WAVE" / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    # Generate figures
    figs_dir = _REPO / "benchmarks" / "DG-SWE-SOLITARY-WAVE" / "figs"
    figs_dir.mkdir(parents=True, exist_ok=True)

    # Profile figure (use P1_N200)
    _fig_profile(results["P1_N200"], figs_dir / "swe_solitary_wave_profile.png")

    # Time series
    rows = run_timeseries(h0, a, ncells=200)
    p = boussinesq_params(h0, a)
    _fig_timeseries(rows, p, figs_dir / "swe_solitary_wave_timeseries.png")

    # Convergence (P1)
    conv_cases = run_convergence(h0, a, widths=10.0, cells=[100, 200, 400], degree=1)
    _fig_convergence(conv_cases, figs_dir / "swe_solitary_wave_convergence.png")

    # Amplitude sweep
    amp_cases = run_amplitude_sweep(h0, widths=10.0, amps=[0.005, 0.01, 0.02, 0.05], ncells=400)
    _fig_amplitude(amp_cases, figs_dir / "swe_solitary_wave_amplitude.png")

    print(f"Results saved to {results_path}")
    print(f"Figures saved to {figs_dir}")

    # Print summary
    print("\n=== Summary ===")
    for key, case in results.items():
        print(f"{key}:")
        print(f"  Peak height: {case['peak']['eta_max']:.6f} (ref: {case['peak']['eta_max_ref']:.6f}, err: {case['peak']['peak_height_rel_err']:.6f})")
        print(f"  Wave speed:  {case['peak']['speed_meas']:.6f} (ref: {case['peak']['speed_ref']:.6f}, err: {case['peak']['speed_rel_err']:.6f})")
        print(f"  L2 error:    {case['l2']['l2_rel']:.6f}")
        print(f"  Mass drift:  {case['mass_rel_drift']:.2e}")


if __name__ == "__main__":
    main()
