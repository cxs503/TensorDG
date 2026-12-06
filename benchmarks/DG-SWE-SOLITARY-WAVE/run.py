#!/usr/bin/env python3
"""DG-SWE-SOLITARY-WAVE benchmark (m30345): 1D Boussinesq solitary wave on DG SWE.

Case (from case.json): a=0.05, h0=1.0, g=1.0 (dimensionless), P1/P2,
N=100/200, ~10 soliton widths, periodic BC, SSP-RK3.

Reuses the TensorDG SWE solver (``tensordg/swe_1d.py``) and the metric
helpers from ``docs/benchmarks/swe_solitary_wave.py``.  The solver's
``GRAVITY`` is a module-level constant; this case is dimensionless (g=1.0)
so it is overridden at runtime -- no solver source change, the SWE physics
is scale-invariant (g only sets the wave speed c = sqrt(g(h0+a))).

Run (one-click reproduce)::

    PYTHONPATH=. python3 benchmarks/DG-SWE-SOLITARY-WAVE/run.py

Writes ``results.json`` (machine-readable, zero hand transcription) and
``figs/swe_solitary_wave_profile.png`` (numerical vs Boussinesq profile).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

# --- dimensionless g=1.0 override (solver GRAVITY is a module global) ---
import tensordg.swe_1d
tensordg.swe_1d.GRAVITY = 1.0

from tensordg.swe_1d import solve_swe_1d, reconstruct_fields
from docs.benchmarks.swe_solitary_wave import (
    boussinesq_params, boussinesq_profile, _init_h, _init_u, _zb,
    _subcell_peak, _peak_metrics, _l2_profile, _mass,
)

CASE = {
    "code": "DG-SWE-SOLITARY-WAVE",
    "h0": 1.0, "a": 0.05, "g": 1.0,
    "widths": 10.0,                 # ~10 soliton widths
    "degrees": [1, 2],
    "ncells": [100, 200],
    "domain": (-60.0, 100.0),       # wide flat-bed channel, wave stays interior
    "cfl": {1: 0.15, 2: 0.08},      # P2 needs a smaller CFL (existing practice)
    "boundary": "periodic",
    "rk_order": 3,                  # SSP-RK3
    "flux": "hll",
    "limiter": None,
}


def run_case(h0, a, widths, ncells, degree, domain, cfl, x0=0.0,
             periodic=True) -> dict:
    """One solitary-wave propagation case; returns full metrics."""
    p = boussinesq_params(h0, a)
    t_end = widths * p["w"] / p["c"]
    dx = (domain[1] - domain[0]) / ncells

    t0 = time.perf_counter()
    x, coeff, zb_faces, meta = solve_swe_1d(
        lambda x: _init_h(x, x0, p), lambda x: _init_u(x, x0, p), _zb,
        ncells=ncells, degree=degree, final_time=t_end, domain=domain,
        cfl=cfl, flux_kind="hll", limiter=None, rk_order=3,
        device="cpu", dtype=torch.float64, periodic=periodic,
    )
    wall = time.perf_counter() - t0
    h_avg, u_avg, eta = reconstruct_fields(coeff, zb_faces)
    eta_n = eta.numpy()
    x_n = x.numpy()
    # analytical Boussinesq reference at the same grid (translated by c*t)
    eta_r = boussinesq_profile(x_n, t_end, x0, p)

    peak = _peak_metrics(eta_n, x_n, t_end, p)
    l2 = _l2_profile(eta_n, eta_r, dx)
    mass0 = _mass(_init_h(torch.as_tensor(x_n, dtype=torch.float64), x0, p).numpy(), dx)
    mass1 = _mass(h_avg.numpy(), dx)

    return {
        "h0": h0, "a": a, "g": p["g"], "widths": widths,
        "ncells": ncells, "degree": degree, "domain": list(domain),
        "cfl": cfl, "dx": dx, "w": p["w"], "c": p["c"], "c0": p["c0"],
        "a_over_h": p["a_over_h"], "t_end": t_end,
        "steps": meta["steps"], "wall": round(wall, 2),
        "reached_final": meta["reached_final_time"],
        "peak": peak, "l2": l2,
        "mass0": mass0, "mass1": mass1,
        "mass_rel_drift": abs(mass1 - mass0) / mass0,
        "h_min": float(h_avg.numpy().min()),
        "nodal_eta_max": float(eta_n.max()),
        "profile": {"x": x_n.tolist(), "eta_num": eta_n.tolist(),
                    "eta_ref": eta_r.tolist()},
    }


def main() -> dict:
    p = boussinesq_params(CASE["h0"], CASE["a"])
    print("== DG-SWE-SOLITARY-WAVE (m30345) ==")
    print(f"h0={p['h0']}, a={p['a']}, g={p['g']} (a/h0={p['a_over_h']:.4f})")
    print(f"w={p['w']:.6f}, c={p['c']:.6f}, c0={p['c0']:.6f}")
    print(f"t_end (10 widths) = {CASE['widths']*p['w']/p['c']:.4f}")

    results = []
    for degree in CASE["degrees"]:
        for ncells in CASE["ncells"]:
            cfl = CASE["cfl"][degree]
            r = run_case(CASE["h0"], CASE["a"], CASE["widths"], ncells,
                         degree, CASE["domain"], cfl)
            results.append(r)
            print(f"[P{degree} N={ncells}] "
                  f"peak_err={r['peak']['peak_height_rel_err']*100:.4f}% "
                  f"speed_err={r['peak']['speed_rel_err']*100:.4f}% "
                  f"L2={r['l2']['l2_rel']*100:.4f}% "
                  f"mass_drift={r['mass_rel_drift']:.2e} "
                  f"steps={r['steps']} wall={r['wall']}s "
                  f"reached={r['reached_final']}")

    # ---- figure: numerical vs Boussinesq profile (all four cases) ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
        for idx, r in enumerate(results):
            ax = axes[idx // 2][idx % 2]
            x = np.array(r["profile"]["x"])
            ax.plot(x, r["profile"]["eta_num"], "b-", lw=1.4,
                    label=f"DG P{r['degree']} N={r['ncells']}")
            ax.plot(x, r["profile"]["eta_ref"], "r--", lw=1.2,
                    label="Boussinesq exact")
            ax.axhline(r["h0"], color="k", lw=0.6, ls=":")
            ax.set_title(f"P{r['degree']}, N={r['ncells']}, "
                         f"t={r['t_end']:.1f} (10 widths)")
            ax.set_xlim(-20, 80)
            ax.legend(loc="upper right", fontsize=8)
            ax.set_ylabel("$\\eta$")
        for ax in axes[-1]:
            ax.set_xlabel("x")
        fig.tight_layout()
        figdir = Path(__file__).parent / "figs"
        figdir.mkdir(parents=True, exist_ok=True)
        fig.savefig(figdir / "swe_solitary_wave_profile.png", dpi=150)
        plt.close(fig)
        print(f"[fig] wrote {figdir}/swe_solitary_wave_profile.png")
    except Exception as e:  # figure is a report nicety, not the gate
        print(f"[fig] skipped ({e})")

    # ---- results.json (zero hand transcription) ----
    out = {
        "benchmark": CASE["code"],
        "mission_id": "m30345",
        "round": 1,
        "params": {k: v for k, v in CASE.items() if k != "cfl"},
        "cfl": CASE["cfl"],
        "reference": {
            "peak": p["h0"] + p["a"],
            "c": p["c"], "c0": p["c0"], "w": p["w"],
            "l2_rel_ideal": 0.0, "mass_drift_ideal": 0.0,
        },
        "cases": [ {k: v for k, v in r.items() if k != "profile"} for r in results ],
    }
    outpath = Path(__file__).parent / "results.json"
    outpath.write_text(json.dumps(out, indent=2, default=float))
    print(f"[json] wrote {outpath}")
    return out


if __name__ == "__main__":
    main()
