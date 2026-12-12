"""Benchmark DG-SWE-STEADY-BUMP: well-balanced moving steady state over a bump.

Verifies that the TensorDG 1-D shallow-water solver (modal Legendre DG, P1,
SSP-RK3, HLL flux, Audusse hydrostatic reconstruction) maintains the *moving*
steady subcritical solution of the classical Goutal & Maurel (1997) /
Garcia-Navarro & Vazquez-Cendon (2000) parabolic-bump case:

    z_b(x) = 0.2 (1 - ((x - 10)/2)^2)   for 8 <= x <= 12,  0 elsewhere
    q = hu = 4.42 m^2/s  (constant discharge),  h(25) = 2 m
    H = z_b + h + q^2/(2 g h^2) = const  (Bernoulli head)

The exact steady state is a *moving* state (q = hu != 0), so the well-balanced
claim "flux divergence balances the bed-slope source" is non-trivial: a scheme
that is not well balanced would drift away from the steady state and the crest
depth h(x=10) would move off the exact value 1.7073474679150333 m.

Procedure
---------
1. Build the exact steady state (subcritical root of the Bernoulli cubic).
2. Time-march the solver *starting from the exact steady state* with
   inflow/outflow boundary fluxes (constant discharge), N=25 P1 SSP-RK3,
   CFL 0.4, well_balanced=True.
3. Evaluate the DG polynomial at the crest x=10 and read off h_crest and the
   numerical total Bernoulli head H = z_b(10) + h(10) + q^2/(2 g h(10)^2).
4. Compare against the exact reference values (rel_tol = 0.02 on h_crest).
5. Convergence/sensitivity: (a) crest-depth error vs final time t = 1..10
   (the well-balanced state must stay put, not drift linearly); (b) crest-depth
   error vs resolution N = 25/50/100 (must shrink).

Everything is written to ``benchmarks/DG-SWE-STEADY-BUMP/`` (numbers in
``results.json``, figure as PNG).  Run:

    PYTHONPATH=. python3 benchmarks/DG-SWE-STEADY-BUMP/run.py
"""
from __future__ import annotations

import json
import math
import os

import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensordg import swe_1d
from tensordg.swe_steady_bump import (
    DISCHARGE,
    DEPTH_OUT,
    DOMAIN,
    GRAVITY,
    BUMP_HEIGHT,
    bump_bed,
    bump_boundary_flux,
    bump_steady_state,
    critical_depth,
)

OUT = os.path.dirname(os.path.abspath(__file__))

# Reference values (from the case spec; independently re-derived below).
REF_H_CREST = 1.7073474679150333
REF_HEAD = 2.248934760448522
REL_TOL = 0.02


def _h_fn(x):
    return bump_steady_state(x)["h"]


def _u_fn(x):
    return bump_steady_state(x)["u"]


def _eval_dg(coeff, x, dx, degree):
    """Evaluate the modal Legendre DG polynomial at a point ``x`` (cell index
    ``c = floor((x - x_left)/dx)``, reference coordinate ``xi``)."""
    c = int((x - DOMAIN[0]) // dx)
    c = min(max(c, 0), coeff.shape[0] - 1)
    xc = DOMAIN[0] + (c + 0.5) * dx
    xi = 2.0 * (x - xc) / dx
    if degree == 1:
        basis = (1.0, xi)
    else:
        basis = (1.0, xi, 0.5 * (3.0 * xi * xi - 1.0))
    h = sum(coeff[c, k, 0].item() * basis[k] for k in range(degree + 1))
    hu = sum(coeff[c, k, 1].item() * basis[k] for k in range(degree + 1))
    return h, hu


def _rel_err(got, ref):
    return abs(got - ref) / abs(ref)


def _total_head(h, q=DISCHARGE, g=GRAVITY, z_b=BUMP_HEIGHT):
    """Total Bernoulli head H = z_b + h + q^2/(2 g h^2) (includes bed)."""
    return z_b + h + q * q / (2.0 * g * h * h)


def run_case(ncells, degree, final_time, cfl=0.4):
    """Time-march from the exact steady state; return crest diagnostics."""
    left = bump_boundary_flux("left")
    right = bump_boundary_flux("right")
    x, coeff, zb_faces, meta = swe_1d.solve_swe_1d(
        _h_fn, _u_fn, bump_bed, ncells=ncells, degree=degree,
        final_time=final_time, domain=DOMAIN, cfl=cfl, rk_order=3,
        well_balanced=True, bc_left_flux=left, bc_right_flux=right)
    dx = (DOMAIN[1] - DOMAIN[0]) / ncells
    h10, hu10 = _eval_dg(coeff, 10.0, dx, degree)
    head10 = _total_head(h10)
    return {
        "ncells": ncells,
        "degree": degree,
        "final_time": final_time,
        "steps": int(meta["steps"]),
        "dt_last": meta["dt"],
        "time_reached": meta["time_reached"],
        "h_crest": h10,
        "hu_crest": hu10,
        "head_crest": head10,
        "rel_err_h_crest": _rel_err(h10, REF_H_CREST),
        "rel_err_head": _rel_err(head10, REF_HEAD),
    }


def main():
    torch.set_num_threads(1)

    # ---- 0. Independent re-derivation of the reference values -------------
    # Total Bernoulli head at the outlet (flat bed z_b=0, h = depth_out):
    H_ref = DEPTH_OUT + DISCHARGE ** 2 / (2.0 * GRAVITY * DEPTH_OUT ** 2)
    # Subcritical root of h + q^2/(2 g h^2) = H - z_b(crest) at the crest:
    hc = critical_depth()
    target = H_ref - BUMP_HEIGHT
    lo, hi = hc * (1.0 + 1e-14), max(target, hc) * 4.0 + 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        f = mid + DISCHARGE ** 2 / (2.0 * GRAVITY * mid * mid) - target
        if f < 0.0:
            lo = mid
        else:
            hi = mid
    h_crest_ref = 0.5 * (lo + hi)
    assert abs(h_crest_ref - REF_H_CREST) < 1e-12, "reference re-derivation mismatch"
    assert abs(H_ref - REF_HEAD) < 1e-12, "reference re-derivation mismatch"

    # ---- 1. Primary run: N=25 P1 SSP-RK3 to t=4 ----------------------------
    primary = run_case(25, 1, 4.0)

    # ---- 2. Sensitivity: crest-depth error vs final time (well-balanced
    #          state must stay put, not drift linearly) ----------------------
    time_series = [run_case(25, 1, t) for t in (1.0, 2.0, 4.0, 10.0)]

    # ---- 3. Sensitivity: crest-depth error vs resolution --------------------
    res_series = [run_case(n, 1, 4.0) for n in (25, 50, 100)]

    # ---- 4. Verdict ----------------------------------------------------------
    got = primary["h_crest"]
    rel_err = primary["rel_err_h_crest"]
    passed = rel_err <= REL_TOL

    result = {
        "case": "DG-SWE-STEADY-BUMP",
        "reference": {
            "h_crest": REF_H_CREST,
            "head": REF_HEAD,
            "source": "Goutal & Maurel (1997); Garcia-Navarro & Vazquez-Cendon (2000)",
            "re_derived": {"h_crest": h_crest_ref, "head": H_ref},
        },
        "params": {
            "ncells": 25, "degree": 1, "domain": list(DOMAIN),
            "gravity": GRAVITY, "discharge": DISCHARGE, "depth_out": DEPTH_OUT,
            "bump_height": 0.2, "bump_half_width": 2.0,
            "time_stepping": "SSP-RK3", "cfl": 0.4,
            "boundary": "inflow/outflow (constant discharge)",
        },
        "primary": primary,
        "time_series": time_series,
        "res_series": res_series,
        "verdict": {
            "passed": passed,
            "rel_tol": REL_TOL,
            "rel_err_h_crest": rel_err,
            "rel_err_head": primary["rel_err_head"],
        },
    }

    # ---- 5. Figure: free surface vs exact + error vs time/resolution --------
    xg = torch.linspace(*DOMAIN, 401)
    ex = bump_steady_state(xg)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    ax = axes[0]
    ax.plot(xg, ex["eta"], "k-", lw=2, label="exact free surface $\\eta$")
    ax.plot(xg, bump_bed(xg), "k--", lw=1, label="bed $z_b$")
    ax.plot(xg, ex["h"], "C0:", lw=1.5, label="exact depth $h$")
    # numerical free surface at t=4 (N=25)
    x25, coeff25, zb_f25, _ = swe_1d.solve_swe_1d(
        _h_fn, _u_fn, bump_bed, ncells=25, degree=1, final_time=4.0,
        domain=DOMAIN, cfl=0.4, rk_order=3, well_balanced=True,
        bc_left_flux=bump_boundary_flux("left"),
        bc_right_flux=bump_boundary_flux("right"))
    h25 = swe_1d.reconstruct_fields(coeff25, zb_f25)[0]
    ax.plot(x25, h25 + bump_bed(x25), "C1-", lw=1.2,
            label=f"DG P1 N=25, t=4 s")
    ax.plot([10.0], [0.2 + primary["h_crest"]], "C1o", ms=6,
            label=f"num. crest $h_{{10}}$={primary['h_crest']:.4f}")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("elevation [m]")
    ax.set_title("steady free surface over the bump")
    ax.legend(fontsize=7)

    ax = axes[1]
    ts = [r["final_time"] for r in time_series]
    errs = [r["rel_err_h_crest"] for r in time_series]
    ax.semilogy(ts, errs, "o-", label="N=25 P1")
    ax.axhline(REL_TOL, color="r", ls="--", lw=1, label="rel_tol = 0.02")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("rel. error of $h_{10}$")
    ax.set_title("crest depth vs time (well-balanced drift)")
    ax.legend(fontsize=7)

    ax = axes[2]
    ns = [r["ncells"] for r in res_series]
    errs = [r["rel_err_h_crest"] for r in res_series]
    ax.loglog(ns, errs, "o-", label="P1, t=4 s")
    ax.axhline(REL_TOL, color="r", ls="--", lw=1, label="rel_tol = 0.02")
    ax.set_xlabel("N cells")
    ax.set_ylabel("rel. error of $h_{10}$")
    ax.set_title("crest depth vs resolution")
    ax.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_steady_bump.png"), dpi=130)
    plt.close(fig)

    with open(os.path.join(OUT, "results.json"), "w") as fh:
        json.dump(result, fh, indent=2)

    print("=" * 72)
    print("DG-SWE-STEADY-BUMP  (well-balanced moving steady state over a bump)")
    print("reference re-derived:  h_crest = %.15f  H = %.15f"
          % (h_crest_ref, H_ref))
    print("primary (N=25 P1 t=4):  h_crest = %.6f  rel_err = %.5f  "
          "head = %.6f  rel_err = %.5f"
          % (primary["h_crest"], primary["rel_err_h_crest"],
             primary["head_crest"], primary["rel_err_head"]))
    print("time series:  " + "  ".join(
        "t=%g err=%.4g" % (r["final_time"], r["rel_err_h_crest"])
        for r in time_series))
    print("res series:   " + "  ".join(
        "N=%d err=%.4g" % (r["ncells"], r["rel_err_h_crest"])
        for r in res_series))
    print("VERDICT: %s (rel_err_h_crest = %.5f <= rel_tol = %.2f)"
          % ("PASS" if passed else "FAIL", rel_err, REL_TOL))
    print("wrote %s/results.json and fig_steady_bump.png" % OUT)


if __name__ == "__main__":
    main()
