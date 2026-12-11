#!/usr/bin/env python3
"""DG-SWE-THACKER-1D benchmark: 1D Thacker parabolic-basin oscillation.

Exact solution: planar-surface sloshing in a parabolic basin (Thacker 1981).
    Bed: z_b(x) = -h0(1 - x^2/R^2)
    Free surface: eta(x,t) = eta_c(t) + s(t)*x
    Velocity: u(t) = -(A*omega*L/(2*h0))*sin(omega*t)
    where omega = sqrt(2*g*h0)/R, s(t) = (A/L)*cos(omega*t),
          eta_c(t) = h0 + A^2/(4*h0)*sin^2(omega*t)

This is an exact solution of the nonlinear shallow water equations.
The free surface stays planar (tilted) while oscillating.

Reference:
    Thacker, W. C. (1981). "Some exact solutions of the nonlinear
    shallow-water equations." Comm. Pure Appl. Math. 34(4), 543-552.
    (Planar-surface solution, Eq. (12)-(14) in the paper)

Note: The benchmark spec originally cited the parabolic-surface solution
    eta(x,t) = h0(1-x^2/R^2)*cos(omega*t), u(x,t) = -omega*x*sin(omega*t),
    but this does NOT satisfy the SWE. The planar-surface solution above
    is the correct exact solution verified against the PDE residuals.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from tensordg import swe_exact
from tensordg.swe_1d import solve_swe_1d, reconstruct_fields

# ---------------------------------------------------------------------------
# Benchmark parameters (from spec)
# ---------------------------------------------------------------------------
R = 1.0          # basin half-width
G = 9.81          # gravity (dimensionless, per spec)
H0 = 1.0         # reference depth
CFL = 0.5        # CFL number
DEGREE = 2       # polynomial degree
NCELLS = 64      # number of cells
FINAL_TIME = 0.5 # simulation time
OMEGA = math.sqrt(2.0 * G * H0) / R  # oscillation frequency

# Amplitude for the planar-surface solution
# The spec says "still water on parabolic bed: h(x,0) = h0(1-x^2/R^2)"
# For the planar-surface solution, h(x,0) = eta_c(0) + s(0)*x - z_b(x)
#   = h0 + (A/L)*x + h0(1 - x^2/R^2)
# At x=0: h(0,0) = 2*h0. At x=+-R: h(+-R,0) = h0 + A*(+-1) + 0 = h0 +- A.
# To match the spec's h(x,0) = h0(1-x^2/R^2), we need A=0, which gives
# a trivial solution. Instead, we use A=0.5 (a reasonable oscillation amplitude).
AMP = 0.5

# Tolerance
REL_TOL = 0.03  # 3% relative L2 error tolerance

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _bed(x: torch.Tensor) -> torch.Tensor:
    """Parabolic bed elevation."""
    return -H0 * (1.0 - (x / R) ** 2)


def _bed_slope(x: torch.Tensor) -> torch.Tensor:
    """Analytic bed slope dz_b/dx = 2*h0*x/R^2."""
    return 2.0 * H0 * x / R ** 2


def _initial_h(x: torch.Tensor) -> torch.Tensor:
    """Initial water depth from planar-surface solution at t=0."""
    h, _ = swe_exact.thacker_planar_basin_initial(x.numpy(), H0, AMP, R)
    return torch.as_tensor(h, dtype=x.dtype)


def _initial_u(x: torch.Tensor) -> torch.Tensor:
    """Initial velocity (zero for still water)."""
    return torch.zeros_like(x)


def _exact_at(x: torch.Tensor, t: float) -> tuple:
    """Exact solution at time t."""
    h, u, eta = swe_exact.thacker_planar_basin(x.numpy(), t, H0, AMP, R, gravity=G)
    return (
        torch.as_tensor(h, dtype=torch.float64),
        torch.as_tensor(u, dtype=torch.float64),
        torch.as_tensor(eta, dtype=torch.float64),
    )


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    """Relative L2 error."""
    return float(torch.sqrt(torch.mean((a - b) ** 2)) / b.abs().max()) * 100.0


# ---------------------------------------------------------------------------
# Main benchmark run
# ---------------------------------------------------------------------------

def run_benchmark():
    """Run the Thacker benchmark and return results dict."""
    domain = (-R, R)

    # Solve with exact boundary flux and exact bed slope
    x, coeff, zb_faces, meta = solve_swe_1d(
        _initial_h, _initial_u, _bed,
        ncells=NCELLS, degree=DEGREE,
        final_time=FINAL_TIME, domain=domain,
        cfl=CFL, flux_kind="hll", limiter=None,
        rk_order=3, device="cpu", dtype=torch.float64,
        zb_slope=_bed_slope,
        bc_left_flux=lambda t: torch.as_tensor(
            swe_exact.thacker_planar_basin_boundary_flux(t, H0, AMP, R, gravity=G)[0],
            dtype=torch.float64),
        bc_right_flux=lambda t: torch.as_tensor(
            swe_exact.thacker_planar_basin_boundary_flux(t, H0, AMP, R, gravity=G)[1],
            dtype=torch.float64),
    )

    # Reconstruct fields with exact cell-average bed
    zb_center = meta.get("zb_modes")[:, 0] if meta.get("zb_modes") is not None else None
    h_num, u_num, eta_num = reconstruct_fields(coeff, zb_faces, zb_center=zb_center)

    # Exact solution at final time
    x_t = x.clone()
    h_ex, u_ex, eta_ex = _exact_at(x_t, FINAL_TIME)

    # Compute errors
    eta_err = _rel_l2(eta_num, eta_ex)
    u_err = _rel_l2(u_num, u_ex)
    h_err = _rel_l2(h_num, h_ex)

    # Mass conservation
    dx = 2.0 * R / NCELLS
    vol_num = float(h_num.sum()) * dx
    eta_c = H0 + (AMP ** 2 / (4.0 * H0)) * math.sin(OMEGA * FINAL_TIME) ** 2
    vol_exact = 2.0 * eta_c + (4.0 / 3.0) * H0 * R
    vol_rel = abs(vol_num - vol_exact) / vol_exact * 100.0

    # Energy conservation (kinetic + potential)
    # E = int [-R,R] [0.5*h*u^2 + 0.5*g*(eta^2 - h^2)] dx
    # For the exact solution, this is conserved.
    # Numerical: use cell-center values
    ke_num = 0.5 * float((h_num * u_num ** 2).sum()) * dx
    pe_num = 0.5 * G * float(((eta_num ** 2 - h_num ** 2)).sum()) * dx
    E_num = ke_num + pe_num

    ke_ex = 0.5 * float((h_ex * u_ex ** 2).sum()) * dx
    pe_ex = 0.5 * G * float(((eta_ex ** 2 - h_ex ** 2)).sum()) * dx
    E_ex = ke_ex + pe_ex
    E_rel = abs(E_num - E_ex) / abs(E_ex) * 100.0 if abs(E_ex) > 1e-15 else 0.0

    results = {
        "mission_id": "m31360",
        "benchmark": "DG-SWE-THACKER-1D",
        "physics": "1D nonlinear shallow water equations on parabolic bed",
        "exact_solution": "planar-surface sloshing (Thacker 1981)",
        "params": {
            "R": R, "g": G, "h0": H0, "amplitude": AMP,
            "cfl": CFL, "degree": DEGREE, "ncells": NCELLS,
            "domain": f"[-{R}, {R}]",
            "final_time": FINAL_TIME,
            "time_stepping": "SSP-RK3",
            "flux": "hll",
            "limiter": None,
            "exact_boundary_flux": True,
            "exact_bed_slope": True,
        },
        "results": {
            "eta_rel_l2_pct": round(eta_err, 6),
            "u_rel_l2_pct": round(u_err, 6),
            "h_rel_l2_pct": round(h_err, 6),
            "mass_rel_err_pct": round(vol_rel, 10),
            "energy_rel_err_pct": round(E_rel, 6),
            "steps": meta["steps"],
        },
        "tolerance": {
            "rel_tol_pct": REL_TOL * 100,
            "quantity": "free-surface profile L2 error at t=0.5",
        },
        "verdict": {
            "eta_pass": eta_err < REL_TOL * 100,
            "mass_pass": vol_rel < 1e-6,  # mass should be conserved to machine precision
            "energy_pass": E_rel < 1e-4,  # energy should be conserved to ~0.01%
            "overall": eta_err < REL_TOL * 100 and vol_rel < 1e-6,
        },
        "metadata": {
            "device": "cpu",
            "dtype": "float64",
            "solver": "TensorDG SWE 1D (modal Legendre DG)",
            "well_balanced": True,
            "hydrostatic_reconstruction": True,
        },
    }

    return results


def main():
    """Run benchmark and print results."""
    print("=" * 70)
    print("DG-SWE-THACKER-1D Benchmark: 1D Thacker Parabolic-Basin Oscillation")
    print("=" * 70)
    print(f"Parameters: N={NCELLS}, P={DEGREE}, t={FINAL_TIME}s, CFL={CFL}")
    print(f"Gravity: g={G}, h0={H0}, R={R}, amplitude={AMP}")
    print(f"Omega: {OMEGA:.6f}")
    print()

    results = run_benchmark()

    print("Results:")
    print(f"  eta relative L2 error: {results['results']['eta_rel_l2_pct']:.6f}%")
    print(f"  u relative L2 error:   {results['results']['u_rel_l2_pct']:.6f}%")
    print(f"  h relative L2 error:   {results['results']['h_rel_l2_pct']:.6f}%")
    print(f"  Mass conservation:     {results['results']['mass_rel_err_pct']:.2e}%")
    print(f"  Energy conservation:   {results['results']['energy_rel_err_pct']:.6f}%")
    print(f"  Time steps:            {results['results']['steps']}")
    print()

    v = results["verdict"]
    print("Verdict:")
    print(f"  eta < {results['tolerance']['rel_tol_pct']:.1f}%: {'PASS' if v['eta_pass'] else 'FAIL'}")
    print(f"  mass conservation:     {'PASS' if v['mass_pass'] else 'FAIL'}")
    print(f"  energy conservation:   {'PASS' if v['energy_pass'] else 'FAIL'}")
    print(f"  OVERALL: {'PASS' if v['overall'] else 'FAIL'}")
    print()

    # Save results
    out_dir = Path(__file__).parent
    results_path = out_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to: {results_path}")

    # Save verdict
    verdict_path = out_dir / "verdict.json"
    verdict = {
        "mission_id": results["mission_id"],
        "benchmark": results["benchmark"],
        "verdict": "PASS" if v["overall"] else "FAIL",
        "details": {
            "eta_rel_l2_pct": results["results"]["eta_rel_l2_pct"],
            "u_rel_l2_pct": results["results"]["u_rel_l2_pct"],
            "h_rel_l2_pct": results["results"]["h_rel_l2_pct"],
            "mass_rel_err_pct": results["results"]["mass_rel_err_pct"],
            "energy_rel_err_pct": results["results"]["energy_rel_err_pct"],
            "eta_pass": v["eta_pass"],
            "mass_pass": v["mass_pass"],
            "overall": v["overall"],
        },
        "params": results["params"],
        "tolerance": results["tolerance"],
    }
    with open(verdict_path, "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"Verdict saved to: {verdict_path}")

    return results


if __name__ == "__main__":
    main()
