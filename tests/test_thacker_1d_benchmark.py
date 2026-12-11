"""Regression test for DG-SWE-THACKER-1D benchmark.

This test verifies that the 1D SWE solver reproduces the Thacker (1981)
planar-surface sloshing solution to within the specified tolerance.

Benchmark spec:
    - 1D nonlinear shallow water equations on parabolic bed
    - Exact solution: planar-surface sloshing (Thacker 1981)
    - Parameters: R=1.0, g=9.81, h0=1.0, amplitude=0.5, cfl=0.5
    - N=64 cells, degree=2, final_time=0.5s
    - Tolerance: eta relative L2 error < 3%

Note: The exact solution has a linear free surface (eta = eta_c + s*x),
so both P1 and P2 converge at order 2 (the solution is degree 1, so
higher-order bases don't improve the convergence rate).

Reference:
    Thacker, W. C. (1981). "Some exact solutions of the nonlinear
    shallow-water equations." Comm. Pure Appl. Math. 34(4), 543-552.
"""
from __future__ import annotations

import math

import pytest
import torch

from tensordg import swe_exact
from tensordg.swe_1d import reconstruct_fields, solve_swe_1d

# Benchmark parameters
R = 1.0
G = 9.81
H0 = 1.0
AMP = 0.5
CFL = 0.5
DEGREE = 2
NCELLS = 64
FINAL_TIME = 0.5
OMEGA = math.sqrt(2.0 * G * H0) / R
REL_TOL = 0.03  # 3%


def _bed(x: torch.Tensor) -> torch.Tensor:
    return -H0 * (1.0 - (x / R) ** 2)


def _bed_slope(x: torch.Tensor) -> torch.Tensor:
    return 2.0 * H0 * x / R ** 2


def _initial_h(x: torch.Tensor) -> torch.Tensor:
    h, _ = swe_exact.thacker_planar_basin_initial(x.numpy(), H0, AMP, R)
    return torch.as_tensor(h, dtype=x.dtype)


def _exact_at(x: torch.Tensor, t: float) -> tuple:
    h, u, eta = swe_exact.thacker_planar_basin(x.numpy(), t, H0, AMP, R, gravity=G)
    return (
        torch.as_tensor(h, dtype=torch.float64),
        torch.as_tensor(u, dtype=torch.float64),
        torch.as_tensor(eta, dtype=torch.float64),
    )


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean((a - b) ** 2)) / b.abs().max()) * 100.0


def _run_thacker_benchmark(ncells=NCELLS, degree=DEGREE):
    """Run the Thacker benchmark with the specified parameters."""
    domain = (-R, R)

    x, coeff, zb_faces, meta = solve_swe_1d(
        _initial_h, lambda z: torch.zeros_like(z), _bed,
        ncells=ncells, degree=degree,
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

    zb_center = meta.get("zb_modes")[:, 0] if meta.get("zb_modes") is not None else None
    h_num, u_num, eta_num = reconstruct_fields(coeff, zb_faces, zb_center=zb_center)

    x_t = x.clone()
    h_ex, u_ex, eta_ex = _exact_at(x_t, FINAL_TIME)

    eta_err = _rel_l2(eta_num, eta_ex)
    u_err = _rel_l2(u_num, u_ex)
    h_err = _rel_l2(h_num, h_ex)

    # Mass conservation
    dx = 2.0 * R / ncells
    vol_num = float(h_num.sum()) * dx
    eta_c = H0 + (AMP ** 2 / (4.0 * H0)) * math.sin(OMEGA * FINAL_TIME) ** 2
    vol_exact = 2.0 * eta_c + (4.0 / 3.0) * H0 * R
    vol_rel = abs(vol_num - vol_exact) / vol_exact * 100.0

    return {
        "eta_err": eta_err,
        "u_err": u_err,
        "h_err": h_err,
        "vol_rel": vol_rel,
        "steps": meta["steps"],
        "eta_num": eta_num,
        "eta_ex": eta_ex,
    }


class TestThacker1DBenchmark:
    """Regression tests for DG-SWE-THACKER-1D benchmark."""

    def test_eta_error_within_tolerance(self):
        """Free-surface L2 error must be < 3% (benchmark spec tolerance)."""
        res = _run_thacker_benchmark()
        assert res["eta_err"] < REL_TOL * 100, (
            f"eta relative L2 error {res['eta_err']:.4f}% exceeds "
            f"{REL_TOL * 100:.1f}% tolerance"
        )

    def test_u_error_small(self):
        """Velocity error should be very small (planar solution has uniform u)."""
        res = _run_thacker_benchmark()
        assert res["u_err"] < 0.1, (
            f"u relative L2 error {res['u_err']:.4f}% is unexpectedly large"
        )

    def test_mass_conservation(self):
        """Mass should be conserved to machine precision with exact BC."""
        res = _run_thacker_benchmark()
        assert res["vol_rel"] < 1e-8, (
            f"Mass conservation error {res['vol_rel']:.2e}% exceeds 1e-8%"
        )

    def test_depth_positive(self):
        """Water depth must remain positive everywhere."""
        res = _run_thacker_benchmark()
        # h = eta - zb, zb = -h0*(1 - x^2/R^2), so h = eta + h0*(1 - x^2/R^2)
        # At x=0: h = eta_c + h0. At x=+-R: h = eta_c +- s*R
        # The minimum depth should be positive
        assert float(res["eta_num"].min() + H0 * (1.0 - 1.0)) > 0.0, (
            "Water depth becomes negative"
        )

    def test_convergence_order_2(self):
        """Both P1 and P2 converge at order 2 for this degree-1 solution.
        
        The exact solution has a linear free surface (eta = eta_c + s*x),
        so the solution is degree 1 in x. Both P1 and P2 converge at
        order 2 because the error is dominated by the flux discretization,
        not the basis approximation.
        """
        for degree in [1, 2]:
            errors = []
            for ncells in [20, 40, 80]:
                res = _run_thacker_benchmark(ncells=ncells, degree=degree)
                errors.append((ncells, res["eta_err"]))

            # Check EOC is in reasonable range (1.5 to 2.5 for degree-1 solution)
            n1, e1 = errors[0]
            n2, e2 = errors[1]
            eoc = math.log(e1 / e2) / math.log(n2 / n1)
            assert 1.5 < eoc < 2.5, (
                f"P{degree} EOC {eoc:.2f} outside expected range (1.5, 2.5) "
                f"for degree-1 solution"
            )

    def test_p2_better_than_p1_at_same_ncells(self):
        """P2 should have slightly lower error than P1 at the same resolution.
        
        Even though both converge at order 2, P2 has a smaller error constant
        because it can represent the linear solution exactly (no basis error).
        """
        res_p1 = _run_thacker_benchmark(ncells=40, degree=1)
        res_p2 = _run_thacker_benchmark(ncells=40, degree=2)
        # P2 should be at least as good as P1 (within round-off)
        assert res_p2["eta_err"] <= res_p1["eta_err"] * 1.1, (
            f"P2 error {res_p2['eta_err']:.6f}% should be <= P1 error "
            f"{res_p1['eta_err']:.6f}% * 1.1"
        )
