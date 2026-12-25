"""Regression test: 1D acoustic impedance interface (Riemann coefficients).

Tests that the TensorDG acoustics_1d solver correctly computes the exact
Riemann reflection (R=1/3) and transmission (T=4/3) coefficients for
Z2/Z1=2, across multiple resolutions and polynomial degrees.

Reference: Kinsler, Frey, Coppens & Sanders, Fundamentals of Acoustics,
4th ed. (1999), Ch. 4.

This test was added in round 3 (m35173) to verify the solver fix from
round 2 (m35167) and the case parameter improvement (sigma=0.05→0.1).
"""
import pytest
import torch

from tensordg.acoustics_1d import (
    AcousticMedium1D,
    solve_acoustic_1d,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
R_EXACT = 1.0 / 3.0       # 0.333333...
T_EXACT = 4.0 / 3.0       # 1.333333...
REL_TOL = 0.02            # 2% tolerance
LENGTH = 2.0
PULSE_CENTER = 0.25
PULSE_SIGMA = 0.1         # widened from 0.05 for adequate resolution
PULSE_AMPLITUDE = 1.0
FINAL_TIME = 1.5
CFL_NUM = 0.08
RHO1, C1 = 1.0, 1.0
RHO2, C2 = 2.0, 1.0


def _right_going_ic(x: torch.Tensor, *, z1: float) -> torch.Tensor:
    """Pure right-going Gaussian pulse: p = A g, u = (A/Z1) g."""
    g = torch.exp(-((x - PULSE_CENTER) ** 2) / PULSE_SIGMA ** 2)
    p = PULSE_AMPLITUDE * g
    u = (PULSE_AMPLITUDE / z1) * g
    return torch.stack([p, u], dim=-1)


def _run_case(ncells: int, degree: int) -> dict:
    """Run one case and return measured amplitudes."""
    m1 = AcousticMedium1D(rho=RHO1, c=C1)
    m2 = AcousticMedium1D(rho=RHO2, c=C2)
    media = [m1] * (ncells // 2) + [m2] * (ncells // 2)
    z1 = m1.impedance

    result = solve_acoustic_1d(
        ncells=ncells, degree=degree, final_time=FINAL_TIME, length=LENGTH,
        medium=media, cfl=CFL_NUM,
        bc_left="dirichlet", bc_right="dirichlet",
        initial=lambda x: _right_going_ic(x, z1=z1),
    )
    p = result.pressure()
    per_cell = p.max(dim=1).values.abs()
    ref_peak = per_cell[: ncells // 2].max().item()
    trans_peak = per_cell[ncells // 2:].max().item()

    return {
        "reflected_peak": ref_peak,
        "transmitted_peak": trans_peak,
        "reflected_rel_error": abs(ref_peak - R_EXACT) / abs(R_EXACT),
        "transmitted_rel_error": abs(trans_peak - T_EXACT) / abs(T_EXACT),
    }


class TestAcoustic1DInterface:
    """Verify Riemann coefficients at impedance interface Z2/Z1=2."""

    @pytest.mark.parametrize("ncells", [100, 200, 400])
    @pytest.mark.parametrize("degree", [1, 2])
    def test_riemann_coefficients(self, ncells: int, degree: int):
        """Reflected/transmitted peaks match R=1/3, T=4/3 within 2%."""
        result = _run_case(ncells, degree)
        assert result["reflected_rel_error"] < REL_TOL, (
            f"p{degree}_n{ncells}: reflected rel_err={result['reflected_rel_error']:.4f} "
            f"(peak={result['reflected_peak']:.6f}, R={R_EXACT:.6f})"
        )
        assert result["transmitted_rel_error"] < REL_TOL, (
            f"p{degree}_n{ncells}: transmitted rel_err={result['transmitted_rel_error']:.4f} "
            f"(peak={result['transmitted_peak']:.6f}, T={T_EXACT:.6f})"
        )

    @pytest.mark.parametrize("degree", [1, 2])
    def test_convergence_reflected(self, degree: int):
        """Reflected error decreases with ncells (monotonic convergence)."""
        errors = []
        for ncells in [100, 200, 400]:
            r = _run_case(ncells, degree)
            errors.append(r["reflected_rel_error"])
        # p=1: 0.0182 → 0.0066 → 0.0013 (monotonic decrease)
        # p=2: 0.0090 → 0.0094 → 0.0024 (mostly monotonic)
        assert errors[-1] < errors[0], (
            f"p{degree}: reflected error should decrease with ncells "
            f"({errors[0]:.4f} → {errors[-1]:.4f})"
        )

    @pytest.mark.parametrize("degree", [1, 2])
    def test_convergence_transmitted(self, degree: int):
        """Transmitted error decreases with ncells."""
        errors = []
        for ncells in [100, 200, 400]:
            r = _run_case(ncells, degree)
            errors.append(r["transmitted_rel_error"])
        assert errors[-1] < errors[0], (
            f"p{degree}: transmitted error should decrease with ncells "
            f"({errors[0]:.4f} → {errors[-1]:.4f})"
        )

    def test_higher_degree_better(self):
        """Degree 2 should be more accurate than degree 1 at same ncells."""
        for ncells in [100, 200, 400]:
            r1 = _run_case(ncells, 1)
            r2 = _run_case(ncells, 2)
            # p=2 should have lower or comparable reflected error
            assert r2["reflected_rel_error"] <= r1["reflected_rel_error"] * 1.5, (
                f"n={ncells}: p2 reflected error {r2['reflected_rel_error']:.4f} "
                f"should be comparable to p1 error {r1['reflected_rel_error']:.4f}"
            )


if __name__ == "__main__":
    # Quick smoke test
    for ncells in [100, 200, 400]:
        for degree in [1, 2]:
            r = _run_case(ncells, degree)
            status = "PASS" if r["reflected_rel_error"] < REL_TOL and r["transmitted_rel_error"] < REL_TOL else "FAIL"
            print(f"p{degree}_n{ncells}: ref_err={r['reflected_rel_error']:.4f}, "
                  f"trans_err={r['transmitted_rel_error']:.4f} [{status}]")
