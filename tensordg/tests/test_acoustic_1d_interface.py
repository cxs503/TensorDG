"""Regression tests for the 1-D acoustic impedance-interface solver.

These tests guard the fixes made for benchmark ``DG-ACOUSTIC-1D-REFLECT``
(mission m35141):

* the modal volume term must use ``F @ volume[j, :]`` (row ``j``), matching
  the :mod:`tensordg.advection_1d` convention ``volume[i, j] = int P_j P'_i``;
  the previous code used the transposed column, which made the scheme unstable.
* the interior face states must be the *adjacent* traces (right face of cell
  ``i`` pairs with the left trace of cell ``i+1``); the previous code paired
  like-named traces, corrupting the Riemann flux.
* the Dirichlet (``p = 0``) boundary correction must be applied only to the
  boundary cell, not to every cell.
* the solver must support piecewise media (an impedance interface) and
  reproduce the exact Riemann reflection / transmission coefficients.

The interface test uses a *right-going* incident pulse (``p = Z1 u``) so that
the measured reflected / transmitted peaks equal the exact coefficients
``R = (Z2-Z1)/(Z1+Z2)`` and ``T = 2 Z2/(Z1+Z2)`` (Kinsler et al., *Fundamentals
of Acoustics*, 4th ed., Ch. 4).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

# Add tensordg to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tensordg.acoustics_1d import (  # noqa: E402
    AcousticMedium1D,
    acoustic_riemann_flux,
    solve_acoustic_1d,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _right_going_ic(x: torch.Tensor, *, amplitude: float = 1.0, sigma: float = 0.05,
                    center: float = 0.25, z1: float = 1.0) -> torch.Tensor:
    """Pure right-going Gaussian pulse: ``p = A g``, ``u = (A/Z1) g``."""
    g = torch.exp(-((x - center) ** 2) / sigma ** 2)
    p = amplitude * g
    u = (amplitude / z1) * g
    return torch.stack([p, u], dim=-1)


def _run_interface(ncells: int, degree: int, *, length: float = 2.0,
                   final_time: float = 1.5, cfl: float = 0.5,
                   sigma: float = 0.05, center: float = 0.25):
    """Run the two-medium interface case and return (ref_peak, trans_peak)."""
    m1 = AcousticMedium1D(rho=1.0, c=1.0)   # Z1 = 1
    m2 = AcousticMedium1D(rho=2.0, c=1.0)   # Z2 = 2
    media = [m1] * (ncells // 2) + [m2] * (ncells // 2)
    z1 = m1.impedance
    result = solve_acoustic_1d(
        ncells=ncells, degree=degree, final_time=final_time, length=length,
        medium=media, cfl=cfl,
        bc_left="dirichlet", bc_right="dirichlet",
        initial=lambda x: _right_going_ic(x, sigma=sigma, center=center, z1=z1),
    )
    p = result.pressure()                      # (ncells, nq)
    per_cell = p.max(dim=1).values.abs()
    ref_peak = per_cell[: ncells // 2].max().item()
    trans_peak = per_cell[ncells // 2:].max().item()
    return ref_peak, trans_peak


# ---------------------------------------------------------------------------
# Riemann flux: homogeneous limit must match the classical formula
# ---------------------------------------------------------------------------
class TestRiemannFluxHomogeneous:
    def test_matches_classical_formula(self):
        """Two identical media must reproduce the classical homogeneous flux."""
        m = AcousticMedium1D(rho=2.0, c=3.0)
        left = torch.tensor([[1.0, 0.3]])     # (p, u)
        right = torch.tensor([[0.5, -0.1]])
        z = m.impedance
        p_star = 0.5 * (1.0 + 0.5) + 0.5 * z * (0.3 - (-0.1))
        u_star = 0.5 * (0.3 + (-0.1)) + 0.5 * (1.0 - 0.5) / z
        flux = acoustic_riemann_flux(left, right, m, m)
        assert torch.allclose(flux[0, 0], torch.tensor(m.bulk_modulus * u_star),
                              atol=1e-12)
        assert torch.allclose(flux[0, 1], torch.tensor(p_star / m.rho),
                              atol=1e-12)

    def test_two_medium_momentum_flux_continuous(self):
        """For continuous sound speed the momentum flux c^2 m* is single-valued."""
        m1 = AcousticMedium1D(rho=1.0, c=1.0)
        m2 = AcousticMedium1D(rho=2.0, c=1.0)
        left = torch.tensor([[1.0, 0.5]])
        right = torch.tensor([[0.2, 0.1]])
        flux = acoustic_riemann_flux(left, right, m1, m2)
        # m* = (mL + mR + (pL - pR)/c)/2 with c = 1
        m_l = m1.rho * 0.5
        m_r = m2.rho * 0.1
        m_star = 0.5 * (m_l + m_r + (1.0 - 0.2) / 1.0)
        assert torch.allclose(flux[0, 0], torch.tensor(1.0 ** 2 * m_star),
                              atol=1e-12)


# ---------------------------------------------------------------------------
# Interface physics: exact Riemann coefficients
# ---------------------------------------------------------------------------
class TestInterfaceCoefficients:
    R_EXACT = (2.0 - 1.0) / (2.0 + 1.0)      # 1/3
    T_EXACT = 2.0 * 2.0 / (2.0 + 1.0)         # 4/3
    TOL = 0.02

    def test_reflection_transmission_coefficients(self):
        """Reflected / transmitted peaks must match the exact Riemann
        coefficients to within 2% (a resolution where the fixed DG solver is
        accurate).  The pre-fix solver was unstable here (diverged) or used a
        wrong flux, so this test fails before the fix and passes after."""
        ref_peak, trans_peak = _run_interface(ncells=400, degree=1)
        r_err = abs(ref_peak - self.R_EXACT) / self.R_EXACT
        t_err = abs(trans_peak - self.T_EXACT) / self.T_EXACT
        assert r_err <= self.TOL, \
            f"reflected peak {ref_peak:.6f} vs R={self.R_EXACT:.6f} (rel err {r_err:.4f})"
        assert t_err <= self.TOL, \
            f"transmitted peak {trans_peak:.6f} vs T={self.T_EXACT:.6f} (rel err {t_err:.4f})"

    def test_reflected_peak_is_lowered_transmitted_raised(self):
        """Sanity: Z2 > Z1 => R in (0,1) and T in (1,2); the measured peaks
        must respect these bounds (guards against a sign / medium swap)."""
        ref_peak, trans_peak = _run_interface(ncells=400, degree=1)
        assert 0.0 < ref_peak < 1.0
        assert 1.0 < trans_peak < 2.0


# ---------------------------------------------------------------------------
# Stability / conservation (guards the volume-term and face-trace fixes)
# ---------------------------------------------------------------------------
class TestStability:
    def test_homogeneous_periodic_bounded(self):
        """A homogeneous periodic Gaussian must stay bounded (the transposed
        volume term made this diverge)."""
        m = AcousticMedium1D(rho=1.0, c=1.0)
        from tensordg.acoustics_1d import acoustic_pulse_initial
        result = solve_acoustic_1d(
            ncells=100, degree=1, final_time=0.2, length=1.0, medium=m,
            cfl=0.5, bc_left="periodic", bc_right="periodic",
            initial=lambda x: acoustic_pulse_initial(x, sigma=0.05,
                                                     amplitude=1.0, center=0.5),
        )
        peak = result.pressure().abs().max().item()
        assert math.isfinite(peak)
        assert peak < 1.5, f"pressure peak {peak} diverged"

    def test_interface_run_is_finite(self):
        """The interface case must produce a finite solution (the pre-fix
        solver overflowed to ~1e33)."""
        ref_peak, trans_peak = _run_interface(ncells=200, degree=1)
        assert math.isfinite(ref_peak) and math.isfinite(trans_peak)
        assert ref_peak < 5.0 and trans_peak < 5.0
