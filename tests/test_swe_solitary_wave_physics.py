"""Regression test: SWE solitary-wave peak speed and conservation (m30433).

The 1-D nonlinear SWE are *non-dispersive*: they admit no exact solitary-wave
solution with the far field at rest.  A Boussinesq-seeded wave therefore does
**not** propagate at the Boussinesq speed ``c = sqrt(g (h0+a))``; the peak
advances at the right-going characteristic speed of the (approximate)
right-running simple wave,

    u_peak + sqrt(g h_peak) = 3 sqrt(g (h0+a)) - 2 sqrt(g h0),

which is O(a/h0) faster than the Boussinesq speed.  This test pins down that
physical behaviour (and the exact mass conservation) so that a future solver
regression is caught.  It is *not* a test that the SWE peak speed equals the
Boussinesq speed -- that equality is physically false for the SWE.

See ``benchmarks/DG-SWE-SOLITARY-WAVE/verdict.json`` (m30433, round 4) for the
full analysis.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import tensordg.swe_1d
from tensordg.swe_1d import solve_swe_1d, reconstruct_fields


def _sech2(x, w):
    return 1.0 / torch.cosh(x / w) ** 2


def _run(h0, a, ncells, degree, t_end, cfl, domain=(-60.0, 100.0)):
    g = 1.0
    tensordg.swe_1d.GRAVITY = g
    w = math.sqrt(4.0 * h0 ** 3 / (3.0 * a))
    c = math.sqrt(g * (h0 + a))

    def init_h(x):
        return h0 + a * _sech2(x, w)

    def init_u(x):
        eta = a * _sech2(x, w)
        return c * eta / (h0 + eta)

    def zb(x):
        return torch.zeros_like(x)

    x, coeff, zb_faces, meta = solve_swe_1d(
        init_h, init_u, zb, ncells=ncells, degree=degree,
        final_time=t_end, domain=domain, cfl=cfl, flux_kind="hll",
        limiter=None, rk_order=3, device="cpu", dtype=torch.float64,
        periodic=True,
    )
    h_avg, _, eta = reconstruct_fields(coeff, zb_faces)
    return x.numpy(), h_avg.numpy(), eta.numpy(), meta


def _subcell_peak(eta, x):
    i = int(np.argmax(eta))
    if i in (0, len(eta) - 1):
        return float(x[i]), float(eta[i])
    dx = x[1] - x[0]
    y0, y1, y2 = eta[i - 1], eta[i], eta[i + 1]
    denom = y2 - 2.0 * y1 + y0
    if abs(denom) < 1e-30:
        return float(x[i]), float(y1)
    return float(x[i] - 0.5 * dx * (y2 - y0) / denom), \
        float(y1 - 0.25 * (y2 - y0) ** 2 / denom)


def test_swe_mass_conservation_solitary_wave():
    """Global mass drift stays at round-off level over 2 soliton widths."""
    h0, a = 1.0, 0.05
    g = 1.0
    tensordg.swe_1d.GRAVITY = g
    w = math.sqrt(4.0 * h0 ** 3 / (3.0 * a))
    c = math.sqrt(g * (h0 + a))
    t_end = 2.0 * w / c
    x, h, _, meta = _run(h0, a, ncells=100, degree=1, t_end=t_end, cfl=0.15)
    dx = x[1] - x[0]
    m1 = float(np.sum(h) * dx)
    # initial mass on the same grid
    x_t = torch.as_tensor(x, dtype=torch.float64)
    m0 = float(np.sum((h0 + a / np.cosh(x / w) ** 2)) * dx)
    drift = abs(m1 - m0) / m0
    assert meta["reached_final_time"]
    assert drift < 1e-10, f"mass drift {drift:.3e} exceeds round-off"


def test_swe_peak_speed_simple_wave_limit():
    """Peak speed converges to 3*sqrt(g(h0+a)) - 2*sqrt(g h0) (simple wave).

    At a/h0 = 0.05 the simple-wave peak speed is ~4.8 % above the Boussinesq
    speed sqrt(g(h0+a)); the test asserts the *physical* value, not the
    Boussinesq one.  Tolerance 3 % covers the O(dx) sub-cell peak bias at
    N=200 (measured 4.29 % vs 4.82 % asymptote).
    """
    h0, a = 1.0, 0.05
    g = 1.0
    tensordg.swe_1d.GRAVITY = g
    w = math.sqrt(4.0 * h0 ** 3 / (3.0 * a))
    c_bouss = math.sqrt(g * (h0 + a))
    c0 = math.sqrt(g * h0)
    c_simple = 3.0 * math.sqrt(g * (h0 + a)) - 2.0 * c0
    t_end = 10.0 * w / c_bouss
    x, h, eta, meta = _run(h0, a, ncells=200, degree=1, t_end=t_end, cfl=0.15)
    x_peak, _ = _subcell_peak(eta, x)
    speed = x_peak / t_end
    assert meta["reached_final_time"]
    # physical (simple-wave) peak speed, not the Boussinesq speed
    assert abs(speed - c_simple) / c_simple < 0.03, (
        f"peak speed {speed:.5f} deviates >3% from simple-wave value "
        f"{c_simple:.5f}")
    # and it is clearly *not* the Boussinesq speed (documents the model gap)
    assert abs(speed - c_bouss) / c_bouss > 0.02, (
        f"peak speed {speed:.5f} unexpectedly close to Boussinesq speed "
        f"{c_bouss:.5f}; SWE is non-dispersive")


def test_swe_peak_height_preserved():
    """Peak height stays within 1 % of h0 + a over 10 soliton widths."""
    h0, a = 1.0, 0.05
    g = 1.0
    tensordg.swe_1d.GRAVITY = g
    w = math.sqrt(4.0 * h0 ** 3 / (3.0 * a))
    c = math.sqrt(g * (h0 + a))
    t_end = 10.0 * w / c
    x, h, eta, meta = _run(h0, a, ncells=200, degree=1, t_end=t_end, cfl=0.15)
    _, eta_max = _subcell_peak(eta, x)
    assert meta["reached_final_time"]
    assert abs(eta_max - (h0 + a)) / (h0 + a) < 0.01
