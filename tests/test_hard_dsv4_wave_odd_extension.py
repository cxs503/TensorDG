"""Regression tests for the DG-WAVE-2D-EXACT hard_dsv4 fix (m33604).

Verifies the odd-extension (method of images) equivalence that makes the
benchmark's Dirichlet standing wave solvable by the (verified-correct)
periodic acoustic solver:

1. ``u = sin(pi x) sin(pi y) cos(sqrt(2) pi t)`` is period-2 on ``[0,2]^2``
   and anti-period-1 (``u(x+1) = -u(x)``), so it vanishes on the Dirichlet
   boundary ``x=0,1`` and ``y=0,1`` -- the Dirichlet problem on ``[0,1]^2``
   is the restriction of the periodic problem on ``[0,2]^2``.

2. The periodic acoustic solver on ``[0,2]^2`` reproduces the exact
   standing wave with relative L2 error ``< 1%`` at 16 cells (and
   ``< 0.01%`` at 32 cells), monotonically decreasing with resolution.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import torch
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "benchmarks", "DG-WAVE-2D-EXACT", "hard_dsv4"))

from fix_wave import run_dirichlet_wave_via_periodic


def test_sine_mode_is_period2_and_vanishes_on_unit_boundary():
    """The exact mode is period-2 on [0,2]^2, anti-period-1, and satisfies the
    Dirichlet BC (u=0) on the [0,1]^2 boundary."""
    n = 65
    x = torch.linspace(0.0, 2.0, n, dtype=torch.float64)
    y = torch.linspace(0.0, 2.0, n, dtype=torch.float64)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    t = torch.as_tensor(0.3, dtype=torch.float64)
    u = torch.sin(math.pi * X) * torch.sin(math.pi * Y) * torch.cos(math.sqrt(2) * math.pi * t)
    # period-2: u(x+2, y) == u(x, y)  ->  u[64] == u[0] (endpoints)
    assert torch.allclose(u[64], u[0], atol=1e-12)
    # anti-period-1: u(x+1, y) == -u(x, y)  ->  u[32:64] == -u[0:32]
    assert torch.allclose(u[32:64], -u[0:32], atol=1e-12)
    # Dirichlet on [0,1]^2: u == 0 on x=0, x=1, y=0, y=1
    assert torch.allclose(u[0], torch.zeros_like(u[0]), atol=1e-12)
    assert torch.allclose(u[32], torch.zeros_like(u[32]), atol=1e-12)
    assert torch.allclose(u[:, 0], torch.zeros_like(u[:, 0]), atol=1e-12)
    assert torch.allclose(u[:, 32], torch.zeros_like(u[:, 32]), atol=1e-12)


def test_periodic_solver_reproduces_standing_wave():
    """The periodic acoustic solver on [0,2]^2 gives the exact standing wave
    with rel L2 error < 1% at 16 cells and < 0.01% at 32 cells."""
    from tensordg.acoustics import acoustic_sine_wave_exact

    t_min = 1.0 / math.sqrt(2.0)
    errors = []
    for nx in (16, 32):
        res, medium = run_dirichlet_wave_via_periodic(
            nx=nx, degree=2, final_time=1.0, c=1.0, cfl=0.2,
            snapshot_times=[t_min],
        )
        x, y = res.quadrature_grid()
        exact = acoustic_sine_wave_exact(x, y, t_min, medium=medium)
        err = res.relative_l2_error(exact, component=0, coeff=res.snapshots[t_min])
        errors.append(float(err))
    assert errors[0] < 0.01, f"16-cell error {errors[0]} should be < 1%"
    assert errors[1] < 1e-4, f"32-cell error {errors[1]} should be < 0.01%"
    assert errors[1] < errors[0], "error must decrease with resolution"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
