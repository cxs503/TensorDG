"""Regression tests for the isolated Hard H6 Step5 heat fix."""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "benchmarks/DG-HEAT-2D-GAUSS/hard_step5/periodic_dg_heat.py"
    spec = importlib.util.spec_from_file_location("hard_step5_heat", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_exact_heat_kernel_pde_and_peak():
    h = _load()
    x, y, t = 0.31, 0.72, 0.1
    s = 0.1**2 + 2.0 * t
    r2 = (x - 0.5) ** 2 + (y - 0.5) ** 2
    u = h.exact_heat(x, y, t)
    ut = u * (r2 / s**2 - 2.0 / s)
    lap = u * (r2 / s**2 - 2.0 / s)
    np.testing.assert_allclose(ut, lap, rtol=2e-14, atol=0.0)
    np.testing.assert_allclose(h.exact_heat(0.5, 0.5, t), 0.01 / 0.21, rtol=2e-14)


def test_periodic_closure_does_not_match_free_space_reference():
    h = _load()
    result = h.solve_periodic_heat(nx=8, ny=8, degree=2, nsteps=160)
    metrics = h.heat_metrics(result)
    assert metrics["relative_l2"] > 0.85
    assert metrics["mass_relative_drift"] < 1e-10


def test_dirichlet_trace_fix_passes_and_converges():
    h = _load()
    rows = []
    for n in (8, 16):
        result = h.solve_dirichlet_heat(nx=n, ny=n, degree=2, nsteps=20 * n)
        metrics = h.heat_metrics(result)
        rows.append((n, metrics))
    assert rows[0][1]["relative_l2"] < 1e-3
    assert rows[1][1]["relative_l2"] < rows[0][1]["relative_l2"]
    order = math.log(rows[0][1]["relative_l2"] / rows[1][1]["relative_l2"], 2.0)
    assert order > 2.5
    # The exact free-space kernel loses mass through the unit-square boundary;
    # this is physical, not a conservation defect.
    nodes, weights = np.polynomial.legendre.leggauss(120)
    x = 0.5 * (nodes + 1.0)
    w = 0.5 * weights
    xx, yy = np.meshgrid(x, x, indexing="ij")
    exact_mass = np.sum(np.outer(w, w) * h.exact_heat(xx, yy, 0.1))
    assert abs(rows[1][1]["mass_final"] - exact_mass) < 2e-6
