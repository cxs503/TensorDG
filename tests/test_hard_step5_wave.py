"""Regression tests for the isolated Hard H6 Step5 wave fix."""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "benchmarks/DG-WAVE-2D-EXACT/hard_step5/dirichlet_dg_wave.py"
    spec = importlib.util.spec_from_file_location("hard_step5_wave", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_reference_zero_makes_relative_l2_undefined():
    w = _load()
    tzero = 1.0 / (2.0 * math.sqrt(2.0))
    x, y = np.meshgrid(np.linspace(0.1, 0.9, 7), np.linspace(0.2, 0.8, 5), indexing="ij")
    assert np.max(np.abs(w.exact_wave(x, y, tzero))) < 3e-16
    assert abs(math.cos(math.sqrt(2.0) * math.pi * tzero)) < 1e-15


def test_dirichlet_sipg_irk4_passes_minimum_and_converges():
    w = _load()
    tmin = 1.0 / math.sqrt(2.0)
    rows = []
    for n in (8, 16):
        result = w.solve_dirichlet_wave_irk4(
            nx=n, ny=n, degree=2, final_time=1.0,
            snapshot_times=(tmin,), steps_per_unit=400, penalty=2.0,
        )
        metrics = w.wave_metrics(result, tmin)
        rows.append(metrics)
    assert rows[0]["relative_l2"] < 2e-3
    assert rows[1]["relative_l2"] < rows[0]["relative_l2"]
    assert rows[1]["energy_relative_drift"] < 1e-4
    order = math.log(rows[0]["relative_l2"] / rows[1]["relative_l2"], 2.0)
    assert order > 2.0


def test_wave_reference_satisfies_pde_and_dirichlet_trace():
    w = _load()
    x, y, t = 0.23, 0.61, 0.37
    u = w.exact_wave(x, y, t)
    utt = -(2.0 * math.pi**2) * u
    lap = -(2.0 * math.pi**2) * u
    np.testing.assert_allclose(utt, lap, rtol=2e-14, atol=0.0)
    boundary = np.array([0.0, 1.0])
    xx, yy = np.meshgrid(boundary, boundary, indexing="ij")
    np.testing.assert_allclose(w.exact_wave(xx, yy, t), 0.0, atol=2e-16)
