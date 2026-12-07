"""Regression gate for the DG-AD-DIFF-1D-PE100 benchmark (round 2 fix).

Round 1 (m30507) FAILed: the Pe=100 exponential boundary layer (thickness
O(1/Pe)=0.01 at x=1) is under-resolved on a *uniform* 20-cell mesh (h=0.05),
giving a relative L2 error of ~29% against the 2% tolerance.  The solver
itself is correct (P2 DG converges at O(h^3), see
:mod:`tests.test_advection_diffusion_1d`); the fix is a boundary-layer-adapted
Shishkin-type mesh in the case configuration.

These gates are the regression contract for that fix:

* ``test_benchmark_case_passes_on_adapted_mesh`` -- the benchmark configuration
  (20 cells, P2, Pe=100, upwind DG + SIPG) on the Shishkin mesh must meet the
  2% relative-L2 tolerance.  Reverting the case to a uniform mesh trips it.
* ``test_uniform_mesh_control_is_under_resolved`` -- the same case on a uniform
  20-cell mesh must *fail* the 2% gate (measured ~29%), proving the gate is
  not trivially satisfied and that the mesh adaptation is what carries the
  benchmark.
"""
from __future__ import annotations

import math

import torch

from tensordg.advection_diffusion_1d import (
    advection_diffusion_error,
    boundary_layer_mesh,
    solve_advection_diffusion_1d,
)

PECLET = 100.0
NCELLS = 20
DEGREE = 2
TOL = 0.02


def _relative_l2(mesh: str) -> float:
    cell_edges = (
        torch.tensor(boundary_layer_mesh(NCELLS, PECLET), dtype=torch.float64)
        if mesh == "shishkin"
        else None
    )
    centers, coeff, _ = solve_advection_diffusion_1d(
        ncells=NCELLS,
        degree=DEGREE,
        peclet=PECLET,
        speed=1.0,
        left_value=0.0,
        right_value=1.0,
        penalty=20.0,
        cell_edges=cell_edges,
    )
    return advection_diffusion_error(
        centers, coeff, peclet=PECLET, speed=1.0,
        left_value=0.0, right_value=1.0, cell_edges=cell_edges,
    )["relative_l2"]


def test_benchmark_case_passes_on_adapted_mesh():
    """The benchmark configuration on the Shishkin mesh meets the 2% gate."""
    rel = _relative_l2("shishkin")
    assert rel < TOL, f"adapted-mesh relative L2 error {rel:.4f} >= {TOL}"


def test_uniform_mesh_control_is_under_resolved():
    """The same case on a uniform 20-cell mesh is under-resolved (round-1 FAIL)."""
    rel = _relative_l2("uniform")
    assert rel > TOL, f"uniform-mesh relative L2 error {rel:.4f} <= {TOL} (gate cannot fail)"
    # Round-1 measured value is ~0.293; keep a loose floor so a regression that
    # silently improves the uniform solver still trips the "adapted mesh is
    # necessary" contract.
    assert rel > 0.10


def test_shishkin_mesh_has_expected_layer_structure():
    """The adapted mesh places ~half the cells inside the O(eps) layer."""
    edges = boundary_layer_mesh(NCELLS, PECLET)
    assert len(edges) == NCELLS + 1
    assert edges[0] == 0.0 and edges[-1] == 1.0
    assert all(b > a for a, b in zip(edges, edges[1:]))
    eps = 1.0 / PECLET
    sigma = min(0.5, 2.0 * eps * math.log(NCELLS))
    x_t = 1.0 - sigma
    # exactly half the cells are finer than the coarse-cell size
    widths = [b - a for a, b in zip(edges, edges[1:])]
    coarse = x_t / (NCELLS // 2)
    fine = (1.0 - x_t) / (NCELLS - NCELLS // 2)
    assert sum(w > coarse * 0.99 for w in widths) == NCELLS // 2
    assert sum(w < fine * 1.01 for w in widths) == NCELLS - NCELLS // 2
    # the layer cell size is ~O(eps), not O(1)
    assert fine < 0.01
