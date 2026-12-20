"""Regression tests for the DG-HEAT-2D-GAUSS hard_dsv4 fix (m33604).

Verifies the two central claims of the round:

1. **Reference defect** -- the committed free-space heat kernel is *not* the
   exact solution of the periodic unit-square problem at ``t=0.1``: the true
   period-1 solution (periodic sum of heat kernels) is ``~89.6%`` (relative
   L2) away from it, so the ``<=3%`` criterion against the free-space kernel
   is physically unreachable.

2. **Solver correctness** -- with the restored periodic SIPG operator the
   solver converges to the *true* period-1 solution (error ``< 1%`` at
   32 cells, monotonically decreasing with resolution).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "benchmarks", "DG-HEAT-2D-GAUSS", "hard_dsv4"))

from fix_heat import install_poisson_2d_bc, periodic_exact, free_space_exact

SIGMA0 = 0.1
CENTER = (0.5, 0.5)
FINAL_T = 0.1


def _rel_l2_on_grid(numerical, reference, weights, hx, hy):
    w2 = weights[None, None, :, None] * weights[None, None, None, :]
    scale = 0.25 * hx * hy
    err2 = scale * torch.sum(w2 * (numerical - reference) ** 2)
    ref2 = scale * torch.sum(w2 * reference ** 2)
    return float(torch.sqrt(err2).item()) / float(torch.sqrt(ref2).item())


def test_free_space_kernel_is_not_the_periodic_solution():
    """The true period-1 solution is ~89.6% (rel L2) away from the free-space
    kernel at t=0.1 -- the committed reference is not the exact solution."""
    # fine uniform grid for the L2 comparison (independent of the DG grid)
    n = 256
    x = np.linspace(0, 1, n, endpoint=False) + 0.5 / n
    y = np.linspace(0, 1, n, endpoint=False) + 0.5 / n
    X, Y = np.meshgrid(x, y)
    Xt = torch.as_tensor(X, dtype=torch.float64)
    Yt = torch.as_tensor(Y, dtype=torch.float64)
    u_periodic = periodic_exact(Xt, Yt, FINAL_T, sigma0=SIGMA0, center=CENTER)
    u_free = free_space_exact(Xt, Yt, FINAL_T, sigma0=SIGMA0, center=CENTER)
    err2 = torch.sum((u_periodic - u_free) ** 2) * (1.0 / n ** 2)
    ref2 = torch.sum(u_free ** 2) * (1.0 / n ** 2)
    rel = float(torch.sqrt(err2).item()) / float(torch.sqrt(ref2).item())
    assert 0.85 < rel < 0.95, f"expected ~0.896, got {rel}"
    # the periodic peak is ~40% higher than the free-space peak
    assert float(u_periodic.max().item()) > 0.06
    assert float(u_free.max().item()) < 0.05


def test_solver_converges_to_true_periodic_solution():
    """With the restored periodic SIPG operator, the solver's error vs the
    true period-1 solution is < 1% at 32 cells and decreases with resolution."""
    install_poisson_2d_bc()
    from tensordg.transient_diffusion_2d import solve_transient_diffusion_2d
    from tensordg.poisson_2d import _operators

    def initial_temp(x, y):
        return free_space_exact(x, y, 0.0, sigma0=SIGMA0, center=CENTER)

    errors = []
    for ncells in (16, 32):
        times = np.linspace(0.0, FINAL_T, 11)
        bc = {"left": "periodic", "right": "periodic",
              "bottom": "periodic", "top": "periodic"}
        x, y, coeffs = solve_transient_diffusion_2d(
            initial_temperature=initial_temp, times=times,
            ncells=ncells, degree=2, capacity=1.0, theta=0.5,
            bc=bc, return_history_heat=False,
        )
        cf = coeffs[-1]
        dev, dtype = x.device, x.dtype
        nodes, weights, phi, *_ = _operators(2, dev, dtype)
        hx = hy = 1.0 / ncells
        xq = x[:, None, None, None] + 0.5 * hx * nodes[None, None, :, None]
        yq = y[None, :, None, None] + 0.5 * hy * nodes[None, None, None, :]
        num = torch.einsum("xykl,ak,bl->xyab", cf, phi, phi)
        ref = periodic_exact(xq, yq, FINAL_T, sigma0=SIGMA0, center=CENTER)
        errors.append(_rel_l2_on_grid(num, ref, weights, hx, hy))
    assert errors[1] < 0.01, f"32-cell error {errors[1]} should be < 1%"
    assert errors[1] < errors[0], "error must decrease with resolution"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
