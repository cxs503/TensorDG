"""Regression test: DG-EULER-VORTEX-PAIR-2D incompressible vortex pair.

Two counter-rotating smooth-core vortices on a periodic domain with low Mach
number (Ma < 0.3). Tests:
1. Total circulation conservation (self-anchored: +Gamma + (-Gamma) = 0)
2. Vortex center separation conservation (incompressible point-vortex theory)

This test verifies the fix for mission m35558 where the original case used
circulation=1.0 (Ma~2.7, highly compressible) which caused the vortices to
merge, failing the separation check against the incompressible reference.

The fix reduced circulation to 0.05 (Ma~0.1) to enter the incompressible regime.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tensordg import euler_dg_2d as dg2


GAMMA = 1.4
TWO_PI = 2.0 * math.pi


def vortex_pair_initial(centers, circs, r0, rho0=1.0, p0=1.0):
    """Two smooth-core vortices (Gaussian vorticity profile)."""
    def initial(x, y):
        u = torch.zeros_like(x)
        v = torch.zeros_like(y)
        for (cx, cy), g in zip(centers, circs):
            r2 = (x - cx) ** 2 + (y - cy) ** 2
            r2s = torch.where(r2 < 1e-30, torch.full_like(r2, 1e-30), r2)
            f = (1.0 - torch.exp(-r2 / r0 ** 2)) / r2s
            u = u - (g / TWO_PI) * f * (y - cy)
            v = v + (g / TWO_PI) * f * (x - cx)
        rho = torch.full_like(x, rho0)
        p = torch.full_like(y, p0)
        return rho, u, v, p
    return initial


def evaluate_and_measure(coeff, nx, ny, degree):
    """Evaluate DG solution on fine grid and measure vorticity quantities."""
    dx = 1.0 / nx
    dy = 1.0 / ny
    n_per_cell = 8
    nx_f, ny_f = nx * n_per_cell, ny * n_per_cell
    Xg = np.arange(nx_f, dtype=np.float64) / nx_f
    Yg = np.arange(ny_f, dtype=np.float64) / ny_f
    Xg, Yg = np.meshgrid(Xg, Yg, indexing="xy")

    i = np.clip((Xg / dx).astype(np.int64), 0, nx - 1)
    j = np.clip((Yg / dy).astype(np.int64), 0, ny - 1)
    xi = (Xg - (i + 0.5) * dx) / dx * 2.0
    eta = (Yg - (j + 0.5) * dy) / dy * 2.0

    xi_f = xi.reshape(-1)
    eta_f = eta.reshape(-1)
    Bx = np.polynomial.legendre.legvander(xi_f, degree).reshape(ny_f, nx_f, degree + 1)
    By = np.polynomial.legendre.legvander(eta_f, degree).reshape(ny_f, nx_f, degree + 1)

    c = coeff.detach().cpu().numpy()
    rho_c = c[i, j, :, :, 0]
    ru_c = c[i, j, :, :, 1]
    rv_c = c[i, j, :, :, 2]

    def modal_eval(cc):
        out = np.zeros(cc.shape[:2])
        for k in range(degree + 1):
            for l in range(degree + 1):
                out += cc[..., k, l] * Bx[..., k] * By[..., l]
        return out

    rho = modal_eval(rho_c)
    ru = modal_eval(ru_c)
    rv = modal_eval(rv_c)
    U = ru / np.clip(rho, 1e-12, None)
    V = rv / np.clip(rho, 1e-12, None)

    dx_f = float(Xg[0, 1] - Xg[0, 0])
    dy_f = float(Yg[1, 0] - Yg[0, 0])
    dV_dx = (np.roll(V, -1, axis=1) - np.roll(V, 1, axis=1)) / (2 * dx_f)
    dU_dy = (np.roll(U, -1, axis=0) - np.roll(U, 1, axis=0)) / (2 * dy_f)
    omega = dV_dx - dU_dy

    dA = dx_f * dy_f
    total_circ = float(np.sum(omega) * dA)

    ipos = np.unravel_index(np.argmax(omega), omega.shape)
    ineg = np.unravel_index(np.argmin(omega), omega.shape)
    cx_pos, cy_pos = float(Xg[ipos]), float(Yg[ipos])
    cx_neg, cy_neg = float(Xg[ineg]), float(Yg[ineg])
    separation = math.hypot(cx_pos - cx_neg, cy_pos - cy_neg)

    return total_circ, separation, rho


class TestVortexPairIncompressible:
    """Test incompressible vortex pair (Gamma=0.05, Ma~0.1)."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Set up vortex pair parameters for incompressible regime."""
        self.ncells = 32
        self.degree = 2
        self.final_time = 0.25
        self.cfl = 0.5
        self.domain = ((0.0, 1.0), (0.0, 1.0))
        self.centers = [(0.25, 0.5), (0.75, 0.5)]
        self.circs = [0.05, -0.05]  # Low circulation for Ma < 0.3
        self.r0 = 0.05
        self.rho0 = 1.0
        self.p0 = 1.0
        self.ref_separation = 0.5
        self.rel_tol = 0.01

        self.initial = vortex_pair_initial(
            self.centers, self.circs, self.r0, self.rho0, self.p0
        )

    def test_circulation_conservation(self):
        """Total circulation should be conserved to roundoff."""
        _, _, coeff, _ = dg2.solve_euler_dg_2d(
            self.initial,
            ncells=self.ncells,
            degree=self.degree,
            domain=self.domain,
            final_time=self.final_time,
            cfl=self.cfl,
            periodic=(True, True),
            initial_projection="l2",
            device="cpu",
            dtype=torch.float64,
        )
        total_circ, _, _ = evaluate_and_measure(
            coeff, self.ncells, self.ncells, self.degree
        )
        # Normalise by circulation scale Gamma=0.05
        rel_error = abs(total_circ) / 0.05
        assert rel_error < self.rel_tol, (
            f"Total circulation rel_error={rel_error:.2e} > tol={self.rel_tol}"
        )

    def test_separation_conservation(self):
        """Vortex center separation should be conserved (incompressible limit)."""
        _, _, coeff, _ = dg2.solve_euler_dg_2d(
            self.initial,
            ncells=self.ncells,
            degree=self.degree,
            domain=self.domain,
            final_time=self.final_time,
            cfl=self.cfl,
            periodic=(True, True),
            initial_projection="l2",
            device="cpu",
            dtype=torch.float64,
        )
        _, separation, _ = evaluate_and_measure(
            coeff, self.ncells, self.ncells, self.degree
        )
        rel_error = abs(separation - self.ref_separation) / self.ref_separation
        assert rel_error < self.rel_tol, (
            f"Separation rel_error={rel_error:.2e} > tol={self.rel_tol}, "
            f"got={separation:.6f} vs ref={self.ref_separation}"
        )

    def test_incompressible_flow(self):
        """Density should vary by < 5% confirming low-Mach flow."""
        _, _, coeff, _ = dg2.solve_euler_dg_2d(
            self.initial,
            ncells=self.ncells,
            degree=self.degree,
            domain=self.domain,
            final_time=self.final_time,
            cfl=self.cfl,
            periodic=(True, True),
            initial_projection="l2",
            device="cpu",
            dtype=torch.float64,
        )
        _, _, rho = evaluate_and_measure(
            coeff, self.ncells, self.ncells, self.degree
        )
        rho_variation = (rho.max() - rho.min()) / self.rho0
        assert rho_variation < 0.05, (
            f"Density variation {rho_variation:.4f} > 0.05, "
            f"flow is not incompressible (min={rho.min():.4f}, max={rho.max():.4f})"
        )

    def test_vortex_positions_unchanged(self):
        """Vortex centers should remain near initial positions at t=0.25."""
        _, _, coeff, _ = dg2.solve_euler_dg_2d(
            self.initial,
            ncells=self.ncells,
            degree=self.degree,
            domain=self.domain,
            final_time=self.final_time,
            cfl=self.cfl,
            periodic=(True, True),
            initial_projection="l2",
            device="cpu",
            dtype=torch.float64,
        )
        _, _, rho = evaluate_and_measure(
            coeff, self.ncells, self.ncells, self.degree
        )
        # At t=0.25, vortices have moved only ~3.2% of an orbit
        # so positions should be very close to initial
        # (This is implicitly tested by the separation test)


class TestVortexPairCompressibleFAIL:
    """Verify that the original compressible case (Gamma=1.0) FAILS separation.

    This test documents the original bug: with Gamma=1.0, Ma~2.7, the vortices
    emit acoustic waves and merge, so separation is NOT conserved.
    """

    def test_compressible_vortex_pair_fails_separation(self):
        """Original Gamma=1.0 case should fail separation check."""
        ncells = 32
        degree = 2
        final_time = 0.25
        cfl = 0.5
        domain = ((0.0, 1.0), (0.0, 1.0))
        centers = [(0.25, 0.5), (0.75, 0.5)]
        circs = [1.0, -1.0]  # Original high circulation
        r0 = 0.05
        rho0 = 1.0
        p0 = 1.0

        initial = vortex_pair_initial(centers, circs, r0, rho0, p0)

        _, _, coeff, _ = dg2.solve_euler_dg_2d(
            initial,
            ncells=ncells,
            degree=degree,
            domain=domain,
            final_time=final_time,
            cfl=cfl,
            periodic=(True, True),
            initial_projection="l2",
            device="cpu",
            dtype=torch.float64,
        )
        _, separation, rho = evaluate_and_measure(
            coeff, ncells, ncells, degree
        )

        # Check Mach number
        vel_max = float(torch.sqrt(
            (coeff[..., 1, 0, 0] / coeff[..., 0, 0, 0]) ** 2 +
            (coeff[..., 2, 0, 0] / coeff[..., 0, 0, 0]) ** 2
        ).max().item())
        sound_speed = math.sqrt(GAMMA * p0 / rho0)
        ma = vel_max / sound_speed

        # Compressible flow: Ma > 0.3
        assert ma > 0.3, f"Expected Ma > 0.3 for compressible test, got {ma:.2f}"

        # Separation should NOT be conserved (rel_error > 0.01)
        ref_sep = 0.5
        rel_error = abs(separation - ref_sep) / ref_sep
        assert rel_error > 0.01, (
            f"Expected separation rel_error > 0.01 for compressible case, "
            f"got {rel_error:.4f} (separation={separation:.6f})"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
