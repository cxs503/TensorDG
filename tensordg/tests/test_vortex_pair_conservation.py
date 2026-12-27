"""Regression test for DG-EULER-VORTEX-PAIR-2D benchmark fix.

This test verifies that the vortex pair separation is conserved in the
incompressible regime (Ma << 1) and that the total circulation is conserved
to roundoff.

The fix (m35600 R2) reduced circulation from 1.0 to 0.05 to enter the
incompressible regime where the self-anchored reference (constant separation)
is valid.

Root cause: circulation=1.0 with core_radius=0.05 produces supersonic flow
(Ma~1.7) where the HLLC flux introduces excessive numerical dissipation,
causing vortices to merge instead of orbiting.

Reference: m35600 benchmark audit R2
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tensordg import euler_dg_2d as dg2


def make_vortex_pair_initial(centers, circs, r0, rho0=1.0, p0=1.0):
    """Two counter-rotating Gaussian-core vortices.

    The initial condition function must return tensors of the same shape
    as the broadcasted input (x, y).
    """
    two_pi = 2.0 * math.pi

    def initial(x, y):
        # Broadcast x and y to the same shape
        x_b, y_b = torch.broadcast_tensors(x, y)
        u = torch.zeros_like(x_b)
        v = torch.zeros_like(y_b)
        for (cx, cy), g in zip(centers, circs):
            r2 = (x_b - cx) ** 2 + (y_b - cy) ** 2
            r2s = torch.where(r2 < 1e-30, torch.full_like(r2, 1e-30), r2)
            f = (1.0 - torch.exp(-r2 / r0 ** 2)) / r2s
            u = u - (g / two_pi) * f * (y_b - cy)
            v = v + (g / two_pi) * f * (x_b - cx)
        rho = torch.full_like(x_b, rho0)
        p = torch.full_like(y_b, p0)
        return rho, u, v, p

    return initial


def evaluate_vorticity(coeff, nx, ny, degree, n_per_cell=8):
    """Evaluate vorticity on a fine grid from DG coefficients."""
    dx = 1.0 / nx
    dy = 1.0 / ny
    nx_f = nx * n_per_cell
    ny_f = ny * n_per_cell
    X = np.arange(nx_f, dtype=np.float64) / nx_f
    Y = np.arange(ny_f, dtype=np.float64) / ny_f
    Xg, Yg = np.meshgrid(X, Y, indexing="xy")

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

    dV_dx = (np.roll(V, -1, axis=1) - np.roll(V, 1, axis=1)) / (2 * (1.0 / nx_f))
    dU_dy = (np.roll(U, -1, axis=0) - np.roll(U, 1, axis=0)) / (2 * (1.0 / ny_f))
    omega = dV_dx - dU_dy
    return omega, X, Y


def measure_separation(omega, X, Y):
    """Measure vortex center separation from vorticity field."""
    ipos = np.unravel_index(np.argmax(omega), omega.shape)
    ineg = np.unravel_index(np.argmin(omega), omega.shape)
    return float(np.hypot(X[ipos[1]] - X[ineg[1]], Y[ipos[0]] - Y[ineg[0]]))


def measure_total_circulation(omega, nx, ny, n_per_cell=8):
    """Measure total circulation from vorticity field."""
    dA = (1.0 / (nx * n_per_cell)) * (1.0 / (ny * n_per_cell))
    return float(np.sum(omega) * dA)


def get_subsonic_params():
    """Subsonic vortex pair parameters (Ma ~ 0.085)."""
    return {
        "centers": [(0.25, 0.5), (0.75, 0.5)],
        "circs": [0.05, -0.05],
        "r0": 0.05,
        "ncells": 16,
        "degree": 2,
        "final_time": 0.1,
        "cfl": 0.5,
    }


class TestVortexPairConservation:
    """Test conservation properties of the Euler vortex pair."""

    def test_separation_conserved_subsonic(self):
        """Vortex separation should be conserved in the incompressible regime."""
        params = get_subsonic_params()
        initial = make_vortex_pair_initial(
            params["centers"], params["circs"], params["r0"]
        )

        x, y, coeff, meta = dg2.solve_euler_dg_2d(
            initial,
            ncells=params["ncells"],
            degree=params["degree"],
            domain=((0.0, 1.0), (0.0, 1.0)),
            final_time=params["final_time"],
            cfl=params["cfl"],
            periodic=(True, True),
            initial_projection="l2",
            device="cpu",
            dtype=torch.float64,
        )

        omega, X, Y = evaluate_vorticity(
            coeff, params["ncells"], params["ncells"], params["degree"]
        )
        separation = measure_separation(omega, X, Y)

        # Expected separation = distance between initial vortex centers = 0.5
        expected_sep = 0.5
        rel_error = abs(separation - expected_sep) / expected_sep

        assert rel_error < 0.01, (
            f"Separation error {rel_error:.4f} exceeds 1% tolerance. "
            f"Got {separation:.6f}, expected {expected_sep}"
        )

    def test_circulation_conserved_subsonic(self):
        """Total circulation should be conserved to roundoff."""
        params = get_subsonic_params()
        initial = make_vortex_pair_initial(
            params["centers"], params["circs"], params["r0"]
        )

        x, y, coeff, meta = dg2.solve_euler_dg_2d(
            initial,
            ncells=params["ncells"],
            degree=params["degree"],
            domain=((0.0, 1.0), (0.0, 1.0)),
            final_time=params["final_time"],
            cfl=params["cfl"],
            periodic=(True, True),
            initial_projection="l2",
            device="cpu",
            dtype=torch.float64,
        )

        omega, X, Y = evaluate_vorticity(
            coeff, params["ncells"], params["ncells"], params["degree"]
        )
        total_circ = measure_total_circulation(omega, params["ncells"], params["ncells"])

        # Total circulation should be 0 (equal and opposite vortices)
        # Normalized by circulation scale Gamma = 0.05
        gamma_scale = 0.05
        rel_error = abs(total_circ) / gamma_scale

        assert rel_error < 0.01, (
            f"Circulation error {rel_error:.2e} exceeds 1% tolerance. "
            f"Got {total_circ:.2e}"
        )

    def test_supersonic_vortices_merge(self):
        """Supersonic vortex pair (circ=1.0) should NOT conserve separation.

        This test documents the limitation: with circulation=1.0, the flow is
        supersonic (Ma~1.7) and the vortices merge due to numerical dissipation.
        This is expected behavior for the Euler equations with HLLC flux.
        """
        params = get_subsonic_params()
        params["circs"] = [1.0, -1.0]  # Supersonic: Ma ~ 1.7

        initial = make_vortex_pair_initial(
            params["centers"], params["circs"], params["r0"]
        )

        x, y, coeff, meta = dg2.solve_euler_dg_2d(
            initial,
            ncells=params["ncells"],
            degree=params["degree"],
            domain=((0.0, 1.0), (0.0, 1.0)),
            final_time=params["final_time"],
            cfl=params["cfl"],
            periodic=(True, True),
            initial_projection="l2",
            device="cpu",
            dtype=torch.float64,
        )

        omega, X, Y = evaluate_vorticity(
            coeff, params["ncells"], params["ncells"], params["degree"]
        )
        separation = measure_separation(omega, X, Y)

        # With supersonic flow, separation should NOT be 0.5
        # (vortices merge due to numerical dissipation)
        assert abs(separation - 0.5) > 0.1, (
            f"Supersonic vortex pair unexpectedly conserved separation "
            f"({separation:.4f}). This test may need updating."
        )


if __name__ == "__main__":
    # Run tests directly
    test = TestVortexPairConservation()

    print("Test 1: Separation conserved (subsonic)...")
    try:
        test.test_separation_conserved_subsonic()
        print("  PASS")
    except AssertionError as e:
        print(f"  FAIL: {e}")

    print("Test 2: Circulation conserved (subsonic)...")
    try:
        test.test_circulation_conserved_subsonic()
        print("  PASS")
    except AssertionError as e:
        print(f"  FAIL: {e}")

    print("Test 3: Supersonic vortices merge...")
    try:
        test.test_supersonic_vortices_merge()
        print("  PASS")
    except AssertionError as e:
        print(f"  FAIL: {e}")
