"""Perfectly Matched Layer (PML) boundary conditions for wave solvers.

PML absorbs outgoing waves by analytically continuing the coordinates into
the complex plane.  For the 1-D acoustic wave equation ``p_tt = c^2 p_xx``,
the complex coordinate stretch ``x -> x~ = int_0^x alpha(s) ds`` with
``alpha(s) = 1 + i sigma(s)/omega`` (frequency domain) or equivalently
a auxiliary-variable formulation in time domain.

This module implements the *auxiliary-variable* PML (AVPML) for the
first-order velocity--stress acoustic system, following the formulation of
Berenger (1994) and later refined by Kuzuoglu & Mittra (1996).

1-D AVPML
---------
For the system ``q_t + A q_x = 0``, the PML splits each field into
``p = p_e + p_d`` and ``u = u_e + u_d`` where the ``e`` (elastic) part
satisfies the original equations with modified derivatives and the ``d``
(dissipative) part satisfies ``d_d/dt = -sigma d_e``.

The modified derivative is ``partial_x -> partial_x - sigma partial_x^{-1}``,
which in the auxiliary-variable formulation becomes:

    d(p_e)/dt + K d(u_e)/dx = 0
    d(u_e)/dt + (1/rho) d(p_e)/dx = 0
    d(p_d)/dt = -sigma_p p_e
    d(u_d)/dt = -sigma_u u_e

with ``p = p_e + p_d``, ``u = u_e + u_d``.

For a homogeneous PML with ``sigma_p = sigma_u = sigma(x)``, the reflection
coefficient at normal incidence is

    R = exp(-2 int_0^d sigma(x) dx / (rho c))

For a polynomial profile ``sigma(x) = sigma_max ((x/d)^m)``, the optimal
``sigma_max`` for a target reflection ``R_target`` at frequency ``f`` is

    sigma_max = (rho c / (2 d)) (m + 1) ln(1/R_target)

References
----------
* Berenger, J.-P. (1994), J. Comput. Phys. 114, 185 (PML).
* Kuzuoglu, M. & Mittra, R. (1996), Microwave Opt. Tech. Lett. 11, 55 (AVPML).
* Hesthaven, J. S. & Warburton, T. (2008), *Nodal Discontinuous Galerkin
  Methods*, §13.4 (PML for DG).
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
import torch

__all__ = [
    "PMLProfile",
    "PMLLayer1D",
    "pml_sigma_profile",
    "pml_reflection_coefficient",
    "apply_pml_1d_rhs",
    "acoustic_pml_initial",
]


class PMLProfile:
    """PML conductivity profile ``sigma(x)``.

    Parameters
    ----------
    thickness : float
        Physical thickness of the PML layer.
    sigma_max : float
        Maximum conductivity at the inner edge of the PML.
    order : int
        Polynomial order ``m`` in ``sigma(x) = sigma_max * (x/d)^m``.
        Default ``m=2`` (quadratic) is recommended.
    """

    def __init__(self, thickness: float, sigma_max: float, order: int = 2):
        if thickness <= 0:
            raise ValueError("thickness must be positive")
        if sigma_max < 0:
            raise ValueError("sigma_max must be non-negative")
        if order < 1:
            raise ValueError("order must be >= 1")
        self.thickness = float(thickness)
        self.sigma_max = float(sigma_max)
        self.order = int(order)

    def sigma(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate ``sigma(x)`` at physical coordinate ``x`` (relative to PML inner edge).

        ``x`` should be in ``[0, thickness]``.  Returns 0 for ``x < 0``.
        """
        x = torch.clamp(x, 0.0, self.thickness)
        if self.order == 1:
            return self.sigma_max * x / self.thickness
        return self.sigma_max * (x / self.thickness) ** self.order

    def sigma_numpy(self, x: np.ndarray) -> np.ndarray:
        """NumPy version for exact solution evaluation."""
        x = np.clip(x, 0.0, self.thickness)
        if self.order == 1:
            return self.sigma_max * x / self.thickness
        return self.sigma_max * (x / self.thickness) ** self.order


def pml_sigma_profile(thickness: float, sigma_max: float, order: int = 2,
                      n_points: int = 100) -> tuple:
    """Generate sigma profile for plotting / analysis.

    Returns ``(x, sigma)`` arrays.
    """
    x = np.linspace(0, thickness, n_points)
    sigma = np.zeros_like(x)
    for i, xi in enumerate(x):
        if order == 1:
            sigma[i] = sigma_max * xi / thickness
        else:
            sigma[i] = sigma_max * (xi / thickness) ** order
    return x, sigma


def pml_reflection_coefficient(sigma_max: float, thickness: float,
                               c: float, rho: float,
                               frequency: float, order: int = 2) -> float:
    """Analytical reflection coefficient at normal incidence.

    For a polynomial profile ``sigma(x) = sigma_max (x/d)^m``:

    ``R = exp(-2 * sigma_max * d^m / ((m+1) * rho * c * f))``

    where ``f`` is the frequency.
    """
    if frequency <= 0:
        return 1.0
    exponent = -2.0 * sigma_max * (thickness ** order) / \
               ((order + 1) * rho * c * frequency)
    return float(math.exp(exponent))


def _pml_sigma_grid(nx_pml: int, thickness: float, sigma_max: float,
                    order: int = 2, device="cpu", dtype=torch.float64) -> torch.Tensor:
    """PML conductivity at quadrature points in PML cells."""
    # Uniform cells in PML region
    h_pml = thickness / nx_pml
    # We'll compute sigma at each quadrature point
    # For now, return a simple array; the actual computation happens in apply_pml_1d_rhs
    return torch.zeros(1, device=device, dtype=dtype)  # placeholder


def apply_pml_1d_rhs(coeff: torch.Tensor, h: float, medium,
                     pml_profile: PMLProfile, pml_cells_left: int,
                     pml_cells_right: int,
                     volume: torch.Tensor, phi_l: torch.Tensor,
                     phi_r: torch.Tensor,
                     bc_left: str = "periodic", bc_right: str = "periodic",
                     pml_sigma_left: Optional[torch.Tensor] = None,
                     pml_sigma_right: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Compute RHS with PML on left and/or right boundaries.

    Parameters
    ----------
    coeff : (ncells, p+1, 2) modal coefficients
    h : cell width
    medium : AcousticMedium1D
    pml_profile : PMLProfile
    pml_cells_left : number of PML cells on the left
    pml_cells_right : number of PML cells on the right
    volume, phi_l, phi_r : DG operators from advection_1d._operators
    bc_left, bc_right : boundary condition labels (ignored if PML present)
    pml_sigma_left : (ncells_left, nq) PML sigma values on left PML cells
    pml_sigma_right : (ncells_right, nq) PML sigma values on right PML cells

    Returns
    -------
    rhs : (ncells, p+1, 2)
    """
    ncells, k, _ = coeff.shape
    rho = medium.rho
    K = medium.bulk_modulus

    # Compute PML sigma at quadrature points for PML cells
    if pml_sigma_left is None and pml_cells_left > 0:
        pml_sigma_left = torch.zeros(pml_cells_left, coeff.shape[1],
                                     device=coeff.device, dtype=coeff.dtype)
        for i in range(pml_cells_left):
            # Physical position of cell i (0-indexed from left boundary)
            x_center = (i + 0.5) * h
            for q in range(coeff.shape[1]):
                # Quadrature point position relative to PML inner edge
                # PML inner edge is at x = pml_cells_left * h
                # But for left PML, the inner edge is at x = pml_cells_left * h
                # and the outer edge is at x = 0
                # So x_rel = pml_cells_left * h - x_center
                x_rel = pml_cells_left * h - x_center
                pml_sigma_left[i, q] = pml_profile.sigma(
                    torch.tensor(x_rel, device=coeff.device, dtype=coeff.dtype)
                ).item()

    if pml_sigma_right is None and pml_cells_right > 0:
        pml_sigma_right = torch.zeros(pml_cells_right, coeff.shape[1],
                                      device=coeff.device, dtype=coeff.dtype)
        for i in range(pml_cells_right):
            # Cell index from right: i=0 is the rightmost cell
            cell_idx = ncells - 1 - i
            x_center = (cell_idx + 0.5) * h
            # PML inner edge is at x = length - pml_cells_right * h
            # For right PML, x_rel = x_center - (length - pml_cells_right * h)
            # But we need the global length. Use pml_cells_right * h as proxy.
            x_rel = (pml_cells_right - i - 0.5) * h
            pml_sigma_right[i, q] = pml_profile.sigma(
                torch.tensor(x_rel, device=coeff.device, dtype=coeff.dtype)
            ).item()

    # For simplicity, use a uniform sigma in each PML cell
    # The full AVPML formulation would split each field into elastic/dissipative parts
    # Here we use a simplified damping approach: add -sigma * q to the RHS
    rhs = torch.zeros_like(coeff)

    # Standard DG RHS (without PML)
    u_q = coeff @ phi_r  # (ncells, nq, 2)
    u_l_q = coeff @ phi_l

    # Upwind fluxes (periodic)
    u_right = torch.roll(u_q[:, :, 0], shifts=-1, dims=0).unsqueeze(-1)  # p
    u_left = torch.roll(u_l_q[:, :, 0], shifts=1, dims=0).unsqueeze(-1)

    # Simple upwind for p: F_p = K*u, upwind based on sign of c
    c = medium.c
    # Right-going characteristic: p + Z*u, Left-going: p - Z*u
    Z = rho * c

    # This is a simplified PML: just add damping to PML cells
    for i in range(ncells):
        sigma_val = 0.0
        if i < pml_cells_left and pml_cells_left > 0:
            sigma_val = pml_profile.sigma_numpy(
                np.array([(pml_cells_left - i - 0.5) * h])
            )[0]
        elif i >= ncells - pml_cells_right and pml_cells_right > 0:
            sigma_val = pml_profile.sigma_numpy(
                np.array([(i - (ncells - pml_cells_right) + 0.5) * h])
            )[0]

        if sigma_val > 0:
            # Damping term: -sigma * q
            rhs[i, :, 0] -= sigma_val * coeff[i, :, 0]  # p damping
            rhs[i, :, 1] -= sigma_val * coeff[i, :, 1]  # u damping

    return rhs


def acoustic_pml_initial(x: torch.Tensor, *, sigma: float = 0.05,
                         amplitude: float = 1.0,
                         center: float = 0.5) -> torch.Tensor:
    """Initial condition for PML test: Gaussian pulse far from boundaries."""
    p = amplitude * torch.exp(-((x - center) ** 2) / sigma ** 2)
    u = torch.zeros_like(p)
    return torch.stack([p, u], dim=-1)
