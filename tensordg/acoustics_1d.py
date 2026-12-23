"""1-D linear acoustics with a modal DG solver (TensorDG).

Governing system (first order, conservative)::

    dp/dt + K du/dx = 0
    du/dt + (1/rho) dp/dx = 0

with ``K = rho c^2`` the bulk modulus, ``rho`` the density and ``c`` the
sound speed.  Eliminating ``u`` gives ``p_tt = c^2 p_xx``.

State layout: ``q = (p, u)``.

Features
--------
* Modal Legendre DG of degree ``p`` (``0 <= p <= 8``), reusing the operator
  pack from :func:`tensordg.advection_1d._operators`.
* Exact Godunov (upwind) flux for the constant-coefficient linear system::

      p* = (pL + pR)/2 + Z (uL - uR)/2 ,   u* = (uL + uR)/2 + (pL - pR)/(2 Z)

  with impedance ``Z = rho c``.
* SSP-RK3 (Shu--Osher 1988) time integration.
* Periodic and Dirichlet (``p=0``) boundary conditions.

Exact solutions
---------------
1. :func:`plane_wave_exact` -- a single travelling wave
   ``p = A cos(k(x - ct))``, ``u = (A/Z) cos(k(x - ct))``.
2. :func:`standing_wave_exact` -- ``p = A cos(kx) cos(omega t)``,
   ``u = -(A/(Z k)) sin(kx) sin(omega t)`` with ``omega = c k``.
3. :func:`gaussian_pulse_exact` -- d'Alembert solution of a Gaussian pulse.

References
----------
* Cockburn, S. & Shu, C.-W. (1998), J. Comput. Phys. 141, 199 (DG).
* Shu, C.-W. & Osher, S. (1988), SIAM J. Numer. Anal. 25, 615 (SSP-RK3).
"""
from __future__ import annotations

import math
from typing import Callable, Optional, Sequence

import numpy as np
import torch

from .advection_1d import _operators, MAX_DEGREE

__all__ = [
    "Acoustic1DResult",
    "AcousticMedium1D",
    "acoustic_energy_1d",
    "acoustic_flux",
    "acoustic_riemann_flux",
    "acoustic_pulse_initial",
    "gaussian_pulse_exact",
    "plane_wave_exact",
    "standing_wave_exact",
    "solve_acoustic_1d",
]

_P, _U = 0, 1


class AcousticMedium1D:
    """Homogeneous acoustic medium: density ``rho`` and sound speed ``c``."""

    def __init__(self, rho: float = 1.0, c: float = 1.0):
        if rho <= 0.0:
            raise ValueError("rho must be positive")
        if c <= 0.0:
            raise ValueError("c must be positive")
        self.rho = float(rho)
        self.c = float(c)

    @property
    def bulk_modulus(self) -> float:
        """``K = rho c^2``."""
        return self.rho * self.c ** 2

    @property
    def impedance(self) -> float:
        """Acoustic impedance ``Z = rho c``."""
        return self.rho * self.c


def acoustic_flux(q: torch.Tensor, medium: AcousticMedium1D) -> torch.Tensor:
    """Physical flux: ``F(q) = (K u, p/rho)``."""
    out = torch.zeros_like(q)
    out[..., _P] = medium.bulk_modulus * q[..., _U]
    out[..., _U] = q[..., _P] / medium.rho
    return out


def acoustic_riemann_flux(left: torch.Tensor, right: torch.Tensor,
                          medium: AcousticMedium1D) -> torch.Tensor:
    """Exact Godunov flux ``F*`` between ``left`` (``-x``) and ``right`` (``+x``)."""
    z = medium.impedance
    p_star = 0.5 * (left[..., _P] + right[..., _P]) \
        + 0.5 * z * (left[..., _U] - right[..., _U])
    u_star = 0.5 * (left[..., _U] + right[..., _U]) \
        + 0.5 * (left[..., _P] - right[..., _P]) / z
    out = torch.zeros_like(left)
    out[..., _P] = medium.bulk_modulus * u_star
    out[..., _U] = p_star / medium.rho
    return out


# ---------------------------------------------------------------------------
# exact solutions
# ---------------------------------------------------------------------------
def plane_wave_exact(x: torch.Tensor, t: float, *,
                     amplitude: float = 1.0, wave_number: float = 2.0 * math.pi,
                     direction: float = 1.0,
                     medium: Optional[AcousticMedium1D] = None) -> torch.Tensor:
    """Travelling plane wave ``p = A cos(k(x - d*ct))``, ``u = (A/Z) cos(k(x - d*ct))``.

    ``direction=+1``: right-going; ``direction=-1``: left-going.
    """
    if medium is None:
        medium = AcousticMedium1D()
    c = medium.c
    k = wave_number
    phase = k * (x - direction * c * t)
    cos_phase = torch.cos(phase)
    p = amplitude * cos_phase
    u = (amplitude / medium.impedance) * cos_phase
    return torch.stack([p, u], dim=-1)


def standing_wave_exact(x: torch.Tensor, t: float, *,
                        amplitude: float = 1.0, wave_number: float = math.pi,
                        length: float = 1.0,
                        medium: Optional[AcousticMedium1D] = None) -> torch.Tensor:
    """Standing wave ``p = A cos(kx) cos(omega t)``, ``u = -(A/(Z k)) sin(kx) sin(omega t)``.

    Satisfies ``p=0`` at ``x=0`` and ``x=L`` (Dirichlet BCs).
    ``k = n*pi/L``, ``omega = c*k``.
    """
    if medium is None:
        medium = AcousticMedium1D()
    c = medium.c
    k = wave_number
    omega = c * k
    cos_kx = torch.cos(k * x)
    sin_kx = torch.sin(k * x)
    cos_omega_t = torch.cos(omega * t)
    sin_omega_t = torch.sin(omega * t)
    p = amplitude * cos_kx * cos_omega_t
    u = -(amplitude / (medium.impedance * k)) * sin_kx * sin_omega_t
    return torch.stack([p, u], dim=-1)


def gaussian_pulse_exact(x: torch.Tensor, t: float, *,
                         sigma: float = 0.05, amplitude: float = 1.0,
                         center: float = 0.5,
                         medium: Optional[AcousticMedium1D] = None) -> torch.Tensor:
    """d'Alembert solution of a Gaussian pulse: ``p = A/2 [f(x-ct) + f(x+ct)]``.

    ``f(s) = exp(-s^2/sigma^2)``.  The initial condition is ``p(x,0) = A exp(-(x-center)^2/sigma^2)``,
    ``u(x,0) = 0``.
    """
    if medium is None:
        medium = AcousticMedium1D()
    c = medium.c
    f_minus = amplitude * torch.exp(-((x - c * t - center) ** 2) / sigma ** 2)
    f_plus = amplitude * torch.exp(-((x + c * t - center) ** 2) / sigma ** 2)
    p = 0.5 * (f_minus + f_plus)
    u = (f_minus - f_plus) / (2.0 * medium.rho * c)
    return torch.stack([p, u], dim=-1)


def acoustic_pulse_initial(x: torch.Tensor, *, sigma: float = 0.05,
                           amplitude: float = 1.0, center: float = 0.5) -> torch.Tensor:
    """Initial condition: Gaussian pressure pulse, fluid at rest."""
    p = amplitude * torch.exp(-((x - center) ** 2) / sigma ** 2)
    u = torch.zeros_like(p)
    return torch.stack([p, u], dim=-1)


# ---------------------------------------------------------------------------
# energy
# ---------------------------------------------------------------------------
def acoustic_energy_1d(coeff: torch.Tensor, ops, medium: AcousticMedium1D,
                       h: float) -> float:
    """Discrete acoustic energy ``E = sum_cells int (p^2/(2K) + rho*u^2/2) dx``."""
    phi = ops["phi"]
    w = ops["weights"]
    # Convert modal to quadrature: coeff (ncells, p+1, 2) -> fields (ncells, nq, 2)
    fields_p = coeff[:, :, _P] @ phi.T  # (ncells, nq)
    fields_u = coeff[:, :, _U] @ phi.T  # (ncells, nq)
    fields = torch.stack([fields_p, fields_u], dim=-1)  # (ncells, nq, 2)
    p = fields[..., _P]
    u = fields[..., _U]
    K = medium.bulk_modulus
    rho = medium.rho
    # Energy per cell: h/2 * sum_q w_q * (p^2/(2K) + rho*u^2/2)
    energy_density = p ** 2 / (2.0 * K) + rho * u ** 2 / 2.0
    cell_energy = (h / 2.0) * torch.sum(w[None, :, None] * energy_density, dim=1)
    return float(torch.sum(cell_energy).item())


# ---------------------------------------------------------------------------
# RHS - using the same pattern as advection_1d but for the acoustic system
# ---------------------------------------------------------------------------
def _acoustic_rhs_1d(coeff: torch.Tensor, h: float, medium: AcousticMedium1D,
                     volume: torch.Tensor, phi_l: torch.Tensor,
                     phi_r: torch.Tensor,
                     bc_left: str, bc_right: str) -> torch.Tensor:
    """Semi-discrete RHS for 1-D acoustic system.

    coeff shape: (ncells, degree+1, 2) where last dim is (p, u).
    volume shape: (degree+1, degree+1), where volume[i, j] = sum_q w_q * phi[q, j] * dphi[q, i].
    """
    ncells, k, _ = coeff.shape
    K = medium.bulk_modulus
    rho = medium.rho
    Z = medium.impedance

    # Face values: coeff[i, :, m] @ phi_r gives the value of mode m at right face of cell i
    p_right = coeff[:, :, _P] @ phi_r  # (ncells,)
    u_right = coeff[:, :, _U] @ phi_r  # (ncells,)
    p_left = coeff[:, :, _P] @ phi_l  # (ncells,)
    u_left = coeff[:, :, _U] @ phi_l  # (ncells,)

    # Upwind fluxes using characteristic decomposition
    # Right face (normal +e_x): left = cell i, right = cell i+1
    p_R = torch.roll(p_right, shifts=-1, dims=0)
    u_R = torch.roll(u_right, shifts=-1, dims=0)

    # F*_p = 0.5*K*(u_L + u_R) + 0.5*Z*(u_R - u_L)
    # F*_u = 0.5*(p_L + p_R)/rho + 0.5*(p_R - p_L)/Z
    F_p_star_right = 0.5 * K * (u_right + u_R) + 0.5 * Z * (u_R - u_right)
    F_u_star_right = 0.5 * (p_right + p_R) / rho + 0.5 * (p_R - p_right) / Z

    # Left face (normal -e_x): left = cell i-1, right = cell i
    p_L = torch.roll(p_left, shifts=1, dims=0)
    u_L = torch.roll(u_left, shifts=1, dims=0)

    F_p_star_left = 0.5 * K * (u_L + u_left) + 0.5 * Z * (u_left - u_L)
    F_u_star_left = 0.5 * (p_L + p_left) / rho + 0.5 * (p_left - p_L) / Z

    # Volume term + face corrections
    # Following advection_1d pattern: u @ volume[k, :] = sum_j u_j * volume[k, j]
    rhs = torch.zeros_like(coeff)
    for j in range(k):
        # Volume terms: (2j+1)/h * (coeff @ volume[j, :])
        # coeff[:, :, _U] @ volume[j, :] = sum_k coeff[k, _U] * volume[j, k]
        rhs[:, j, _P] = ((2 * j + 1) / h) * (coeff[:, :, _U] @ volume[j, :])
        rhs[:, j, _U] = ((2 * j + 1) / h) * (coeff[:, :, _P] @ volume[j, :])

        # Face corrections: -(F*_right * phi_r[j] - F*_left * phi_l[j])
        rhs[:, j, _P] -= ((2 * j + 1) / h) * (F_p_star_right * phi_r[j] - F_p_star_left * phi_l[j])
        rhs[:, j, _U] -= ((2 * j + 1) / h) * (F_u_star_right * phi_r[j] - F_u_star_left * phi_l[j])

    # Boundary conditions
    if bc_left == "dirichlet":
        # p=0 at left boundary
        for j in range(k):
            rhs[:, j, _P] -= ((2 * j + 1) / h) * K * u_left * phi_l[j]
            rhs[:, j, _U] -= ((2 * j + 1) / h) * (-p_left / rho) * phi_l[j]

    if bc_right == "dirichlet":
        # p=0 at right boundary
        for j in range(k):
            rhs[:, j, _P] -= ((2 * j + 1) / h) * (-K * u_right) * phi_r[j]
            rhs[:, j, _U] -= ((2 * j + 1) / h) * (-p_right / rho) * phi_r[j]

    return rhs


# ---------------------------------------------------------------------------
# solver
# ---------------------------------------------------------------------------
class Acoustic1DResult:
    """Container for a 1-D acoustic DG run."""

    def __init__(self, centers, coeff, ops, medium, geometry, time_info,
                 bc_left, bc_right, cfl, snapshots):
        self.centers = centers
        self.coeff = coeff  # (ncells, p+1, 2)
        self.ops = ops
        self.medium = medium
        self.ncells = geometry["ncells"]
        self.h = geometry["h"]
        self.dt, self.n_steps = time_info
        self.times = sorted(snapshots)
        self.snapshots = snapshots
        self.bc_left = bc_left
        self.bc_right = bc_right
        self.cfl = cfl
        self.degree = ops["degree"]

    def fields(self, coeff=None) -> torch.Tensor:
        """State at quadrature points, shape ``(ncells, nq, 2)``."""
        c = self.coeff if coeff is None else coeff
        phi = self.ops["phi"]
        fields_p = c[:, :, _P] @ phi.T  # (ncells, nq)
        fields_u = c[:, :, _U] @ phi.T  # (ncells, nq)
        return torch.stack([fields_p, fields_u], dim=-1)  # (ncells, nq, 2)

    def pressure(self, coeff=None) -> torch.Tensor:
        return self.fields(coeff)[..., _P]

    def velocity(self, coeff=None) -> torch.Tensor:
        return self.fields(coeff)[..., _U]

    def energy(self) -> float:
        return acoustic_energy_1d(self.coeff, self.ops, self.medium, self.h)

    def relative_l2_error(self, exact: torch.Tensor) -> float:
        """Relative L2 error at quadrature points."""
        fields = self.fields()
        exact = exact.to(dtype=fields.dtype, device=fields.device)
        phi = self.ops["phi"]
        w = self.ops["weights"]
        uh = fields
        # uh shape: (ncells, nq, 2), exact shape: (ncells, 2)
        # Expand exact to (ncells, nq, 2) for comparison
        exact_expanded = exact[:, None, :]  # (ncells, 1, 2) -> broadcast to (ncells, nq, 2)
        # w needs shape (1, nq, 1) for correct broadcasting
        err2 = (self.h / 2.0) * torch.sum(w[None, :, None] * (uh - exact_expanded) ** 2, dim=1)
        ref2 = (self.h / 2.0) * torch.sum(w[None, :, None] * exact_expanded ** 2, dim=1)
        return float(torch.sqrt(torch.sum(err2)) / (torch.sqrt(torch.sum(ref2)) + 1e-30))


def solve_acoustic_1d(ncells: int = 40, degree: int = 1,
                      final_time: float = 0.5, length: float = 1.0,
                      medium: Optional[AcousticMedium1D] = None,
                      cfl: float = 0.08,
                      bc_left: str = "periodic", bc_right: str = "periodic",
                      initial: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
                      snapshot_times: Sequence[float] = (),
                      dtype: torch.dtype = torch.float64,
                      device: str = "cpu") -> Acoustic1DResult:
    """Solve 1-D linear acoustic system with DG + SSP-RK3.

    Domain: ``[0, length]``.  ``initial(x)`` returns ``(p, u)`` at ``x``.
    """
    if medium is None:
        medium = AcousticMedium1D()
    if bc_left not in ("periodic", "dirichlet"):
        raise ValueError(f"bc_left must be periodic or dirichlet, got {bc_left!r}")
    if bc_right not in ("periodic", "dirichlet"):
        raise ValueError(f"bc_right must be periodic or dirichlet, got {bc_right!r}")

    dev = torch.device(device)
    h = length / ncells
    centers = (torch.arange(ncells, device=dev, dtype=dtype) + 0.5) * h

    xq, wq, phi, volume, phi_l, phi_r = _operators(degree, dev, dtype)

    # L2 projection of initial condition
    x_phys = centers[:, None] + 0.5 * h * xq[None, :]
    if initial is None:
        u0 = acoustic_pulse_initial(x_phys, sigma=0.05, amplitude=1.0, center=length / 2)
    else:
        u0 = initial(x_phys)
    # coeff shape: (ncells, degree+1, 2)
    coeff = torch.empty((ncells, degree + 1, 2), device=dev, dtype=dtype)
    for m in range(2):  # p, u
        for k in range(degree + 1):
            coeff[:, k, m] = (2 * k + 1) * 0.5 * torch.sum(
                wq[None, :] * u0[..., m] * phi[:, k][None, :], dim=1
            )

    dt_nominal = cfl * h / ((2 * degree + 1) * medium.c)
    n_steps = max(1, int(math.ceil(final_time / dt_nominal)))
    dt = final_time / n_steps

    wanted = sorted({float(t) for t in snapshot_times} | {float(final_time)})
    snapshots = {}
    t = 0.0
    idx = 0
    if wanted and wanted[0] <= 1e-15:
        snapshots[wanted[0]] = coeff.clone()
        idx = 1

    for step in range(n_steps):
        def rhs(c):
            return _acoustic_rhs_1d(c, h, medium, volume, phi_l, phi_r,
                                    bc_left, bc_right)

        # SSP-RK3
        u1 = coeff + dt * rhs(coeff)
        u2 = 0.75 * coeff + 0.25 * (u1 + dt * rhs(u1))
        coeff = coeff / 3.0 + (2.0 / 3.0) * (u2 + dt * rhs(u2))
        t = (step + 1) * dt
        while idx < len(wanted) and t >= wanted[idx] - 1e-12:
            snapshots[wanted[idx]] = coeff.clone()
            idx += 1

    geometry = {"ncells": ncells, "h": h, "length": length}
    return Acoustic1DResult(centers, coeff, {"phi": phi, "weights": wq,
                                              "degree": degree}, medium,
                            geometry, (dt, n_steps), bc_left, bc_right, cfl,
                            snapshots)
