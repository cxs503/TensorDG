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
                          medium_left: AcousticMedium1D,
                          medium_right: Optional[AcousticMedium1D] = None) -> torch.Tensor:
    """Exact Godunov flux ``F*`` between ``left`` (``-x``) and ``right`` (``+x``).

    Supports two (possibly different) media.  The Riemann problem is solved in
    the conservative variables ``(p, m = rho u)`` where the flux
    ``F = (c^2 m, p)`` is single-valued across the interface (for continuous
    sound speed)::

        p* = (pL + pR + c (mL - mR)) / 2
        m* = (mL + mR + (pL - pR) / c) / 2

    which reduces to the classical homogeneous formula

        p* = (pL + pR)/2 + Z (uL - uR)/2 ,   u* = (uL + uR)/2 + (pL - pR)/(2 Z)

    when both media coincide.  The returned flux is ``(c^2 m*, p*/rho_L)``;
    the momentum flux ``c^2 m*`` is identical on both sides when ``c`` is
    continuous.
    """
    if medium_right is None:
        medium_right = medium_left
    if not math.isclose(medium_left.c, medium_right.c, rel_tol=1e-12,
                        abs_tol=1e-14):
        raise NotImplementedError(
            "acoustic_riemann_flux: differing sound speeds across the face "
            "are not supported (use equal c, different rho)")
    c = 0.5 * (medium_left.c + medium_right.c)
    m_l = medium_left.rho * left[..., _U]
    m_r = medium_right.rho * right[..., _U]
    p_star = 0.5 * (left[..., _P] + right[..., _P] + c * (m_l - m_r))
    m_star = 0.5 * (m_l + m_r + (left[..., _P] - right[..., _P]) / c)
    out = torch.zeros_like(left)
    out[..., _P] = c ** 2 * m_star
    out[..., _U] = p_star / medium_left.rho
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
def acoustic_energy_1d(coeff: torch.Tensor, ops, medium,
                       h: float) -> float:
    """Discrete acoustic energy ``E = sum_cells int (p^2/(2K) + rho*u^2/2) dx``.

    ``medium`` may be a single :class:`AcousticMedium1D` or a per-cell
    sequence of them (piecewise media).
    """
    phi = ops["phi"]
    w = ops["weights"]
    # Convert modal to quadrature: coeff (ncells, p+1, 2) -> fields (ncells, nq, 2)
    fields_p = coeff[:, :, _P] @ phi.T  # (ncells, nq)
    fields_u = coeff[:, :, _U] @ phi.T  # (ncells, nq)
    p = fields_p
    u = fields_u
    if isinstance(medium, AcousticMedium1D):
        K = torch.full((coeff.shape[0],), medium.bulk_modulus,
                       dtype=coeff.dtype, device=coeff.device)
        rho = torch.full((coeff.shape[0],), medium.rho,
                         dtype=coeff.dtype, device=coeff.device)
    else:
        K = torch.tensor([m.bulk_modulus for m in medium],
                         dtype=coeff.dtype, device=coeff.device)
        rho = torch.tensor([m.rho for m in medium],
                           dtype=coeff.dtype, device=coeff.device)
    # Energy per cell: h/2 * sum_q w_q * (p^2/(2K) + rho*u^2/2)
    energy_density = p ** 2 / (2.0 * K[:, None]) + rho[:, None] * u ** 2 / 2.0
    cell_energy = (h / 2.0) * torch.sum(w[None, :, None] * energy_density, dim=1)
    return float(torch.sum(cell_energy).item())


# ---------------------------------------------------------------------------
# RHS - using the same pattern as advection_1d but for the acoustic system
# ---------------------------------------------------------------------------
def _acoustic_rhs_1d(coeff: torch.Tensor, h: float,
                     K: torch.Tensor, rho: torch.Tensor, Z: torch.Tensor,
                     c: torch.Tensor,
                     volume: torch.Tensor, phi_l: torch.Tensor,
                     phi_r: torch.Tensor,
                     bc_left: str, bc_right: str) -> torch.Tensor:
    """Semi-discrete RHS for the 1-D acoustic system with piecewise media.

    coeff shape: ``(ncells, degree+1, 2)`` where last dim is ``(p, u)``.
    ``K, rho, Z, c`` are per-cell tensors of shape ``(ncells,)``.

    The volume term follows the :mod:`tensordg.advection_1d` convention
    ``volume[i, j] = int P_j dP_i/dxi dxi`` so that the modal volume
    contribution of mode ``j`` is ``F @ volume[j, :]``.  Face fluxes are the
    exact two-medium Riemann fluxes solved in the conservative variables
    ``(p, m = rho u)`` (single-valued across the interface for continuous
    sound speed).
    """
    ncells, k, _ = coeff.shape

    # Face values: coeff[i, :, m] @ phi_r gives the value of mode m at the
    # right face of cell i.
    p_right = coeff[:, :, _P] @ phi_r  # (ncells,)
    u_right = coeff[:, :, _U] @ phi_r  # (ncells,)
    p_left = coeff[:, :, _P] @ phi_l  # (ncells,)
    u_left = coeff[:, :, _U] @ phi_l  # (ncells,)

    # --- Right face of cell i (normal +e_x): left = right trace of cell i,
    # right = left trace of cell i+1.
    p_R = torch.roll(p_left, shifts=-1, dims=0)
    u_R = torch.roll(u_left, shifts=-1, dims=0)
    rho_R = torch.roll(rho, shifts=-1, dims=0)
    c_R = torch.roll(c, shifts=-1, dims=0)

    # Two-medium Riemann solve in (p, m) variables, m = rho u.
    m_l = rho * u_right
    m_r = rho_R * u_R
    c_f = 0.5 * (c + c_R)
    p_star_r = 0.5 * (p_right + p_R + c_f * (m_l - m_r))
    m_star_r = 0.5 * (m_l + m_r + (p_right - p_R) / c_f)
    F_p_r = c_f ** 2 * m_star_r
    F_u_r = p_star_r / rho

    # --- Left face of cell i (normal -e_x): left = right trace of cell i-1,
    # right = left trace of cell i.
    p_L = torch.roll(p_right, shifts=1, dims=0)
    u_L = torch.roll(u_right, shifts=1, dims=0)
    rho_L = torch.roll(rho, shifts=1, dims=0)
    c_L = torch.roll(c, shifts=1, dims=0)

    m_l2 = rho_L * u_L
    m_r2 = rho * u_left
    c_f2 = 0.5 * (c_L + c)
    p_star_l = 0.5 * (p_L + p_left + c_f2 * (m_l2 - m_r2))
    m_star_l = 0.5 * (m_l2 + m_r2 + (p_L - p_left) / c_f2)
    F_p_l = c_f2 ** 2 * m_star_l
    F_u_l = p_star_l / rho_L

    # --- Volume term + face corrections (advection_1d pattern) ---
    rhs = torch.zeros_like(coeff)
    for j in range(k):
        a = (2 * j + 1) / h
        rhs[:, j, _P] = a * (K * (coeff[:, :, _U] @ volume[j, :])
                             - F_p_r * phi_r[j] + F_p_l * phi_l[j])
        rhs[:, j, _U] = a * ((1.0 / rho) * (coeff[:, :, _P] @ volume[j, :])
                             - F_u_r * phi_r[j] + F_u_l * phi_l[j])

    # --- Boundary conditions (only the boundary cells) ---
    if bc_left == "dirichlet":
        # p = 0 at x = 0 (pressure release).  Ghost state (p=0, u=u_G) with
        # u_G = (Z u - p)/Z gives the exact interface state p* = 0,
        # u* = (Z u - p)/Z  =>  F* = (K u*, 0).
        u_star_b = (Z[0] * u_left[0] - p_left[0]) / Z[0]
        F_p_b = K[0] * u_star_b
        F_u_b = coeff.new_zeros(())
        for j in range(k):
            a = (2 * j + 1) / h
            rhs[0, j, _P] += a * (F_p_b - F_p_l[0]) * phi_l[j]
            rhs[0, j, _U] += a * (F_u_b - F_u_l[0]) * phi_l[j]

    if bc_right == "dirichlet":
        # p = 0 at x = L (pressure release).  Ghost state (p=0, u=u_G) with
        # u_G = (p + Z u)/Z gives the exact interface state p* = 0,
        # u* = (p + Z u)/Z  =>  F* = (K u*, 0).
        u_star_b = (p_right[-1] + Z[-1] * u_right[-1]) / Z[-1]
        F_p_b = K[-1] * u_star_b
        F_u_b = coeff.new_zeros(())
        for j in range(k):
            a = (2 * j + 1) / h
            rhs[-1, j, _P] += a * (F_p_b - F_p_r[-1]) * phi_r[j]
            rhs[-1, j, _U] += a * (F_u_b - F_u_r[-1]) * phi_r[j]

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
                      medium=None,
                      cfl: float = 0.08,
                      bc_left: str = "periodic", bc_right: str = "periodic",
                      initial: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
                      snapshot_times: Sequence[float] = (),
                      dtype: torch.dtype = torch.float64,
                      device: str = "cpu") -> Acoustic1DResult:
    """Solve 1-D linear acoustic system with DG + SSP-RK3.

    Domain: ``[0, length]``.  ``initial(x)`` returns ``(p, u)`` at ``x``.

    ``medium`` may be a single :class:`AcousticMedium1D` (homogeneous) or a
    sequence of ``ncells`` of them (piecewise media, e.g. an impedance
    interface).  Across an interface the sound speed ``c`` must be
    continuous; the density (hence impedance) may jump.
    """
    if medium is None:
        medium = AcousticMedium1D()
    if isinstance(medium, AcousticMedium1D):
        media = [medium] * ncells
    else:
        media = list(medium)
        if len(media) != ncells:
            raise ValueError(
                f"piecewise medium must have one entry per cell "
                f"({len(media)} given, {ncells} cells)")
    if bc_left not in ("periodic", "dirichlet"):
        raise ValueError(f"bc_left must be periodic or dirichlet, got {bc_left!r}")
    if bc_right not in ("periodic", "dirichlet"):
        raise ValueError(f"bc_right must be periodic or dirichlet, got {bc_right!r}")

    dev = torch.device(device)
    h = length / ncells
    centers = (torch.arange(ncells, device=dev, dtype=dtype) + 0.5) * h

    xq, wq, phi, volume, phi_l, phi_r = _operators(degree, dev, dtype)

    # Per-cell medium properties.
    K = torch.tensor([m.bulk_modulus for m in media], device=dev, dtype=dtype)
    rho = torch.tensor([m.rho for m in media], device=dev, dtype=dtype)
    Z = torch.tensor([m.impedance for m in media], device=dev, dtype=dtype)
    c = torch.tensor([m.c for m in media], device=dev, dtype=dtype)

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

    c_max = float(c.max().item())
    dt_nominal = cfl * h / ((2 * degree + 1) * c_max)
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
        def rhs(cc):
            return _acoustic_rhs_1d(cc, h, K, rho, Z, c, volume, phi_l, phi_r,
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
                                              "degree": degree}, media,
                            geometry, (dt, n_steps), bc_left, bc_right, cfl,
                            snapshots)
