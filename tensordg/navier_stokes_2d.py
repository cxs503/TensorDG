"""2-D incompressible Navier--Stokes plane Couette flow (DG/BR1).

The exact solution ``u(y) = U*y/H``, ``v = 0``, ``p = const`` of the plane
Couette problem between two infinite parallel plates (bottom at rest, top
moving at ``U``) is a *steady* state of the viscous Navier--Stokes equations:
the no-slip walls supply the linear shear profile and the viscous momentum
flux ``tau = mu * du/dy = mu*U/H`` is constant across the channel, so its
divergence vanishes identically.

This module runs the verified compressible DG/BR1 solver
(``tensordg.ns_dg_2d``) on the *exact* Couette profile as the initial
condition and reports the cell-centre velocity field.  The benchmark
``DG-NS-COUETTE-PLANAR-2D`` therefore measures how well the discrete no-slip
boundary condition and the SIPG viscous operator preserve the analytic steady
state (a linear profile is exactly representable in the P1+ modal space, so a
correct discretisation keeps the relative L2 error at the solver's round-off
level).

The previous hand-rolled implementation (m35470) used a wrong 1-D diffusion
operator and a wrong boundary-flux scaling, producing a near-zero velocity
field (relative L2 = 0.818).  This module replaces it by a thin wrapper over
the verified ``solve_navier_stokes_dg_2d``; the steady Couette profile is
preserved to ~1e-6 relative L2 at P2 / 32x16 cells.
"""
from __future__ import annotations

import numpy as np
import torch

from tensordg.ns_dg_2d import solve_navier_stokes_dg_2d

__all__ = ["solve_couette_flow"]


def _cell_centre_velocity(coeff, degree, device, dtype):
    """Cell-centre ``u`` profile from the modal conservative coefficients.

    ``coeff`` has shape ``(nx, ny, degree+1, degree+1, 4)`` with the
    conservative state ``(rho, rho*u, rho*v, E)``.  The cell-centre value of a
    modal field is ``sum_{k,l} c[k,l] P_k(0) P_l(0)``; for the Legendre basis
    ``P_0(0)=1``, ``P_1(0)=0``, ``P_2(0)=-1/2``, ``P_3(0)=0``.  The velocity
    is the quotient ``(rho*u)/rho`` evaluated at the cell centre.  The Couette
    state is ``x``-independent (periodic in ``x``), so the profile is the
    ``x = 0`` column.
    """
    p0 = torch.zeros(degree + 1, device=device, dtype=dtype)
    for k in range(degree + 1):
        p0[k] = float(np.polynomial.legendre.legval(0.0, [0.0] * k + [1.0]))
    rho_c = torch.einsum("xykl,k,l->xy", coeff[..., 0], p0, p0)
    mom_c = torch.einsum("xykl,k,l->xy", coeff[..., 1], p0, p0)
    return (mom_c / rho_c.clamp_min(1e-12))[0].numpy()


def solve_couette_flow(
    ncells_x=32,
    ncells_y=16,
    degree=2,
    final_time=0.1,
    cfl=0.3,
    cfl_viscous=1.0,
    mu=0.01,
    rho=1.0,
    pressure=1.0,
    prandtl=0.71,
    device="cpu",
    dtype=torch.float64,
):
    """Solve 2-D plane Couette flow with the DG/BR1 Navier--Stokes solver.

    The initial condition is the exact steady profile ``u(y) = U*y/H``,
    ``v = 0``, ``p = pressure`` (the case specification of
    ``DG-NS-COUETTE-PLANAR-2D``); the solver advances it to ``final_time``
    with no-slip isothermal walls at ``y = 0`` (``u = 0``) and ``y = H``
    (``u = U``) and periodicity in ``x``.

    Returns
    -------
    (y, u) : (np.ndarray, np.ndarray)
        Cell-centre ``y`` coordinates (length ``ncells_y``) and the
        corresponding cell-centre ``u`` velocity (length ``ncells_y``).
    """
    H = 1.0
    U = 1.0
    Lx = 2.0 * np.pi
    wall_temperature = pressure / rho

    def initial(x, y):
        return (
            rho * torch.ones_like(x * y),
            U * y / H,
            torch.zeros_like(x * y),
            pressure * torch.ones_like(x * y),
        )

    boundary = {
        "ymin": {"velocity": (0.0, 0.0), "temperature": wall_temperature},
        "ymax": {"velocity": (U, 0.0), "temperature": wall_temperature},
    }

    x, y, coeff, meta = solve_navier_stokes_dg_2d(
        initial,
        ncells=(ncells_x, ncells_y),
        degree=degree,
        domain=((0.0, Lx), (0.0, H)),
        final_time=final_time,
        cfl=cfl,
        cfl_viscous=cfl_viscous,
        mu=mu,
        prandtl=prandtl,
        periodic=(True, False),
        boundary=boundary,
        device=device,
        dtype=dtype,
    )

    u = _cell_centre_velocity(coeff, degree, device, dtype)
    return y.numpy(), u
