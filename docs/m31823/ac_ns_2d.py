"""Artificial-compressibility incompressible Navier--Stokes on a 2-D DG mesh.

The artificial-compressibility (AC) method (Chorin 1967) replaces the
incompressibility constraint ``div(u) = 0`` with the pseudo-time pressure
evolution

    dp/dtau + beta * div(u) = 0,

so the incompressible Navier--Stokes system becomes hyperbolic with
pseudo-sound speed ``c = sqrt(|u|^2 + beta)``.  For *steady-state* problems
(the lid-driven cavity) the pseudo-time is a pure iteration parameter: the
steady state satisfies the incompressible NS equations exactly, and the
acoustic CFL limit of the low-Mach compressible solver (``dt ~ h/c_physical``
with ``c_physical ~ 10`` at Ma=0.1) is replaced by the convective limit
(``dt ~ h/c_pseudo`` with ``c_pseudo ~ O(1)``), which is ~2 orders of
magnitude cheaper at the same resolution.

The spatial discretisation reuses the TensorDG modal-basis infrastructure
(``legendre_operators``, ``_face_weights``, ``_traces``): the inviscid flux is
the Rusanov (local Lax--Friedrichs) flux of the AC system and the viscous flux
is the BR1/SIPG gradient of ``u`` and ``v`` (the Laplacian form,
``mu = 1/Re``).  Time stepping is SSP-RK3.

State (conservative): ``U = [p, u, v]``, 3 components per cell per mode.
"""
from __future__ import annotations

import numpy as np
import torch

from tensordg.euler_dg_2d import (
    _traces,
    legendre_operators,
)
from tensordg.ns_dg_2d import (
    _face_weights,
    _merge,
    _replace_last,
    _take_last,
)

__all__ = [
    "solve_ac_navier_stokes_2d",
    "ac_couette_exact",
    "ac_physical_flux",
    "ac_rusanov",
]


def ac_physical_flux(state: torch.Tensor, axis: int, beta: float) -> torch.Tensor:
    """AC inviscid flux: ``F_x = [beta u, u^2+p, uv]``, ``F_y = [beta v, uv, v^2+p]``."""
    p = state[..., 0]
    u = state[..., 1]
    v = state[..., 2]
    if axis == 0:
        return torch.stack((beta * u, u * u + p, u * v), dim=-1)
    return torch.stack((beta * v, u * v, v * v + p), dim=-1)


def ac_rusanov(ul: torch.Tensor, ur: torch.Tensor, axis: int,
               beta: float) -> torch.Tensor:
    """Rusanov (local Lax--Friedrichs) flux of the AC system.

    The pseudo-sound speed is ``c = sqrt(u^2 + v^2 + beta)``; the normal wave
    speed is ``|u_n| + c`` (``u_n`` = ``u`` for x-faces, ``v`` for y-faces).
    """
    normal = 1 if axis == 0 else 2
    u_l = ul[..., 1]
    v_l = ul[..., 2]
    u_r = ur[..., 1]
    v_r = ur[..., 2]
    c_l = torch.sqrt((u_l * u_l + v_l * v_l + beta).clamp_min(1e-12))
    c_r = torch.sqrt((u_r * u_r + v_r * v_r + beta).clamp_min(1e-12))
    speed_l = ul[..., normal].abs() + c_l
    speed_r = ur[..., normal].abs() + c_r
    alpha = torch.maximum(speed_l, speed_r)
    flux_l = ac_physical_flux(ul, axis, beta)
    flux_r = ac_physical_flux(ur, axis, beta)
    return 0.5 * (flux_l + flux_r) - 0.5 * alpha[..., None] * (ur - ul)


def _ac_viscous_flux(face, axis: int, mu: float) -> torch.Tensor:
    """AC viscous flux (Laplacian form): ``[0, mu du/dn, mu dv/dn]``."""
    if axis == 0:
        return torch.stack(
            (torch.zeros_like(face["u"]), mu * face["u_x"], mu * face["v_x"]),
            dim=-1,
        )
    return torch.stack(
        (torch.zeros_like(face["u"]), mu * face["u_y"], mu * face["v_y"]),
        dim=-1,
    )


def _ac_face_primitives(coeff, basis, derivative, signs, axis, side):
    """``p, u, v`` and their normal/tangential derivatives on one face.

    ``side="right"`` evaluates at ``xi = +1``, ``side="left"`` at ``xi = -1``.
    Derivatives are per unit reference coordinate; the caller rescales them.
    """
    degree = int(coeff.shape[2] - 1)
    plus, minus, derivative_plus, derivative_minus = _face_weights(
        degree, signs, coeff.device, coeff.dtype
    )
    if side == "right":
        value_k, deriv_k = plus, derivative_plus
    else:
        value_k, deriv_k = minus, derivative_minus
    if axis == 0:
        state = torch.einsum("xyklv,k,bl->xybv", coeff, value_k, basis)
        d_normal = torch.einsum("xyklv,k,bl->xybv", coeff, deriv_k, basis)
        d_tangential = torch.einsum("xyklv,k,bl->xybv", coeff, value_k, derivative)
    else:
        state = torch.einsum("xyklv,ak,l->xyav", coeff, basis, value_k)
        d_normal = torch.einsum("xyklv,ak,l->xyav", coeff, basis, deriv_k)
        d_tangential = torch.einsum("xyklv,ak,l->xyav", coeff, derivative, value_k)
    return {
        "state": state,
        "p": state[..., 0],
        "u": state[..., 1],
        "v": state[..., 2],
        "u_n": d_normal[..., 1],
        "v_n": d_normal[..., 2],
        "u_t": d_tangential[..., 1],
        "v_t": d_tangential[..., 2],
    }


def _ac_viscous_volume(coeff, basis, derivative, weights, dx, dy, mu):
    """Volume divergence of the AC viscous flux (BR1 local gradients)."""
    state = torch.einsum("xyklv,ak,bl->xyabv", coeff, basis, basis)
    d_xi = torch.einsum("xyklv,ak,bl->xyabv", coeff, derivative, basis)
    d_eta = torch.einsum("xyklv,ak,bl->xyabv", coeff, basis, derivative)
    scale_x = 2.0 / dx
    scale_y = 2.0 / dy
    face_x = {
        "u": state[..., 1], "v": state[..., 2],
        "u_x": d_xi[..., 1] * scale_x, "v_x": d_xi[..., 2] * scale_x,
        "u_y": d_eta[..., 1] * scale_y, "v_y": d_eta[..., 2] * scale_y,
    }
    face_y = {
        "u": state[..., 1], "v": state[..., 2],
        "u_y": d_eta[..., 1] * scale_y, "v_y": d_eta[..., 2] * scale_y,
        "u_x": d_xi[..., 1] * scale_x, "v_x": d_xi[..., 2] * scale_x,
    }
    flux_x = _ac_viscous_flux(face_x, 0, mu)
    flux_y = _ac_viscous_flux(face_y, 1, mu)
    volume_x = torch.einsum(
        "xyabv,a,b,ak,bl->xyklv", flux_x, weights, weights, derivative, basis
    )
    volume_y = torch.einsum(
        "xyabv,a,b,ak,bl->xyklv", flux_y, weights, weights, basis, derivative
    )
    return volume_x, volume_y


def _ac_boundary_flux(side, wall, axis, h, mu, beta, penalty, normal_scale,
                      tangential_scale, side_name="right", outward_sign=1.0):
    """Flux on an outermost face (AC system).

    ``wall is None`` gives an outflow face (physical flux, interior gradient).
    A wall dict gives the Dirichlet velocity (``wall["velocity"]``) with the
    pressure extrapolated from the interior; the inviscid flux is the Rusanov
    flux of the ghost state and the viscous flux is the BR1/SIPG penalty.
    """
    inner_u, inner_v = side["u"], side["v"]
    inner_p = side["p"]
    if wall is None:
        normal_u = side["u_n"] * normal_scale
        normal_v = side["v_n"] * normal_scale
        face_u, face_v = inner_u, inner_v
        face_p = inner_p
        inviscid = ac_physical_flux(side["state"], axis, beta)
    else:
        wall_velocity = wall.get("velocity", (0.0, 0.0))
        face_u = torch.as_tensor(
            wall_velocity[0], device=inner_u.device, dtype=inner_u.dtype
        ).expand_as(inner_u)
        face_v = torch.as_tensor(
            wall_velocity[1], device=inner_v.device, dtype=inner_v.dtype
        ).expand_as(inner_v)
        face_p = inner_p
        base_u = side["u_n"] * normal_scale
        base_v = side["v_n"] * normal_scale
        # m2782: the face flux is written with the normal along +axis, so the
        # penalty jump must flip at the low-side wall (outward_sign = -1).
        normal_u = base_u - outward_sign * (penalty / h) * (inner_u - face_u)
        normal_v = base_v - outward_sign * (penalty / h) * (inner_v - face_v)
        ghost = torch.stack((face_p, face_u, face_v), dim=-1)
        if side_name == "left":
            # _ac_rusanov is written with the normal along +axis and expects
            # the low-side state first (same convention as _hllc).
            inviscid = ac_rusanov(ghost, side["state"], axis, beta)
        else:
            inviscid = ac_rusanov(side["state"], ghost, axis, beta)
    tangential_u = side["u_t"] * tangential_scale
    tangential_v = side["v_t"] * tangential_scale
    face = {"u": face_u, "v": face_v}
    if axis == 0:
        face.update(u_x=normal_u, v_x=normal_v,
                    u_y=tangential_u, v_y=tangential_v)
    else:
        face.update(u_y=normal_u, v_y=normal_v,
                    u_x=tangential_u, v_x=tangential_v)
    # conservation form: dU/dt = -div(F_inv) + div(F_v), so the total flux
    # entering the strong-form divergence is F_inv - F_v.
    return inviscid - _ac_viscous_flux(face, axis, mu)


def _ac_axis_fluxes(coeff, basis, derivative, signs, weights, dx, dy, periodic,
                    wall_left, wall_right, mu, beta, penalty, axis):
    """Integrated (inviscid + viscous) face fluxes for one axis (AC system)."""
    h = dx if axis == 0 else dy
    other = dy if axis == 0 else dx
    normal_scale = 2.0 / h
    tangential_scale = 2.0 / other
    roll_dim = axis

    right = _ac_face_primitives(coeff, basis, derivative, signs, axis, "right")
    left = _ac_face_primitives(coeff, basis, derivative, signs, axis, "left")
    state_right, state_left = _traces(coeff, basis, signs, axis)

    outer = {key: torch.roll(value, shifts=-1, dims=roll_dim)
             for key, value in left.items()}
    outer_state = torch.roll(state_left, shifts=-1, dims=roll_dim)
    if not periodic:
        # outermost face: mirror the interior trace (outflow), as in euler_dg_2d
        for key in outer:
            outer[key] = _replace_last(outer[key], roll_dim,
                                       _take_last(right[key], roll_dim))
        outer_state = _replace_last(outer_state, roll_dim,
                                    _take_last(state_right, roll_dim))

    inviscid = ac_rusanov(state_right, outer_state, axis, beta)

    jump_u = right["u"] - outer["u"]
    jump_v = right["v"] - outer["v"]
    penalty_term = penalty / h
    normal_u = 0.5 * (right["u_n"] + outer["u_n"]) * normal_scale - penalty_term * jump_u
    normal_v = 0.5 * (right["v_n"] + outer["v_n"]) * normal_scale - penalty_term * jump_v
    tangential_u = 0.5 * (right["u_t"] + outer["u_t"]) * tangential_scale
    tangential_v = 0.5 * (right["v_t"] + outer["v_t"]) * tangential_scale
    face = {"u": 0.5 * (right["u"] + outer["u"]),
            "v": 0.5 * (right["v"] + outer["v"])}
    if axis == 0:
        face.update(u_x=normal_u, v_x=normal_v,
                    u_y=tangential_u, v_y=tangential_v)
    else:
        face.update(u_y=normal_u, v_y=normal_v,
                    u_x=tangential_u, v_x=tangential_v)
    interface = inviscid - _ac_viscous_flux(face, axis, mu)

    if not periodic:
        boundary = _ac_boundary_flux(
            right, wall_right, axis, h, mu, beta, penalty,
            normal_scale, tangential_scale, "right", 1.0,
        )
        interface = _merge(interface, boundary, roll_dim, -1)

    if axis == 0:
        flux_right = torch.einsum("xybv,b,bl->xylv", interface, weights, basis)
        flux_left = torch.roll(flux_right, shifts=1, dims=0)
    else:
        flux_right = torch.einsum("xyav,a,ak->xykv", interface, weights, basis)
        flux_left = torch.roll(flux_right, shifts=1, dims=1)

    if not periodic:
        left_boundary = _ac_boundary_flux(
            left, wall_left, axis, h, mu, beta, penalty,
            normal_scale, tangential_scale, "left", -1.0,
        )
        if axis == 0:
            flux_left[0] = torch.einsum("ybv,b,bl->ylv",
                                        left_boundary[0], weights, basis)
        else:
            flux_left[:, 0] = torch.einsum("xav,a,ak->xkv",
                                           left_boundary[:, 0], weights, basis)

    return flux_right, flux_left


def _ac_rhs(coeff, basis, derivative, weights, signs, dx, dy, periodic, boundary,
            mu, beta, penalty):
    """DG residual of the 2-D artificial-compressibility NS equations."""
    degree = coeff.shape[2] - 1
    modes = torch.arange(degree + 1, device=coeff.device, dtype=coeff.dtype)
    scale = torch.outer(2.0 * modes + 1.0, 2.0 * modes + 1.0)

    at_quad = torch.einsum("xyklv,ak,bl->xyabv", coeff, basis, basis)
    volume_x = torch.einsum(
        "xyabv,a,b,ak,bl->xyklv", ac_physical_flux(at_quad, 0, beta),
        weights, weights, derivative, basis,
    )
    volume_y = torch.einsum(
        "xyabv,a,b,ak,bl->xyklv", ac_physical_flux(at_quad, 1, beta),
        weights, weights, basis, derivative,
    )

    viscous_x, viscous_y = _ac_viscous_volume(
        coeff, basis, derivative, weights, dx, dy, mu
    )
    right_x, left_x = _ac_axis_fluxes(
        coeff, basis, derivative, signs, weights, dx, dy, periodic[0],
        boundary["xmin"], boundary["xmax"], mu, beta, penalty, 0,
    )
    right_y, left_y = _ac_axis_fluxes(
        coeff, basis, derivative, signs, weights, dx, dy, periodic[1],
        boundary["ymin"], boundary["ymax"], mu, beta, penalty, 1,
    )

    face_x = (
        right_x.unsqueeze(2)
        - left_x.unsqueeze(2) * signs.view(1, 1, -1, 1, 1)
        - volume_x
        + viscous_x
    )
    face_y = (
        right_y.unsqueeze(3)
        - left_y.unsqueeze(3) * signs.view(1, 1, 1, -1, 1)
        - volume_y
        + viscous_y
    )
    scale_x = (scale / (2.0 * dx)).view(1, 1, *scale.shape, 1)
    scale_y = (scale / (2.0 * dy)).view(1, 1, *scale.shape, 1)
    residual = -(scale_x * face_x) - (scale_y * face_y)
    return residual


def _ac_initial_coefficients(initial, x, y, dx, dy, nodes, weights, basis,
                             device, dtype):
    """L2 projection of ``initial(x, y) -> (p, u, v)`` onto the modal basis."""
    xq = x[:, None, None, None] + 0.5 * dx * nodes[None, None, :, None]
    yq = y[None, :, None, None] + 0.5 * dy * nodes[None, None, None, :]
    state = torch.stack(
        [torch.as_tensor(v, device=device, dtype=dtype) for v in initial(xq, yq)],
        dim=-1,
    )
    projected = torch.einsum(
        "xyabv,a,b,ak,bl->xyklv", state, weights, weights, basis, basis
    )
    degree = basis.shape[1] - 1
    modes = torch.arange(degree + 1, device=device, dtype=dtype)
    return 0.25 * torch.outer(2.0 * modes + 1.0, 2.0 * modes + 1.0).view(
        1, 1, degree + 1, degree + 1, 1
    ) * projected


def ac_couette_exact(y: torch.Tensor, u_lid: float = 1.0) -> torch.Tensor:
    """Exact steady Couette profile ``u(y) = u_lid * y`` (v=0, p=const).

    The linear profile satisfies ``div(u) = 0`` and ``(1/Re) div(grad u) = 0``
    exactly, so it is a steady state of the AC system at every ``Re`` and
    ``beta`` -- the cheapest exact anchor for the moving-wall BC.
    """
    return u_lid * y


def solve_ac_navier_stokes_2d(
    initial,
    ncells: int = 32,
    degree: int = 2,
    domain=((0.0, 1.0), (0.0, 1.0)),
    final_time: float = 20.0,
    cfl: float = 0.4,
    beta: float = 1.0,
    mu: float = 0.01,
    periodic=(False, False),
    boundary=None,
    device="cpu",
    dtype=torch.float64,
    quadrature=None,
    penalty=None,
    source=None,
):
    """Solve the 2-D artificial-compressibility incompressible NS by DG.

    ``initial(x, y) -> (p, u, v)`` on the broadcast quadrature shape
    ``(nx, ny, q, q)``.  ``boundary`` is a dict of ``xmin/xmax/ymin/ymax``
    faces; each entry is ``None`` (outflow) or a dict with ``"velocity"``
    (Dirichlet wall).  ``mu = 1/Re`` is the kinematic viscosity, ``beta`` the
    artificial-compressibility parameter.  Returns ``(x, y, coeff, meta)``.
    """
    if ncells < 1 or degree < 0 or final_time < 0.0 or not 0.0 < cfl <= 0.5:
        raise ValueError("invalid cells, degree, final_time or CFL")
    if beta <= 0.0:
        raise ValueError("beta must be positive")
    if mu < 0.0:
        raise ValueError("mu must be non-negative")
    (xmin, xmax), (ymin, ymax) = domain
    if not xmax > xmin or not ymax > ymin:
        raise ValueError("each domain interval must be increasing")

    boundary = dict(boundary or {})
    for key in ("xmin", "xmax", "ymin", "ymax"):
        boundary.setdefault(key, None)
    if periodic[0] and (boundary["xmin"] is not None or boundary["xmax"] is not None):
        raise ValueError("wall boundary and periodicity in x are incompatible")
    if periodic[1] and (boundary["ymin"] is not None or boundary["ymax"] is not None):
        raise ValueError("wall boundary and periodicity in y are incompatible")

    dev = torch.device(device)
    order = quadrature if quadrature is not None else max(degree + 2, 3)
    nodes, weights, basis, derivative, signs = legendre_operators(
        degree, order, dev, dtype
    )
    dx = (xmax - xmin) / ncells
    dy = (ymax - ymin) / ncells
    x = xmin + (torch.arange(ncells, device=dev, dtype=dtype) + 0.5) * dx
    y = ymin + (torch.arange(ncells, device=dev, dtype=dtype) + 0.5) * dy

    if penalty is None:
        penalty = 2.0 * (degree + 1.0) ** 2

    coeff = _ac_initial_coefficients(
        initial, x, y, dx, dy, nodes, weights, basis, dev, dtype
    )

    h_min = min(dx, dy)
    time, steps, dt = 0.0, 0, 0.0

    while time < final_time:
        at_quad = torch.einsum("xyklv,ak,bl->xyabv", coeff, basis, basis)
        p = at_quad[..., 0].clamp_min(1e-12)
        u = at_quad[..., 1]
        v = at_quad[..., 2]
        c = torch.sqrt(u * u + v * v + beta)
        speed_x = float(torch.max((u.abs() + c)).item())
        speed_y = float(torch.max((v.abs() + c)).item())
        rate_inviscid = (speed_x / dx + speed_y / dy) * (2 * degree + 1)
        dt = cfl / max(rate_inviscid, 1e-12)
        if mu > 0.0:
            # Explicit stability limit of the BR1/SIPG Laplacian (same group
            # as the compressible solver: S = dt * mu * (p+1) ** 4 / h ** 2,
            # S_max = 0.1 keeps the same 1.6-2.6x margin).
            rate_viscous = mu * (degree + 1.0) ** 4 / (0.1 * h_min ** 2)
            candidate = 1.0 / rate_viscous
            if candidate < dt:
                dt = candidate
        dt = min(dt, final_time - time)
        k1 = _ac_rhs(coeff, basis, derivative, weights, signs, dx, dy,
                      periodic, boundary, mu, beta, penalty)
        u1 = coeff + dt * k1
        k2 = _ac_rhs(u1, basis, derivative, weights, signs, dx, dy,
                      periodic, boundary, mu, beta, penalty)
        u2 = 0.75 * coeff + 0.25 * (u1 + dt * k2)
        k3 = _ac_rhs(u2, basis, derivative, weights, signs, dx, dy,
                      periodic, boundary, mu, beta, penalty)
        coeff = coeff / 3.0 + (2.0 / 3.0) * (u2 + dt * k3)
        if not torch.isfinite(coeff).all():
            raise FloatingPointError(
                "non-finite AC state; reduce the CFL or beta"
            )
        time += dt
        steps += 1

    meta = {
        "steps": steps,
        "dt": dt,
        "final_time_reached": time,
        "dofs": int(ncells * ncells * (degree + 1) ** 2 * 3),
        "mu": mu,
        "beta": beta,
        "penalty": penalty,
    }
    return x, y, coeff, meta
