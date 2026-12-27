"""Helical (rotational) advection on [-1,1]x[-1,1].

Solves ``u_t + div(v*u) = 0`` with the helical velocity field
``v = (-omega*y, omega*x)`` on the periodic domain ``[-1,1]x[-1,1]``.

The velocity field is divergence-free (``div(v) = 0``), so the scalar
is transported exactly along circular streamlines centered at the origin.
The characteristic equations are:

    dx/dt = -omega * y
    dy/dt =  omega * x

which give circular motion with angular velocity ``omega`` and period
``T = 2*pi/omega``.  After one full period the solution returns
identically to the initial state (self-anchored exact solution).

This module provides a modal DG solver (tensor-product Legendre basis,
upwind numerical flux, RK4 time stepping) adapted to the ``[-1,1]``
domain.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
import torch


# ---------------------------------------------------------------------------
# 1-D reference operators (Legendre modal basis on [-1, 1])
# ---------------------------------------------------------------------------
def _operators(degree: int, device: torch.device, dtype: torch.dtype):
    """Return one-dimensional reference operators on [-1, 1]."""
    nq = max(2 * degree + 3, 4)
    nodes_np, weights_np = np.polynomial.legendre.leggauss(nq)
    nodes = torch.as_tensor(nodes_np, device=device, dtype=dtype)
    weights = torch.as_tensor(weights_np, device=device, dtype=dtype)
    values, derivatives = [], []
    for k in range(degree + 1):
        polynomial = np.zeros(k + 1)
        polynomial[-1] = 1.0
        derivative = np.polynomial.legendre.legder(polynomial)
        values.append(torch.as_tensor(
            np.polynomial.legendre.legval(nodes_np, polynomial),
            device=device, dtype=dtype,
        ))
        derivative_values = (
            np.polynomial.legendre.legval(nodes_np, derivative)
            if len(derivative) else np.zeros_like(nodes_np)
        )
        derivatives.append(torch.as_tensor(
            derivative_values, device=device, dtype=dtype,
        ))
    phi = torch.stack(values, dim=1)
    dphi = torch.stack(derivatives, dim=1)
    # V[k,i] = integral P_i(xi) d(P_k)/dxi dxi  (on [-1,1])
    volume = torch.einsum("q,qi,qk->ki", weights, phi, dphi)
    phi_left = torch.tensor(
        [(-1.0) ** k for k in range(degree + 1)],
        device=device, dtype=dtype,
    )
    phi_right = torch.ones(degree + 1, device=device, dtype=dtype)
    return nodes, weights, phi, volume, phi_left, phi_right, dphi


# ---------------------------------------------------------------------------
# Velocity fields
# ---------------------------------------------------------------------------
def helical_velocity(omega: float = 1.0):
    """Helical (rotational) velocity field ``v = (-omega*y, omega*x)``.

    Divergence-free: ``div(v) = d(-omega*y)/dx + d(omega*x)/dy = 0``.
    Streamlines are circles centered at the origin with angular velocity omega.
    """
    def velocity(x, y, t):
        del t
        return -omega * y, omega * x
    return velocity


# ---------------------------------------------------------------------------
# Initial / exact profiles
# ---------------------------------------------------------------------------
def cosine_bell(x, y, center=(0.5, 0.0), radius=0.15, peak=1.0):
    """Cosine-bell pulse: ``peak * (0.5 + 0.5*cos(pi*r/R))`` for r <= R, 0 otherwise."""
    x0, y0 = float(center[0]), float(center[1])
    r = torch.sqrt((x - x0) ** 2 + (y - y0) ** 2)
    return torch.where(r <= radius,
                       peak * 0.5 * (1.0 + torch.cos(math.pi * r / radius)),
                       0.0)


def exact_helix(initial_func: Callable, omega: float, t: float,
                center: Sequence[float] = (0.0, 0.0)):
    """Exact solution under helical rotation.

    The exact solution is the initial profile rotated by angle ``omega*t``
    around the origin (or ``center`` if specified).

    For helical flow v = (-omega*y, omega*x), the characteristics rotate
    counter-clockwise around the origin. To find where material at (x,y)
    at time t came from at t=0, we rotate backward by angle omega*t:
        x0 = x*cos(theta) + y*sin(theta)
        y0 = -x*sin(theta) + y*cos(theta)
    """
    x0, y0 = float(center[0]), float(center[1])

    def exact(x, y, _t):
        del _t
        theta = omega * t
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        # Rotate backward: find where material at (x,y) came from
        dx = x - x0
        dy = y - y0
        xs = x0 + cos_t * dx + sin_t * dy
        ys = y0 - sin_t * dx + cos_t * dy
        return initial_func(xs, ys)
    return exact


# ---------------------------------------------------------------------------
# 2-D DG solver on [-1, 1] x [-1, 1]
# ---------------------------------------------------------------------------
class DG2DHelix:
    """Modal DG solver for ``u_t + div(v*u) = 0`` on ``[-1,1]x[-1,1]``."""

    def __init__(self, nx: int, ny: int, degree: int,
                 device: str = "cpu", dtype: torch.dtype = torch.float64):
        self.nx = nx
        self.ny = ny
        self.degree = degree
        self.device = torch.device(device)
        self.dtype = dtype
        self.hx = 2.0 / nx  # domain width = 2
        self.hy = 2.0 / ny

        # Cell centers
        self.x = torch.arange(nx, device=self.device, dtype=self.dtype) * self.hx - 1.0 + 0.5 * self.hx
        self.y = torch.arange(ny, device=self.device, dtype=self.dtype) * self.hy - 1.0 + 0.5 * self.hy

        # 1-D operators
        self.nodes, self.weights, self.phi, self.volume, self.phi_left, self.phi_right, self.dphi = _operators(
            degree, self.device, self.dtype,
        )
        self.nq = self.nodes.shape[0]
        p = degree + 1

        # Mode norms for projection
        self._mode = torch.tensor([2 * k + 1 for k in range(p)], device=self.device, dtype=self.dtype)

        # Quadrature point coordinates: xq has shape (nx, nq), yq has shape (ny, nq)
        xq = self.x[:, None] + 0.5 * self.hx * self.nodes[None, :]      # (nx, nq)
        yq = self.y[:, None] + 0.5 * self.hy * self.nodes[None, :]      # (ny, nq)

        # Xn and Yn for broadcasting to (nx, ny, nq, nq)
        self.Xn = xq[:, None, :, None]        # (nx, 1, nq, 1)
        self.Yn = yq[None, :, None, :]        # (1, ny, 1, nq)

        # Face coordinates
        xf = torch.arange(nx, device=self.device, dtype=self.dtype) * self.hx - 1.0 + self.hx  # right faces
        yf = torch.arange(ny, device=self.device, dtype=self.dtype) * self.hy - 1.0 + self.hy  # top faces
        self.XFace = xf[:, None, None]        # (nx, 1, 1)
        self.YFaceNodes = yf[None, :, None]   # (1, ny, 1)
        self.XFaceNodes = self.x[:, None, None]  # (nx, 1, 1)
        self.YFace = yf[None, :, None]        # (1, ny, 1)

        # Face integration weights
        self._facx = self.hx * self.weights   # (nq,)
        self._facy = self.hy * self.weights   # (nq,)

    def project(self, profile: Callable[..., torch.Tensor], t: float = 0.0) -> torch.Tensor:
        """L2 projection of a nodal profile onto the modal space."""
        vals = profile(self.Xn, self.Yn, t)  # (nx, ny, nq, nq)
        coeff = torch.einsum("xyqr,q,r,qk,rl->xykl", vals, self.weights, self.weights,
                            self.phi, self.phi)  # (nx, ny, p, p)
        norm = torch.outer(self._mode, self._mode) / 4.0
        return coeff * norm[None, None]

    def nodal(self, coeff: torch.Tensor) -> torch.Tensor:
        """Evaluate the modal field at the quadrature nodes."""
        return torch.einsum("xykl,qk,rl->xyqr", coeff, self.phi, self.phi)

    def mass(self, coeff: torch.Tensor) -> float:
        """Global integral of the solution (mode [0,0] is the cell average)."""
        return float(coeff[:, :, 0, 0].sum().item() * self.hx * self.hy)

    def rhs(self, coeff: torch.Tensor, velocity: Callable, t: float = 0.0) -> torch.Tensor:
        """Semi-discrete DG operator for ``u_t + div(v*u) = 0``."""
        phi, dphi, w, pl, pr = self.phi, self.dphi, self.weights, self.phi_left, self.phi_right
        p = self.degree + 1

        # Reconstruct nodal values at quadrature points: (nx, ny, nq, nq)
        u = torch.einsum("xykl,qk,rl->xyqr", coeff, phi, phi)

        # Velocity at quadrature points: (nx, ny, nq, nq)
        ax_n, ay_n = velocity(self.Xn, self.Yn, t)

        # Volume terms
        # x-direction: integrate ax*u*dphi/dxi over cell
        ax_u = ax_n * u  # (nx, ny, nq, nq)
        ax_u_phi = torch.einsum("xyqr,r,rl->xyql", ax_u, w, phi)  # (nx, ny, nq, p)
        volx = torch.einsum("xyql,q,qk->xykl", ax_u_phi, w, dphi)  # (nx, ny, p, p)

        # y-direction
        ay_u = ay_n * u  # (nx, ny, nq, nq)
        ay_u_phi = torch.einsum("xyqr,q,qk->xykr", ay_u, w, phi)  # (nx, ny, nq, p)
        voly = torch.einsum("xykr,r,rl->xykl", ay_u_phi, w, dphi)  # (nx, ny, p, p)

        # x faces: traces at right (xi=+1) and left (xi=-1) faces
        tr_r = torch.einsum("xykl,k->xyl", coeff, pr)  # (nx, ny, p)
        tr_l = torch.einsum("xykl,k->xyl", coeff, pl)  # (nx, ny, p)

        # Reconstruct nodal values at x-faces: (nx, ny, nq)
        u_left = torch.einsum("xyl,rl->xyr", tr_r, phi)
        u_right = torch.roll(torch.einsum("xyl,rl->xyr", tr_l, phi), -1, 0)

        # Velocity at x-faces: (nx, ny, nq)
        # Evaluate at quadrature nodes along the x-face (y-direction):
        y_face_nodes = self.y[None, :, None] + 0.5 * self.hy * self.nodes[None, None, :]  # (1, ny, nq)
        ax_f = velocity(self.XFace, y_face_nodes, t)[0]  # (nx, ny, nq)

        # Upwind flux at x-faces
        flux_x = torch.where(ax_f >= 0.0, ax_f * u_left, ax_f * u_right)  # (nx, ny, nq)

        # Integrate flux over eta to get modal flux: (nx, ny, p)
        f_r = torch.einsum("xyr,r,rl->xyl", flux_x, w, phi)
        f_l = torch.roll(f_r, 1, 0)

        # y faces
        tr_t = torch.einsum("xykl,l->xyk", coeff, pr)  # (nx, ny, p)
        tr_b = torch.einsum("xykl,l->xyk", coeff, pl)  # (nx, ny, p)

        # Reconstruct nodal values at y-faces: (nx, ny, nq)
        u_top = torch.einsum("xyk,qk->xyq", tr_t, phi)
        u_bot = torch.roll(torch.einsum("xyk,qk->xyq", tr_b, phi), -1, 1)

        # Velocity at y-faces: (nx, ny, nq)
        # Evaluate at quadrature nodes along the y-face (x-direction):
        x_face_nodes = self.x[:, None, None] + 0.5 * self.hx * self.nodes[None, None, :]  # (nx, 1, nq)
        ay_f = velocity(x_face_nodes, self.YFace, t)[1]  # (nx, ny, nq)

        # Upwind flux at y-faces
        flux_y = torch.where(ay_f >= 0.0, ay_f * u_top, ay_f * u_bot)  # (nx, ny, nq)

        # Integrate flux over xi to get modal flux: (nx, ny, p)
        f_t = torch.einsum("xyq,q,qk->xyk", flux_y, w, phi)
        f_b = torch.roll(f_t, 1, 1)

        # Assemble: dx/dxi term and dy/dyi term
        dx = torch.zeros(self.nx, self.ny, p, p, device=coeff.device, dtype=coeff.dtype)
        for k in range(p):
            dx[:, :, k, :] = (volx[:, :, k, :]
                            - pr[k] * f_r
                            + pl[k] * f_l)

        dy = torch.zeros(self.nx, self.ny, p, p, device=coeff.device, dtype=coeff.dtype)
        for l in range(p):
            dy[:, :, :, l] = (voly[:, :, :, l]
                            - pr[l] * f_t
                            + pl[l] * f_b)

        # Scale by (2k+1)(2l+1)/(2*hx) and (2k+1)(2l+1)/(2*hy)
        # Following original advection_2d_var.py pattern
        mode = self._mode  # (p,)
        facx = torch.outer(mode, mode) / (2.0 * self.hx)  # (p, p)
        facy = torch.outer(mode, mode) / (2.0 * self.hy)  # (p, p)
        out = facx[None, None] * dx + facy[None, None] * dy

        return out

    def solve(self, coeff: torch.Tensor, velocity: Callable, final_time: float,
              cfl: float = 0.3, max_speed: float | None = None,
              record_mass: bool = False, *, max_dt: float | None = None,
              start_time: float = 0.0) -> dict:
        """Advance with RK4 using a spatial CFL bound."""
        duration = final_time - start_time
        if not math.isfinite(duration) or duration < 0.0:
            raise ValueError("start_time and final_time must define a finite forward interval")
        if not math.isfinite(cfl) or cfl <= 0.0:
            raise ValueError("cfl must be finite and positive")

        if max_speed is None:
            # Estimate max speed on a coarse grid
            n = 24
            g = (torch.arange(n, device=self.device, dtype=self.dtype) + 0.5) / n
            X = g[:, None] * 2.0 - 1.0  # map to [-1, 1]
            Y = g[None, :] * 2.0 - 1.0
            ax_max = ay_max = 0.0
            for i in range(5):
                t = start_time + i * (duration / 4)
                ax, ay = velocity(X, Y, t)
                ax_max = max(ax_max, float(ax.abs().max().item()))
                ay_max = max(ay_max, float(ay.abs().max().item()))
            ax_max = max(ax_max, 1e-14)
            ay_max = max(ay_max, 1e-14)
        else:
            ax_max = ay_max = float(max_speed)

        wave_rate = (ax_max / self.hx + ay_max / self.hy)
        dt_nominal = cfl / ((2 * self.degree + 1) * wave_rate)
        steps = math.ceil(duration / dt_nominal)
        dt = duration / steps if steps else 0.0

        if max_dt is not None:
            dt = min(dt, max_dt)
            steps = math.ceil(duration / dt)
            dt = duration / steps if steps else 0.0

        mass_history = [] if record_mass else None
        t = start_time

        for _ in range(steps):
            if t >= final_time - 1e-14:
                break
            dt_step = min(dt, final_time - t)

            if record_mass:
                mass_history.append(self.mass(coeff))

            k1 = self.rhs(coeff, velocity, t)
            k2 = self.rhs(coeff + 0.5 * dt_step * k1, velocity, t + 0.5 * dt_step)
            k3 = self.rhs(coeff + 0.5 * dt_step * k2, velocity, t + 0.5 * dt_step)
            k4 = self.rhs(coeff + dt_step * k3, velocity, t + dt_step)
            coeff += (dt_step / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            t += dt_step

        if record_mass:
            mass_history.append(self.mass(coeff))

        return {
            "coeff": coeff,
            "steps": steps,
            "dt": float(dt),
            "mass_history": mass_history,
        }

    def l2_error(self, coeff: torch.Tensor, exact: Callable,
                 t: float = 0.0, radius: float | None = None,
                 center: Sequence[float] = (0.0, 0.0)) -> dict:
        """L2 error against an analytic field at quadrature points."""
        nq = max(2 * self.degree + 6, 10)
        nodes_np, weights_np = np.polynomial.legendre.leggauss(nq)
        nodes = torch.as_tensor(nodes_np, device=self.device, dtype=self.dtype)
        weights = torch.as_tensor(weights_np, device=self.device, dtype=self.dtype)

        # Build basis
        basis = []
        for k in range(self.degree + 1):
            poly = np.zeros(k + 1)
            poly[-1] = 1.0
            basis.append(torch.as_tensor(
                np.polynomial.legendre.legval(nodes_np, poly),
                device=self.device, dtype=self.dtype,
            ))
        phi = torch.stack(basis, dim=1)

        # Reconstruct solution at quadrature points
        numerical = torch.einsum("xykl,qk,rl->xyqr", coeff, phi, phi)

        # Quadrature point coordinates
        xq = self.x[:, None] + 0.5 * self.hx * nodes[None, :]
        yq = self.y[:, None] + 0.5 * self.hy * nodes[None, :]
        X = xq[:, None, :, None]  # (nx, 1, nq, 1)
        Y = yq[None, :, None, :]  # (1, ny, 1, nq)

        ref = exact(X, Y, t)
        wq = weights[None, None, :, None] * weights[None, None, None, :]
        jac = 0.25 * self.hx * self.hy  # (domain_width/2)^2 = 1

        if radius is not None:
            x0, y0 = float(center[0]), float(center[1])
            mask = ((X - x0) ** 2 + (Y - y0) ** 2 <= radius ** 2).to(wq.dtype)
            wq = wq * mask

        err2 = jac * torch.sum(wq * (numerical - ref) ** 2)
        ref2 = jac * torch.sum(wq * ref ** 2)
        abs_l2 = float(torch.sqrt(err2).item())
        ref_l2 = float(torch.sqrt(ref2).item())
        return {
            "absolute_l2": abs_l2,
            "reference_l2": ref_l2,
            "relative_l2": abs_l2 / ref_l2 if ref_l2 else abs_l2,
        }

    def l1_error(self, coeff: torch.Tensor, exact: Callable,
                 t: float = 0.0, radius: float | None = None,
                 center: Sequence[float] = (0.0, 0.0)) -> dict:
        """L1 error against an analytic field."""
        nq = max(2 * self.degree + 6, 10)
        nodes_np, weights_np = np.polynomial.legendre.leggauss(nq)
        nodes = torch.as_tensor(nodes_np, device=self.device, dtype=self.dtype)
        weights = torch.as_tensor(weights_np, device=self.device, dtype=self.dtype)

        basis = []
        for k in range(self.degree + 1):
            poly = np.zeros(k + 1)
            poly[-1] = 1.0
            basis.append(torch.as_tensor(
                np.polynomial.legendre.legval(nodes_np, poly),
                device=self.device, dtype=self.dtype,
            ))
        phi = torch.stack(basis, dim=1)

        numerical = torch.einsum("xykl,qk,rl->xyqr", coeff, phi, phi)
        xq = self.x[:, None] + 0.5 * self.hx * nodes[None, :]
        yq = self.y[:, None] + 0.5 * self.hy * nodes[None, :]
        X, Y = xq[:, None, :, None], yq[None, :, None, :]
        ref = exact(X, Y, t)
        wq = weights[None, None, :, None] * weights[None, None, None, :]
        jac = 0.25 * self.hx * self.hy

        ref_l1_global = jac * torch.sum(wq * ref.abs())
        if radius is not None:
            x0, y0 = float(center[0]), float(center[1])
            mask = ((X - x0) ** 2 + (Y - y0) ** 2 <= radius ** 2).to(wq.dtype)
            wq = wq * mask

        abs_l1 = jac * torch.sum(wq * (numerical - ref).abs())
        ref_l1 = jac * torch.sum(wq * ref.abs())
        abs_l1_v = float(abs_l1.item())
        ref_l1_v = float(ref_l1.item())
        return {
            "absolute_l1": abs_l1_v,
            "reference_l1": ref_l1_v,
            "relative_l1": abs_l1_v / ref_l1_v if ref_l1_v else abs_l1_v,
            "coverage": (ref_l1_v / float(ref_l1_global.item())
                         if float(ref_l1_global.item()) else 0.0),
            "masked": radius is not None,
        }


# ---------------------------------------------------------------------------
# High-level solver function
# ---------------------------------------------------------------------------
def solve_advection_helix_2d(
    ncells: int | tuple[int, int] = 64,
    degree: int = 2,
    final_time: float = 1.0,
    omega: float = 1.0,
    cfl: float = 0.5,
    pulse_center: Sequence[float] = (0.5, 0.0),
    pulse_radius: float = 0.15,
    rotation_center: Sequence[float] = (0.0, 0.0),
    device: str = "cpu",
    dtype: torch.dtype = torch.float64,
) -> dict:
    """Solve helical advection on ``[-1,1]x[-1,1]``."""
    nx, ny = (ncells, ncells) if isinstance(ncells, int) else ncells
    if nx < 2 or ny < 2 or degree not in (0, 1, 2, 3):
        raise ValueError("ncells >= 2 and degree in [0, 3]")
    if final_time < 0.0 or cfl <= 0.0:
        raise ValueError("final_time >= 0 and cfl > 0")

    dev = torch.device(device)

    # Build solver
    solver = DG2DHelix(nx, ny, degree, device, dtype)

    # Initial profile
    def u0(x, y, t=0.0):
        del t
        return cosine_bell(x, y, center=pulse_center, radius=pulse_radius)

    # Project initial condition
    coeff = solver.project(u0, 0.0)
    mass_initial = solver.mass(coeff)

    # Velocity field
    vel = helical_velocity(omega)

    # Solve
    result = solver.solve(coeff, vel, final_time, cfl=cfl, record_mass=True)
    coeff = result["coeff"]
    mass_final = solver.mass(coeff)

    # Exact solution
    exact = exact_helix(u0, omega, final_time, center=rotation_center)

    # Compute errors
    # The pulse center is at (0.5, 0.0) with radius 0.15, so it stays within
    # r in [0.35, 0.65] from the origin. Use disk_radius=0.7 to be safe.
    disk_radius = max(
        math.sqrt((pulse_center[0] - rotation_center[0]) ** 2 +
                  (pulse_center[1] - rotation_center[1]) ** 2) + pulse_radius,
        0.7,
    )

    l2_err = solver.l2_error(coeff, exact, final_time,
                             radius=disk_radius, center=rotation_center)
    l1_err = solver.l1_error(coeff, exact, final_time,
                             radius=disk_radius, center=rotation_center)

    # Global L2 error (no mask)
    l2_err_global = solver.l2_error(coeff, exact, final_time)

    metadata = {
        "ncells": (nx, ny),
        "degree": degree,
        "final_time": final_time,
        "omega": float(omega),
        "dt": result["dt"],
        "steps": result["steps"],
        "cfl": cfl,
        "pulse_center": list(pulse_center),
        "pulse_radius": pulse_radius,
        "rotation_center": list(rotation_center),
        "disk_radius": disk_radius,
        "mass_initial": mass_initial,
        "mass_final": mass_final,
        "mass_drift": mass_final - mass_initial,
        "mass_drift_rel": (mass_final - mass_initial) / abs(mass_initial) if abs(mass_initial) > 0 else float("nan"),
        "device": str(dev),
    }

    return {
        "coeff": coeff,
        "x": solver.x,
        "y": solver.y,
        "metadata": metadata,
        "exact": exact,
        "l2_error": l2_err,
        "l2_error_global": l2_err_global,
        "l1_error": l1_err,
        "mass_initial": mass_initial,
        "mass_final": mass_final,
    }
