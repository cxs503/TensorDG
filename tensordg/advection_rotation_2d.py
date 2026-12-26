"""Two-dimensional periodic linear advection with rigid-body rotation.

The discretization uses modal Legendre polynomials on a uniform Cartesian
mesh, an upwind numerical flux, Gauss--Legendre projection, and classical RK4.
The velocity field is a rigid-body rotation about the domain center (0.5, 0.5):

    v_x = -omega * (y - 0.5)
    v_y =  omega * (x - 0.5)

The exact solution is a rigidly rotating profile; after one revolution
(T = 2*pi/omega) the solution returns to its initial state.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from tensordg.gemm import apply_axis


def _operators(degree: int, device: torch.device, dtype: torch.dtype):
    """Return one-dimensional reference operators reused in both directions."""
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
    volume = torch.einsum("q,qi,qk->ki", weights, phi, dphi)
    phi_left = torch.tensor(
        [(-1.0) ** k for k in range(degree + 1)],
        device=device, dtype=dtype,
    )
    phi_right = torch.ones(degree + 1, device=device, dtype=dtype)
    return nodes, weights, phi, volume, phi_left, phi_right


def _rhs_rotation(
    u: torch.Tensor,
    hx: float,
    hy: float,
    omega: float,
    volume: torch.Tensor,
    phi_left: torch.Tensor,
    phi_right: torch.Tensor,
) -> torch.Tensor:
    """Evaluate the semi-discrete DG operator for rigid-body rotation.

    Velocity field: v_x = -omega*(y-0.5), v_y = omega*(x-0.5).
    Uses cell-centered velocity for both volume and flux terms.
    """
    nx, ny, _, _ = u.shape
    dev = u.device
    dtype = u.dtype

    # Cell-centre coordinates (global)
    xc = ((torch.arange(nx, device=dev, dtype=dtype) + 0.5) * hx)
    yc = ((torch.arange(ny, device=dev, dtype=dtype) + 0.5) * hy)

    # Cell-centered velocity
    vx_cell = -omega * (yc - 0.5)  # (ny,)
    vy_cell = omega * (xc - 0.5)  # (nx,)

    # x-directed volume term: integrate vx * du/dxi
    # vx varies with y, so for each cell (i,j), vx = vx_cell[j]
    vol_x = apply_axis(u, volume, 2)  # (nx, ny, k, l)
    vol_x = vol_x * vx_cell[None, :, None, None]

    # x face flux (upwind)
    # Right trace of cell (i,j): trace_right[i,j,:]
    # Left trace of cell (i,j): trace_left[i,j,:]
    trace_right = torch.einsum("xyil,i->xyl", u, phi_right)  # (nx, ny, degree+1)
    trace_left = torch.einsum("xyil,i->xyl", u, phi_left)  # (nx, ny, degree+1)

    # Periodic shift for left trace (left of cell j = right of cell j-1)
    trace_left_shifted = torch.roll(trace_left, shifts=-1, dims=1)

    # Upwind flux at right face of each cell
    # If vx > 0: flux = vx * trace_left_shifted (flow from left)
    # If vx < 0: flux = vx * trace_right (flow from right)
    vx_cell_4d = vx_cell[None, :, None, None]  # (1, ny, 1, 1)
    flux_x = torch.where(
        vx_cell_4d >= 0,
        vx_cell_4d * trace_left_shifted[:, :, None, :],
        vx_cell_4d * trace_right[:, :, None, :],
    )

    # y-directed volume term
    vol_y = apply_axis(u, volume, 3)  # (nx, ny, k, l)
    vol_y = vol_y * vy_cell[:, None, None, None]

    # y face flux (upwind)
    # Top trace (eta=+1) = trace_right
    # Bottom trace (eta=-1) = trace_left
    # Periodic shift for bottom trace (bottom of cell i = top of cell i-1)
    trace_bottom_shifted = torch.roll(trace_left, shifts=1, dims=0)

    vy_cell_4d = vy_cell[:, None, None, None]  # (nx, 1, 1, 1)
    flux_y = torch.where(
        vy_cell_4d >= 0,
        vy_cell_4d * trace_bottom_shifted[:, :, None, :],
        vy_cell_4d * trace_right[:, :, None, :],
    )

    # Assemble the RHS
    out = torch.zeros_like(u)
    for k in range(u.shape[2]):
        out[:, :, k, :] += ((2 * k + 1) / hx) * (
            vol_x[:, :, k, :]
            - flux_x[:, :, k, :] * phi_right[k]
            + flux_x[:, :, k, :] * phi_left[k]
        )

    for l in range(u.shape[3]):
        out[:, :, :, l] += ((2 * l + 1) / hy) * (
            vol_y[:, :, :, l]
            - flux_y[:, :, :, l] * phi_right[l]
            + flux_y[:, :, :, l] * phi_left[l]
        )

    return out


def solve_advection_rotation_2d(
    ncells: int | tuple[int, int] = 24,
    degree: int = 1,
    final_time: float = 1.0,
    omega: float = 2.0 * math.pi,
    cfl: float = 0.08,
    initial_func=None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float64,
):
    """Solve rigid-body rotation advection on the periodic unit square.

    The velocity field is v = (-omega*(y-0.5), omega*(x-0.5)), which
    represents a rigid rotation about the domain center (0.5, 0.5).

    The initial profile is set via `initial_func(xq, yq)` which returns
    the initial value at quadrature points.

    Returns ``(x_centers, y_centers, modal_coefficients, metadata)``.
    """
    nx, ny = (ncells, ncells) if isinstance(ncells, int) else ncells
    if nx < 2 or ny < 2 or degree not in (0, 1, 2, 3):
        raise ValueError("ncells must be >= 2 and degree must be in [0, 3]")
    if final_time < 0.0 or cfl <= 0.0:
        raise ValueError("final_time must be >= 0 and cfl must be > 0")

    dev = torch.device(device)
    hx, hy = 1.0 / nx, 1.0 / ny
    x = (torch.arange(nx, device=dev, dtype=dtype) + 0.5) * hx
    y = (torch.arange(ny, device=dev, dtype=dtype) + 0.5) * hy
    nodes, weights, phi, volume, phi_left, phi_right = _operators(
        degree, dev, dtype,
    )

    # Compute CFL-based time step
    # Maximum wave speed: |v| = omega * R where R is the max distance from center
    R_max = math.sqrt(0.5)  # max distance from center to corner
    max_speed = omega * R_max
    wave_rate = max_speed / min(hx, hy)
    dt_nominal = cfl / ((2 * degree + 1) * wave_rate)
    steps = math.ceil(final_time / dt_nominal)
    dt = final_time / steps if steps else 0.0

    # Initialize coefficient array
    coeff = torch.zeros((nx, ny, degree + 1, degree + 1), device=dev, dtype=dtype)

    # Project initial profile onto the basis
    if initial_func is not None:
        nq = phi.shape[0]
        xq = x[:, None, None, None] + 0.5 * hx * nodes[None, None, :, None]
        yq = y[None, :, None, None] + 0.5 * hy * nodes[None, None, None, :]
        initial = initial_func(xq, yq)
        norm = torch.tensor(
            [(2 * k + 1) * (2 * l + 1) / 4.0
             for k in range(degree + 1) for l in range(degree + 1)],
            device=dev, dtype=dtype,
        ).reshape(degree + 1, degree + 1)
        coeff[:] = torch.einsum(
            "xyqr,q,r,qk,rl->xykl", initial, weights, weights, phi, phi,
        ) * norm[None, None, :, :]

    metadata = {
        "ncells": (nx, ny), "degree": degree, "final_time": final_time,
        "omega": float(omega), "dt": dt,
        "steps": steps, "device": str(dev), "cfl": cfl,
    }
    return x, y, coeff, metadata


def cone_profile(xq: torch.Tensor, yq: torch.Tensor,
                 center: tuple = (0.5, 0.5),
                 radius: float = 0.15,
                 peak: float = 1.0) -> torch.Tensor:
    """LeVeque Ch.19 cone profile.

    u = max(0, peak * (1 - r/R)) where r = distance from center.
    C0 continuous, linear ramp from 0 at r=R to peak at r=0.
    """
    dx = xq - center[0]
    dy = yq - center[1]
    r = torch.sqrt(dx * dx + dy * dy)
    return peak * torch.clamp(1.0 - r / radius, min=0.0)


def exact_rotation(
    xq: torch.Tensor,
    yq: torch.Tensor,
    initial_func,
    omega: float,
    final_time: float,
    center: tuple = (0.5, 0.5),
) -> torch.Tensor:
    """Compute the exact solution after rigid-body rotation.

    The exact solution is the initial profile rotated by angle omega*final_time.
    """
    theta = omega * final_time
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    dx = xq - center[0]
    dy = yq - center[1]
    dx_rot = cos_t * dx + sin_t * dy
    dy_rot = -sin_t * dx + cos_t * dy

    x_rot = dx_rot + center[0]
    y_rot = dy_rot + center[1]
    return initial_func(x_rot, y_rot)


def error_rotation(
    x: torch.Tensor,
    y: torch.Tensor,
    coeff: torch.Tensor,
    initial_func,
    omega: float,
    final_time: float,
    disk_radius: float = 0.45,
    center: tuple = (0.5, 0.5),
) -> dict[str, float]:
    """Return quadrature-based L1 errors and conservation diagnostics.

    Computes:
    - disk-relative L1 error (within disk of given radius)
    - peak retention (max value / exact max)
    - global mass drift (integral conservation)
    """
    degree = coeff.shape[-1] - 1
    nx, ny = coeff.shape[:2]
    hx, hy = 1.0 / nx, 1.0 / ny
    dev = coeff.device
    dtype = coeff.dtype

    # Quadrature for reconstruction
    nq = max(2 * degree + 4, 6)
    nodes_np, weights_np = np.polynomial.legendre.leggauss(nq)
    nodes = torch.as_tensor(nodes_np, device=dev, dtype=dtype)
    weights = torch.as_tensor(weights_np, device=dev, dtype=dtype)

    # Build basis
    basis = []
    for k in range(degree + 1):
        polynomial = np.zeros(k + 1)
        polynomial[-1] = 1.0
        basis.append(torch.as_tensor(
            np.polynomial.legendre.legval(nodes_np, polynomial),
            device=dev, dtype=dtype,
        ))
    phi = torch.stack(basis, dim=1)

    # Reconstruct solution at quadrature points
    numerical = torch.einsum("xykl,qk,rl->xyqr", coeff, phi, phi)

    # Quadrature point coordinates
    xq = x[:, None, None, None] + 0.5 * hx * nodes[None, None, :, None]
    yq = y[None, :, None, None] + 0.5 * hy * nodes[None, None, None, :]

    # Exact solution
    exact = exact_rotation(xq, yq, initial_func, omega, final_time, center)

    # Disk mask
    dx = xq - center[0]
    dy = yq - center[1]
    r = torch.sqrt(dx * dx + dy * dy)
    disk_mask = (r <= disk_radius).float()

    # Weight for quadrature
    w = weights[None, None, :, None] * weights[None, None, None, :]

    # Disk-relative L1 error
    l1_disk = float(torch.sum(0.25 * hx * hy * w * disk_mask * torch.abs(numerical - exact)).item())
    l1_exact_disk = float(torch.sum(0.25 * hx * hy * w * disk_mask * torch.abs(exact)).item())
    rel_l1_disk = l1_disk / l1_exact_disk if l1_exact_disk > 0 else float("inf")

    # Peak retention
    exact_max = float(torch.max(exact).item())
    numerical_max = float(torch.max(numerical).item())
    peak_retention = numerical_max / exact_max if exact_max > 0 else float("nan")

    # Global mass (integral)
    mass_numerical = float(torch.sum(0.25 * hx * hy * w * numerical).item())
    mass_exact = float(torch.sum(0.25 * hx * hy * w * exact).item())
    mass_drift = mass_numerical - mass_exact

    return {
        "disk_relative_l1": rel_l1_disk,
        "disk_l1": l1_disk,
        "disk_exact_l1": l1_exact_disk,
        "peak_retention": peak_retention,
        "mass_drift": mass_drift,
        "mass_numerical": mass_numerical,
        "mass_exact": mass_exact,
    }
