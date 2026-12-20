"""Isolated periodic SIPG heat solver for the Hard H6 Step5 audit.

This module does not modify TensorDG's committed transient-diffusion driver.  It
reuses the committed Legendre operators and SIPG face blocks, and supplies the
missing periodic seam faces explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from tensordg.poisson_2d import (
    _operators,
    dirichlet_face_operator,
    interior_face_operator,
)


@dataclass
class PeriodicHeatResult:
    coeff: np.ndarray
    x: np.ndarray
    y: np.ndarray
    degree: int
    nx: int
    ny: int
    mass_initial: float
    mass_final: float
    nsteps: int
    dt: float
    stiffness_nnz: int


def _legendre(degree: int):
    nodes, weights, phi, mass, stiffness, left, right, dleft, dright = _operators(
        degree, torch.device("cpu"), torch.float64
    )
    return {
        "nodes": nodes.numpy(),
        "weights": weights.numpy(),
        "phi": phi.numpy(),
        "mass": mass.numpy(),
        "stiffness": stiffness.numpy(),
        "left": left.numpy(),
        "right": right.numpy(),
        "dleft": dleft.numpy(),
        "dright": dright.numpy(),
    }


def _basis_at(nodes: np.ndarray, degree: int) -> np.ndarray:
    return np.stack(
        [np.polynomial.legendre.legval(nodes, np.eye(degree + 1)[k]) for k in range(degree + 1)],
        axis=1,
    )


def assemble_periodic_sipg(nx: int, ny: int, degree: int, penalty: float = 20.0):
    """Assemble the SIPG stiffness for -Laplacian on a periodic rectangle."""
    if nx < 2 or ny < 2:
        raise ValueError("periodic assembly requires at least two cells per axis")
    op = _legendre(degree)
    phi = torch.from_numpy(op["phi"])
    weights = torch.from_numpy(op["weights"])
    left = torch.from_numpy(op["left"])
    right = torch.from_numpy(op["right"])
    dleft = torch.from_numpy(op["dleft"])
    dright = torch.from_numpy(op["dright"])
    modes = degree + 1
    local = modes * modes
    hx, hy = 1.0 / nx, 1.0 / ny

    volume_x = (hy / hx) * np.einsum("ki,lj->klij", op["stiffness"], op["mass"])
    volume_y = (hx / hy) * np.einsum("ki,lj->klij", op["mass"], op["stiffness"])
    volume = (volume_x + volume_y).reshape(local, local)
    face_x = interior_face_operator(
        phi, weights, left, right, dleft, dright, "x", hx, 0.5 * hy, penalty, modes
    ).numpy()
    face_y = interior_face_operator(
        phi, weights, left, right, dleft, dright, "y", hy, 0.5 * hx, penalty, modes
    ).numpy()

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    data: list[np.ndarray] = []

    def dofs(ix: int, iy: int) -> np.ndarray:
        return (ix * ny + iy) * local + np.arange(local)

    def add_block(ids: np.ndarray, block: np.ndarray) -> None:
        rows.append(np.repeat(ids, ids.size))
        cols.append(np.tile(ids, ids.size))
        data.append(block.reshape(-1))

    for ix in range(nx):
        for iy in range(ny):
            add_block(dofs(ix, iy), volume)

    # Interior and periodic-seam x faces.  The block ordering is always
    # (cell on the -x side, cell on the +x side), including the 1->0 seam.
    for ix in range(nx):
        jx = (ix + 1) % nx
        for iy in range(ny):
            add_block(np.concatenate((dofs(ix, iy), dofs(jx, iy))), face_x)
    for iy in range(ny):
        jy = (iy + 1) % ny
        for ix in range(nx):
            add_block(np.concatenate((dofs(ix, iy), dofs(ix, jy))), face_y)

    ndof = nx * ny * local
    matrix = coo_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(ndof, ndof),
    ).tocsr()
    matrix.sum_duplicates()
    local_mass = hx * hy * np.outer(1.0 / (2 * np.arange(modes) + 1), 1.0 / (2 * np.arange(modes) + 1))
    mass = np.tile(local_mass.reshape(-1), nx * ny)
    return matrix, mass, op


def project_initial(values, x: np.ndarray, y: np.ndarray, degree: int, nq: int | None = None) -> np.ndarray:
    """Project a callable or array onto the tensor-product Legendre basis."""
    nx, ny = len(x), len(y)
    hx, hy = 1.0 / nx, 1.0 / ny
    if nq is None:
        nq = max(2 * degree + 5, 10)
    nodes, weights = np.polynomial.legendre.leggauss(nq)
    phi = _basis_at(nodes, degree)
    xq = x[:, None, None, None] + 0.5 * hx * nodes[None, None, :, None]
    yq = y[None, :, None, None] + 0.5 * hy * nodes[None, None, None, :]
    vals = values(xq, yq) if callable(values) else values
    vals = np.broadcast_to(vals, np.broadcast_shapes(xq.shape, yq.shape))
    moments = (hx * hy / 4.0) * np.einsum(
        "xyqr,q,r,qk,rl->xykl", vals, weights, weights, phi, phi, optimize=True
    )
    modes = degree + 1
    local_mass = hx * hy * np.outer(1.0 / (2 * np.arange(modes) + 1), 1.0 / (2 * np.arange(modes) + 1))
    return moments / local_mass


def reconstruct(coeff: np.ndarray, x: np.ndarray, y: np.ndarray, degree: int, nq: int | None = None):
    nx, ny = len(x), len(y)
    hx, hy = 1.0 / nx, 1.0 / ny
    if nq is None:
        nq = max(2 * degree + 5, 10)
    nodes, weights = np.polynomial.legendre.leggauss(nq)
    phi = _basis_at(nodes, degree)
    xq = x[:, None, None, None] + 0.5 * hx * nodes[None, None, :, None]
    yq = y[None, :, None, None] + 0.5 * hy * nodes[None, None, None, :]
    field = np.einsum("xykl,qk,rl->xyqr", coeff, phi, phi, optimize=True)
    return xq, yq, field, weights


def exact_heat(x, y, t: float, sigma0: float = 0.1):
    sigma2 = sigma0**2 + 2.0 * t
    r2 = (np.asarray(x) - 0.5) ** 2 + (np.asarray(y) - 0.5) ** 2
    return (sigma0**2 / sigma2) * np.exp(-r2 / (2.0 * sigma2))


def solve_periodic_heat(
    *,
    nx: int = 32,
    ny: int = 32,
    degree: int = 2,
    final_time: float = 0.1,
    nsteps: int = 80,
    theta: float = 0.5,
    penalty: float = 20.0,
) -> PeriodicHeatResult:
    """Solve u_t=Laplacian(u) with periodic SIPG and theta stepping."""
    if nsteps < 1 or not 0.5 <= theta <= 1.0:
        raise ValueError("require nsteps>=1 and theta in [0.5,1]")
    stiffness, mass, _ = assemble_periodic_sipg(nx, ny, degree, penalty)
    hx, hy = 1.0 / nx, 1.0 / ny
    x = (np.arange(nx) + 0.5) * hx
    y = (np.arange(ny) + 0.5) * hy
    coeff = project_initial(lambda xq, yq: exact_heat(xq, yq, 0.0), x, y, degree)
    mass_initial = float(np.sum(coeff[:, :, 0, 0]) * hx * hy)
    dt = final_time / nsteps
    system = diags(mass, format="csc") + theta * dt * stiffness.tocsc()
    factor = splu(system)
    state = coeff.reshape(-1)
    mass_sparse = diags(mass, format="csr")
    for _ in range(nsteps):
        rhs = mass_sparse @ state - (1.0 - theta) * dt * (stiffness @ state)
        state = factor.solve(rhs)
    coeff = state.reshape(nx, ny, degree + 1, degree + 1)
    mass_final = float(np.sum(coeff[:, :, 0, 0]) * hx * hy)
    return PeriodicHeatResult(
        coeff=coeff,
        x=x,
        y=y,
        degree=degree,
        nx=nx,
        ny=ny,
        mass_initial=mass_initial,
        mass_final=mass_final,
        nsteps=nsteps,
        dt=dt,
        stiffness_nnz=int(stiffness.nnz),
    )


def heat_metrics(result: PeriodicHeatResult, t: float = 0.1) -> dict:
    xq, yq, numerical, weights = reconstruct(result.coeff, result.x, result.y, result.degree)
    reference = exact_heat(xq, yq, t)
    w2 = weights[None, None, :, None] * weights[None, None, None, :]
    scale = 0.25 / (result.nx * result.ny)
    absolute = float(np.sqrt(scale * np.sum(w2 * (numerical - reference) ** 2)))
    norm = float(np.sqrt(scale * np.sum(w2 * reference**2)))
    return {
        "absolute_l2": absolute,
        "reference_l2": norm,
        "relative_l2": absolute / norm,
        "mass_initial": result.mass_initial,
        "mass_final": result.mass_final,
        "mass_relative_drift": abs(result.mass_final - result.mass_initial) / abs(result.mass_initial),
        "peak_exact": float(exact_heat(0.5, 0.5, t)),
        "nsteps": result.nsteps,
        "dt": result.dt,
        "stiffness_nnz": result.stiffness_nnz,
    }


def assemble_dirichlet_sipg(nx: int, ny: int, degree: int, penalty: float = 20.0):
    """Assemble homogeneous-Dirichlet SIPG stiffness on the unit square."""
    if nx < 2 or ny < 2:
        raise ValueError("Dirichlet assembly requires at least two cells per axis")
    op = _legendre(degree)
    phi = torch.from_numpy(op["phi"])
    weights = torch.from_numpy(op["weights"])
    left = torch.from_numpy(op["left"])
    right = torch.from_numpy(op["right"])
    dleft = torch.from_numpy(op["dleft"])
    dright = torch.from_numpy(op["dright"])
    modes = degree + 1
    local = modes * modes
    hx, hy = 1.0 / nx, 1.0 / ny
    volume_x = (hy / hx) * np.einsum("ki,lj->klij", op["stiffness"], op["mass"])
    volume_y = (hx / hy) * np.einsum("ki,lj->klij", op["mass"], op["stiffness"])
    volume = (volume_x + volume_y).reshape(local, local)
    face_x = interior_face_operator(
        phi, weights, left, right, dleft, dright, "x", hx, 0.5 * hy, penalty, modes
    ).numpy()
    face_y = interior_face_operator(
        phi, weights, left, right, dleft, dright, "y", hy, 0.5 * hx, penalty, modes
    ).numpy()
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    data: list[np.ndarray] = []

    def dofs(ix: int, iy: int) -> np.ndarray:
        return (ix * ny + iy) * local + np.arange(local)

    def add_block(ids: np.ndarray, block: np.ndarray) -> None:
        rows.append(np.repeat(ids, ids.size))
        cols.append(np.tile(ids, ids.size))
        data.append(block.reshape(-1))

    for ix in range(nx):
        for iy in range(ny):
            add_block(dofs(ix, iy), volume)
    for ix in range(nx - 1):
        for iy in range(ny):
            add_block(np.concatenate((dofs(ix, iy), dofs(ix + 1, iy))), face_x)
    for iy in range(ny - 1):
        for ix in range(nx):
            add_block(np.concatenate((dofs(ix, iy), dofs(ix, iy + 1))), face_y)

    sides = (
        ("left", "x", 0.0, 0, left, dleft, -1.0, hx, 0.5 * hy),
        ("right", "x", 1.0, nx - 1, right, dright, 1.0, hx, 0.5 * hy),
        ("bottom", "y", 0.0, 0, left, dleft, -1.0, hy, 0.5 * hx),
        ("top", "y", 1.0, ny - 1, right, dright, 1.0, hy, 0.5 * hx),
    )
    boundary_derivatives = {}
    for side, axis, position, index, endpoint, derivative_endpoint, outward, h_normal, measure in sides:
        block, trace = dirichlet_face_operator(
            phi, weights, endpoint, derivative_endpoint, axis, outward, h_normal, measure, penalty, modes
        )
        block = block.numpy()
        trace = trace.numpy()
        # Recover the normal-derivative trace from the same committed helper.
        from tensordg.poisson_2d import _face_basis
        _, derivative = _face_basis(
            phi, endpoint, derivative_endpoint, axis, 2.0 / h_normal, outward
        )
        boundary_derivatives[side] = (axis, position, index, measure, trace, derivative.numpy(), penalty * modes * modes / h_normal)
        for line in range(ny if axis == "x" else nx):
            ix, iy = (index, line) if axis == "x" else (line, index)
            add_block(dofs(ix, iy), block)

    ndof = nx * ny * local
    matrix = coo_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(ndof, ndof),
    ).tocsr()
    matrix.sum_duplicates()
    local_mass = hx * hy * np.outer(1.0 / (2 * np.arange(modes) + 1), 1.0 / (2 * np.arange(modes) + 1))
    mass = np.tile(local_mass.reshape(-1), nx * ny)
    return matrix, mass, op, boundary_derivatives


def dirichlet_heat_load(nx: int, ny: int, degree: int, op, boundary_derivatives, t: float) -> np.ndarray:
    """Weak boundary load int g * d(v)/dn for the exact heat trace."""
    hx, hy = 1.0 / nx, 1.0 / ny
    x = (np.arange(nx) + 0.5) * hx
    y = (np.arange(ny) + 0.5) * hy
    nodes, weights = op["nodes"], op["weights"]
    local = (degree + 1) ** 2
    load = np.zeros((nx, ny, local))
    for side, (axis, position, index, measure, trace, derivative, penalty_scale) in boundary_derivatives.items():
        if axis == "x":
            tangential = y[:, None] + 0.5 * hy * nodes[None, :]
            g = exact_heat(position, tangential, t)
            block = measure * (-np.einsum("q,yq,ql->yl", weights, g, derivative) + penalty_scale * np.einsum("q,yq,ql->yl", weights, g, trace))
            load[index, :, :] += block
        else:
            tangential = x[:, None] + 0.5 * hx * nodes[None, :]
            g = exact_heat(tangential, position, t)
            block = measure * (-np.einsum("q,xq,ql->xl", weights, g, derivative) + penalty_scale * np.einsum("q,xq,ql->xl", weights, g, trace))
            load[:, index, :] += block
    return load.reshape(-1)


def solve_dirichlet_heat(
    *,
    nx: int = 32,
    ny: int = 32,
    degree: int = 2,
    final_time: float = 0.1,
    nsteps: int = 80,
    theta: float = 0.5,
    penalty: float = 20.0,
) -> PeriodicHeatResult:
    """Solve the exact heat-kernel boundary-value problem on the unit square.

    The supplied free-space heat kernel is not periodic.  Therefore the
    physically consistent unit-square closure is time-dependent Dirichlet data
    equal to the exact trace, not a periodic or zero-flux closure.
    """
    if nsteps < 1 or not 0.5 <= theta <= 1.0:
        raise ValueError("require nsteps>=1 and theta in [0.5,1]")
    stiffness, mass, op, boundary = assemble_dirichlet_sipg(nx, ny, degree, penalty)
    hx, hy = 1.0 / nx, 1.0 / ny
    x = (np.arange(nx) + 0.5) * hx
    y = (np.arange(ny) + 0.5) * hy
    coeff = project_initial(lambda xq, yq: exact_heat(xq, yq, 0.0), x, y, degree)
    mass_initial = float(np.sum(coeff[:, :, 0, 0]) * hx * hy)
    dt = final_time / nsteps
    system = diags(mass, format="csc") + theta * dt * stiffness.tocsc()
    factor = splu(system)
    state = coeff.reshape(-1)
    mass_sparse = diags(mass, format="csr")
    for step in range(nsteps):
        t0 = step * dt
        t1 = (step + 1) * dt
        b0 = dirichlet_heat_load(nx, ny, degree, op, boundary, t0)
        b1 = dirichlet_heat_load(nx, ny, degree, op, boundary, t1)
        rhs = mass_sparse @ state - (1.0 - theta) * dt * (stiffness @ state)
        rhs += dt * ((1.0 - theta) * b0 + theta * b1)
        state = factor.solve(rhs)
    coeff = state.reshape(nx, ny, degree + 1, degree + 1)
    mass_final = float(np.sum(coeff[:, :, 0, 0]) * hx * hy)
    return PeriodicHeatResult(
        coeff=coeff, x=x, y=y, degree=degree, nx=nx, ny=ny,
        mass_initial=mass_initial, mass_final=mass_final,
        nsteps=nsteps, dt=dt, stiffness_nnz=int(stiffness.nnz),
    )
