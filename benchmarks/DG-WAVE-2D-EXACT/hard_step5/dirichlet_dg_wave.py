"""Isolated second-order SIPG solver for the Hard H6 Step5 wave audit.

The committed acoustic driver diverges with Dirichlet faces.  This module keeps
the same modal Legendre space and committed SIPG face operators, but evolves the
equivalent second-order equation u_tt = Laplacian(u) with RK4.  It is an opt-in
hard_step5 module and does not alter the committed acoustic solver.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
from scipy.sparse import coo_matrix, diags

from tensordg.poisson_2d import _operators, interior_face_operator, dirichlet_face_operator


@dataclass
class DirichletWaveResult:
    snapshots: dict[float, np.ndarray]
    x: np.ndarray
    y: np.ndarray
    degree: int
    nx: int
    ny: int
    n_steps: int
    dt_last: float
    stiffness_nnz: int
    energies: dict[float, float]


def _legendre(degree: int):
    nodes, weights, phi, mass, stiffness, left, right, dleft, dright = _operators(
        degree, torch.device("cpu"), torch.float64
    )
    return {
        "nodes": nodes.numpy(), "weights": weights.numpy(), "phi": phi.numpy(),
        "mass": mass.numpy(), "stiffness": stiffness.numpy(),
        "left": left.numpy(), "right": right.numpy(),
        "dleft": dleft.numpy(), "dright": dright.numpy(),
    }


def _basis_at(nodes: np.ndarray, degree: int) -> np.ndarray:
    return np.stack(
        [np.polynomial.legendre.legval(nodes, np.eye(degree + 1)[k]) for k in range(degree + 1)],
        axis=1,
    )


def assemble_dirichlet_sipg(nx: int, ny: int, degree: int, penalty: float = 20.0):
    """Assemble the homogeneous-Dirichlet SIPG stiffness for -Laplacian."""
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
        ("left", "x", 0, left, dleft, -1.0, hx, 0.5 * hy),
        ("right", "x", nx - 1, right, dright, 1.0, hx, 0.5 * hy),
        ("bottom", "y", 0, left, dleft, -1.0, hy, 0.5 * hx),
        ("top", "y", ny - 1, right, dright, 1.0, hy, 0.5 * hx),
    )
    for _side, axis, index, endpoint, derivative_endpoint, outward, h_normal, measure in sides:
        block, _ = dirichlet_face_operator(
            phi, weights, endpoint, derivative_endpoint, axis, outward, h_normal, measure, penalty, modes
        )
        block = block.numpy()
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
    return matrix, mass, op


def project_initial(values, x: np.ndarray, y: np.ndarray, degree: int, nq: int | None = None) -> np.ndarray:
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


def exact_wave(x, y, t: float):
    return np.sin(np.pi * np.asarray(x)) * np.sin(np.pi * np.asarray(y)) * np.cos(np.sqrt(2.0) * np.pi * t)


def _energy(u: np.ndarray, v: np.ndarray, mass: np.ndarray, stiffness) -> float:
    return float(0.5 * np.dot(mass * v, v) + 0.5 * np.dot(u, stiffness @ u))


def wave_metrics(result: DirichletWaveResult, t: float, initial_norm: float | None = None) -> dict:
    coeff = result.snapshots[t]
    xq, yq, numerical, weights = reconstruct(coeff, result.x, result.y, result.degree)
    reference = exact_wave(xq, yq, t)
    w2 = weights[None, None, :, None] * weights[None, None, None, :]
    scale = 0.25 / (result.nx * result.ny)
    absolute = float(np.sqrt(scale * np.sum(w2 * (numerical - reference) ** 2)))
    norm = float(np.sqrt(scale * np.sum(w2 * reference**2)))
    if initial_norm is None:
        c0 = result.snapshots[0.0]
        _, _, initial, _ = reconstruct(c0, result.x, result.y, result.degree)
        initial_norm = float(np.sqrt(scale * np.sum(w2 * initial**2)))
    return {
        "absolute_l2": absolute,
        "reference_l2": norm,
        "relative_l2": absolute / norm if norm > 1e-12 else None,
        "initial_normalized_l2": absolute / initial_norm,
        "energy": result.energies[t],
        "energy_relative_drift": abs(result.energies[t] - result.energies[0.0]) / abs(result.energies[0.0]),
    }


def solve_dirichlet_wave_irk4(
    *,
    nx: int = 32,
    ny: int = 32,
    degree: int = 2,
    final_time: float = 1.0,
    snapshot_times: Iterable[float] = (1.0 / (2.0 * np.sqrt(2.0)), 1.0 / np.sqrt(2.0), 1.0),
    steps_per_unit: int = 800,
    penalty: float = 20.0,
) -> DirichletWaveResult:
    """Fourth-order two-stage Gauss--Legendre implicit RK on SIPG wave.

    This is the A-stable RK4 counterpart used because the explicit RK4 stability
    limit of the SIPG penalty term is far below the accuracy requirement at
    32x32 P2.  The method is still a two-stage, fourth-order Runge--Kutta method.
    """
    from scipy.sparse import bmat
    from scipy.sparse.linalg import splu

    if steps_per_unit < 1:
        raise ValueError("steps_per_unit must be positive")
    stiffness, mass, _ = assemble_dirichlet_sipg(nx, ny, degree, penalty)
    hx, hy = 1.0 / nx, 1.0 / ny
    x = (np.arange(nx) + 0.5) * hx
    y = (np.arange(ny) + 0.5) * hy
    u = project_initial(lambda xq, yq: np.sin(np.pi * xq) * np.sin(np.pi * yq), x, y, degree).reshape(-1)
    v = np.zeros_like(u)
    targets = sorted({float(t) for t in snapshot_times} | {float(final_time)})
    if targets[0] < 0 or targets[-1] > final_time + 1e-14:
        raise ValueError("snapshot times must lie in [0, final_time]")
    snapshots = {0.0: u.reshape(nx, ny, degree + 1, degree + 1).copy()}
    energies = {0.0: _energy(u, v, mass, stiffness)}
    mass_sparse = diags(mass, format="csr")
    s = np.sqrt(3.0) / 6.0
    a = np.array([[0.25, 0.25 - s], [0.25 + s, 0.25]])
    a2 = a @ a
    c = 0.5 * a.sum(axis=0)
    current = 0.0
    total_steps = 0
    dt_last = 0.0
    for target in targets:
        duration = target - current
        if duration <= 1e-15:
            snapshots[target] = u.reshape(nx, ny, degree + 1, degree + 1).copy()
            energies[target] = _energy(u, v, mass, stiffness)
            continue
        nsteps = max(1, int(np.ceil(duration * steps_per_unit)))
        dt = duration / nsteps
        kdt = dt * dt * stiffness
        block = bmat(
            [
                [mass_sparse + a2[0, 0] * kdt, a2[0, 1] * kdt],
                [a2[1, 0] * kdt, mass_sparse + a2[1, 1] * kdt],
            ],
            format="csc",
        )
        factor = splu(block)
        for _ in range(nsteps):
            rhs = np.concatenate((mass * u + 0.5 * dt * mass * v,
                                  mass * u + 0.5 * dt * mass * v))
            stages = factor.solve(rhs)
            u1, u2 = stages[: u.size], stages[u.size :]
            du = -dt * dt * (stiffness @ (c[0] * u1 + c[1] * u2)) / mass
            dv = -0.5 * dt * (stiffness @ (u1 + u2)) / mass
            u = u + dt * v + du
            v = v + dv
        current = target
        total_steps += nsteps
        dt_last = dt
        snapshots[target] = u.reshape(nx, ny, degree + 1, degree + 1).copy()
        energies[target] = _energy(u, v, mass, stiffness)
    return DirichletWaveResult(
        snapshots=snapshots, x=x, y=y, degree=degree, nx=nx, ny=ny,
        n_steps=total_steps, dt_last=dt_last, stiffness_nnz=int(stiffness.nnz), energies=energies,
    )
