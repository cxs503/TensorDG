"""Fast propagation of the R19 *discrete* constant-velocity DG map, CPU FP64.

Uniform runs use two discrete Fourier axes. Nonuniform strips admit only the y
transform. No exact continuum solution is used to advance either state.
"""

from __future__ import annotations

import math
import numpy as np
import torch

from .ader_stripes import Strips, _lift_x

EPS = 32 * np.finfo(float).eps


def _blocks(grid, h, dt):
    """Probe the predictor on the 16 unit modal vectors, in row convention."""
    eye = torch.eye(16, dtype=torch.float64).reshape(16, 1, 4, 4)
    jets = grid._coeff(eye, torch.full((16,), h, dtype=eye.dtype), dt)
    q = grid._avg(jets)[:, 0].numpy()
    weight = grid.scale.numpy()
    sign = grid.left.numpy()
    vol = grid.volume.numpy()
    ax, ay = grid.velocity
    sx, sy = dt * ax / h * weight, dt * ay * grid.n * weight
    b = np.eye(16).reshape(16, 4, 4)
    b += (vol @ q - q.sum(1)[:, None, :]) * sx[:, None]
    b += (q @ vol.T - q.sum(2)[:, :, None]) * sy
    by = (q.sum(2)[:, :, None] * (sy * sign)).reshape(16, 16)
    receive = ((sx * sign)[None, :, None] * np.eye(4)[:, None, :]).reshape(4, 16)
    halves = [grid._avg(jets, j / 2, (j + 1) / 2)[:, 0].sum(1).numpy() for j in (0, 1)]
    return b.reshape(16, 16), by, q.sum(1), receive, halves


def _keep(x, trim):
    size = np.linalg.norm(x, axis=-1)
    if not trim:
        return np.ones_like(size, dtype=bool)
    # A posteriori check on discarded spectral norm, independent of the waveform.
    active = size > EPS * size.max()
    if np.linalg.norm(size[~active]) > 4 * EPS * np.linalg.norm(size):
        active[:] = True
    return active


def uniform(grid, u, dt, count, trim=True):
    """Apply the block symbol to actual initial DG modes, including the zero mode."""
    grid._check(u, dt, False)
    if len(grid.c) and len(grid.f):
        raise ValueError("nonuniform x axis")
    if type(count) is not int or count < 0 or u.requires_grad or not torch.isfinite(u).all():
        raise ValueError("require finite detached input and a nonnegative step count")
    nx, ny = grid.nx, grid.n
    b, y, r, receive, _ = _blocks(grid, 1 / nx, dt)
    z = np.fft.rfft2(u.numpy().reshape(nx, ny, 16), axes=(0, 1))
    i, j = np.where(_keep(z, trim))
    out = np.zeros_like(z)
    for start in range(0, len(i), 128):
        a, c = i[start : start + 128], j[start : start + 128]
        symbol = (
            b
            + np.exp(-2j * np.pi * a / nx)[:, None, None] * (r @ receive)
            + np.exp(-2j * np.pi * c / ny)[:, None, None] * y
        )
        out[a, c] = (z[a, c, None, :] @ np.linalg.matrix_power(symbol, count))[:, 0]
    result = np.fft.irfft2(out, s=(nx, ny), axes=(0, 1))
    return torch.from_numpy(result.copy()).reshape_as(u), len(i)


def _mixed(grid, u, steps, dt, local, trim):
    c, f = grid.c.numpy(), grid.f.numpy()
    z = np.fft.rfft(u.numpy().reshape(grid.nx, grid.n, 16), axis=1).transpose(1, 0, 2)
    ids = np.where(_keep(z.reshape(len(z), -1), trim))[0]
    phase = np.exp(-2j * np.pi * ids / grid.n)[:, None, None]
    bc, yc, rc, ic, halves = _blocks(grid, 1 / grid.n, dt)
    bf, yf, rf, iff, _ = _blocks(grid, 0.5 / grid.n, dt / (2 if local else 1))
    mc, mf = bc + phase * yc, bf + phase * yf
    coarse = z[ids][:, c].copy()
    fine = z[ids][:, f].copy()
    faces = np.empty((len(ids), grid.nx, 4), dtype=z.dtype)
    for _ in range(steps):
        ledger = 0.0
        for face in halves if local else [rc]:
            faces[:, c] = coarse @ face
            faces[:, f] = fine @ rf
            fine = fine @ mf + faces[:, f - 1] @ iff
            ledger = ledger + faces[:, c - 1]
        coarse = coarse @ mc + (ledger * (0.5 if local else 1.0)) @ ic
    z.fill(0.0)
    z[ids[:, None], c] = coarse
    z[ids[:, None], f] = fine
    out = np.fft.irfft(z.transpose(1, 0, 2), n=grid.n, axis=1)
    return torch.from_numpy(out.copy()).reshape_as(u), len(ids)


def solve(grid, final, local=True, initial=None, trim=True):
    if not 0 < final < math.inf:
        raise ValueError("invalid time")
    u = grid.project() if initial is None else initial
    steps = math.ceil(final / grid.max_dt)
    repeat = 2 if len(grid.f) and (not local or not len(grid.c)) else 1
    dt = final / (steps * repeat)
    grid._check(u, dt, local)
    if u.requires_grad or not torch.isfinite(u).all():
        raise ValueError("use native step for differentiable states")
    if not len(grid.f) or not len(grid.c):
        v, active = uniform(grid, u, dt, steps * repeat, trim)
    else:
        v, active = _mixed(grid, u, steps * repeat, dt, local, trim)
    drift = abs(float(grid.mass(v) - grid.mass(u)))
    if not torch.isfinite(v).all() or drift > 2e-12:
        raise ArithmeticError("invalid end state")
    return v, dict(active=active, steps=steps, terminal_mass=drift)


def _advance_operator(grid, dt):
    b, y, r, receive, _ = _blocks(grid, 1 / grid.nx, dt)
    a, b, c = [torch.from_numpy(z) for z in (r @ receive, b, y)]

    def advance(field):
        u = field.reshape(grid.nx, grid.n, 16)
        return (u @ b + u.roll(1, 0) @ a + u.roll(1, 1) @ c).reshape_as(field)

    return advance


def choose(n, final, center=(0.66, 0.45), width=0.07, velocity=(0.85, 0.55), window=4, trim=True):
    """Jump to the R19 cut, then differentiate the equivalent last k real-space blocks."""
    if type(window) is not int or window < 1 or not 0 < final < math.inf:
        raise ValueError("invalid window or time")
    a = Strips(n, (), velocity)
    b = Strips(n, tuple(range(n)), velocity)
    s = 2 * math.ceil(final / a.max_dt)
    k = min(s, window)
    dt = final / s
    x, na = uniform(a, a.project(), dt, s - k, trim)
    y, nb = uniform(b, b.project(), dt, s - k, trim)
    step_a, step_b = _advance_operator(a, dt), _advance_operator(b, dt)
    low = [_lift_x(x)]
    for _ in range(k):
        x = step_a(x)
        low.append(_lift_x(x))
    w = b.kernel(center, width)
    with torch.enable_grad():
        high = [y.requires_grad_(True)]
        for _ in range(k):
            high.append(step_b(high[-1]))
        value = (high[-1] * w).sum()
        z = torch.autograd.grad(value, high)

    def group(t):
        return t.reshape(n, -1).sum(1)

    with torch.no_grad():
        target = a.kernel(center, width) * x
        transfer = group(w * low[-1]) - group(target)
        carry = group(z[0] * (y - low[0]))
        net = transfer + carry
        weights = transfer.abs() + carry.abs()
        for j in range(k):
            term = group(z[j + 1] * (step_b(low[j]) - low[j + 1]))
            net += term
            weights += term.abs()
        residual = float(value - target.sum() - net.sum())
        if not abs(residual) < 2e-12:
            raise ArithmeticError("attribution failed")
        ids = sorted(range(n), key=lambda j: -float(weights[j]))[: max(1, n // 4)]
        return dict(
            strips=sorted(ids),
            weights=weights.tolist(),
            residual=residual,
            harmonics=[na, nb],
            tape_steps=k,
        )
