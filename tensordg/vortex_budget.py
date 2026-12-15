"""Physical two-dimensional Euler gate with local hp and temporal adaptation.

Smooth periodic isentropic vortices only. Shares the TensorDG HLLC traces and
physical fluxes. Indicators compare nested *discrete* solutions, without a
continuum reference. Changes to the decision tree are outside the gradient.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from . import euler_dg_2d as dg
from .euler_2d import vortex_primitive
from .goal_ader import mark, bisect

DT = torch.float64
L = 12.0


@dataclass(frozen=True)
class Flow:
    velocity: tuple[float, float] = (0.75, 0.55)
    strength: float = 3.0
    time: float = 0.05
    center: tuple[float, float] = (0.42, -0.33)
    width: float = 0.48

    def __post_init__(self):
        if not (
            len(self.velocity) == len(self.center) == 2
            and 0 < self.time <= 1
            and 0 < self.strength <= 5
            and 0.25 <= self.width <= 1.5
            and all(abs(u) <= 1 for u in self.velocity)
            and all(abs(x) < 4 for x in self.center)
        ):
            raise ValueError("smooth vortex parameter domain")


@dataclass(frozen=True)
class Plan:
    x: tuple[float, ...]
    y: tuple[float, ...]
    degrees: tuple[tuple[int, ...], ...]
    steps: int
    order: int

    def __post_init__(self):
        for edges in (self.x, self.y):
            if (
                len(edges) < 3
                or edges[0] != -6
                or edges[-1] != 6
                or any(not a < b for a, b in zip(edges, edges[1:]))
            ):
                raise ValueError("periodic mesh")
        if (
            len(self.degrees) != len(self.x) - 1
            or any(
                len(row) != len(self.y) - 1 or any(v not in (1, 2, 3) for v in row)
                for row in self.degrees
            )
            or type(self.steps) is not int
            or self.steps < 1
            or self.order not in (2, 3, 4)
        ):
            raise ValueError("invalid degrees or time schedule")

    @property
    def shape(self):
        return len(self.x) - 1, len(self.y) - 1

    @property
    def dof(self):
        return sum(4 * (p + 1) ** 2 for row in self.degrees for p in row)


def minimum(x, y, t):
    # Conservative envelope for the stated data. Cell wave speeds checked separately.
    return math.ceil(t * 7 * 3.8 * sum(1 / min(np.diff(z)) for z in (x, y)) / 0.42)


def uniform(flow, n=8, p=3, q=4):
    e = tuple(float(x) for x in np.linspace(-6.0, 6.0, n + 1))
    return Plan(e, e, ((p,) * n,) * n, minimum(e, e, flow.time), q)


class Mesh:
    """Tensor-product Legendre modes, padded within each mesh, conservative projection."""

    def __init__(self, flow, plan, raised=False):
        self.plan, self.flow = plan, flow
        if plan.steps < minimum(plan.x, plan.y, flow.time):
            raise ValueError("CFL")
        deg = torch.tensor(plan.degrees)
        if raised:
            deg = torch.full_like(deg, 4)
        p = int(deg.max())
        self.m = p + 1
        z, w, b, db, s = dg.legendre_operators(p, max(p + 2, 5))
        self.w, self.b, self.s = w, b, s
        self.dx, self.dy = [torch.tensor(e, dtype=DT).diff() for e in (plan.x, plan.y)]
        self.area = self.dx[:, None] * self.dy[None, :]
        self.mass_scale = torch.outer(
            2 * torch.arange(p + 1, dtype=DT) + 1, 2 * torch.arange(p + 1, dtype=DT) + 1
        )
        self.mask = (
            torch.maximum(torch.arange(p + 1)[:, None], torch.arange(p + 1)) <= deg[..., None, None]
        )[..., None]
        self.b2 = torch.kron(b, b)
        self.wx = torch.kron(w[:, None] * db, w[:, None] * b)
        self.wy = torch.kron(w[:, None] * b, w[:, None] * db)
        xyz = []
        for edges, h in zip((plan.x, plan.y), (self.dx, self.dy)):
            xyz.append(torch.tensor(edges[:-1], dtype=DT)[:, None] + 0.5 * h[:, None] * (1 + z))
        x, y = xyz[0][:, None, :, None], xyz[1][None, :, None, :]
        V = dg._conservative(
            *vortex_primitive(
                x, y, time=0.0, strength=flow.strength, background_velocity=flow.velocity, period=L
            )
        )
        K = torch.exp(
            -0.5 * ((x - flow.center[0]) ** 2 + (y - flow.center[1]) ** 2) / flow.width**2
        )
        K = K / (2 * math.pi * flow.width**2)
        wxb = w[:, None] * b
        proj = torch.kron(wxb, wxb).T
        self.initial = (
            self.mask * self.unflat(proj @ V.flatten(2, 3)) * self.mass_scale[..., None] / 4
        )
        self.kernel = (
            self.unflat(proj @ K.flatten(2, 3)[..., None])[..., 0] * self.area[:, :, None, None] / 4
        )
        self.min_rho = self.min_p = math.inf
        self.max_cfl = 0.0

    def unflat(self, v):
        return v.reshape(*self.plan.shape, self.m, self.m, v.shape[-1])

    def observe(self, v):
        return (v[..., 0] * self.kernel).sum()

    def integrals(self, v):
        return (self.area[..., None] * v[:, :, 0, 0, :]).sum((0, 1))

    def check(self, points, dt):
        with torch.no_grad():
            rho = points[..., 0]
            press = dg._pressure(points)
            low_r, low_p = float(rho.min()), float(press.min())
            if not (low_r > 0 and low_p > 0 and torch.isfinite(points).all()):
                raise ArithmeticError("nonphysical Euler state")
            self.min_rho = min(self.min_rho, low_r)
            self.min_p = min(self.min_p, low_p)
            if dt:
                cs = (1.4 * press / rho).sqrt()
                sx = points[..., 1].abs() / rho + cs
                sy = points[..., 2].abs() / rho + cs
                ratio = (
                    dt
                    * (2 * self.m - 1)
                    * float((sx / self.dx[:, None, None] + sy / self.dy[None, :, None]).max())
                )
                self.max_cfl = max(self.max_cfl, ratio)
                if ratio > 0.5:
                    raise ArithmeticError("measured CFL outside benchmark")

    def rhs(self, u, dt=None):
        values = self.b2 @ u.flatten(2, 3)
        if dt is not None:
            self.check(values, dt)
        target = 0.0
        for a, B in enumerate((self.wx, self.wy)):
            volume = self.unflat(B.T @ dg._physical_flux(values, a))
            right, left = dg._axis_fluxes(u, self.b, self.s, self.w, True, a)
            if dt is not None:
                with torch.no_grad():
                    for face in dg._traces(u, self.b, self.s, a):
                        self.check(face, 0.0)
            if a == 0:
                rhs = volume - right.unsqueeze(2) + left.unsqueeze(2) * self.s[:, None, None]
                target = target + rhs / self.dx[:, None, None, None, None]
            else:
                rhs = volume - right.unsqueeze(3) + left.unsqueeze(3) * self.s[:, None]
                target = target + rhs / self.dy[None, :, None, None, None]
        return target * (0.5 * self.mass_scale[..., None]) * self.mask

    def step(self, u, dt, order):
        if order not in (2, 3, 4) or not dt > 0:
            raise ValueError("bad step")
        k1 = self.rhs(u, dt)
        if order == 2:
            return u + 0.5 * dt * (k1 + self.rhs(u + dt * k1, dt))
        if order == 3:
            a = u + dt * k1
            b = 0.75 * u + 0.25 * (a + dt * self.rhs(a, dt))
            return u / 3 + (2 / 3) * (b + dt * self.rhs(b, dt))
        k2 = self.rhs(u + 0.5 * dt * k1, dt)
        k3 = self.rhs(u + 0.5 * dt * k2, dt)
        k4 = self.rhs(u + dt * k3, dt)
        return u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    @torch.no_grad()
    def evolve(self, steps, order):
        u = self.initial
        moment = self.integrals(u)
        drift = torch.zeros_like(moment)
        for _ in range(steps):
            prev = u
            u = self.step(prev, self.flow.time / steps, order)
            drift = torch.maximum(drift, (self.integrals(u) - moment).abs())
        self.check(self.b2 @ u.flatten(2, 3), 0.0)
        if float(drift.max()) > 2e-10:
            raise ArithmeticError("Euler integral drift")
        return u, prev, drift


def lift(u, m):
    d = m - u.shape[2]
    if d < 0:
        raise ValueError("restriction not requested")
    return torch.nn.functional.pad(u, (0, 0, 0, d, 0, d))


def defects(grid, v):
    # Root-mean-square over area and all four conservative components.
    density = (v.square() / grid.mass_scale[..., None]).sum((2, 3, 4)) * grid.area / (4 * L**2)
    return float(density.sum().sqrt()), density


def gradient(mesh, prev, dt):
    if torch.is_inference_mode_enabled():
        raise ValueError("enable reverse AD")
    with torch.enable_grad():
        x = prev.detach().requires_grad_(True)
        obs = mesh.observe(mesh.step(x, dt, 4))
        return torch.autograd.grad(obs, x)[0]


def compare(flow, plan, goal_tol, field_tol, mode):
    base = Mesh(flow, plan)
    raised = Mesh(flow, plan, raised=True)
    s = plan.steps
    u, _, du = base.evolve(s, plan.order)
    h, hprev, dh = base.evolve(2 * s, 4)
    v, vprev, dv = raised.evolve(2 * s, 4)
    a, b, c = map(float, (base.observe(u), base.observe(h), raised.observe(v)))
    time_norm, _ = defects(base, h - u)
    space_norm, density = defects(raised, v - lift(h, 5))
    tg, sg = abs(b - a), abs(c - b)
    time = max(tg / goal_tol, time_norm / field_tol)
    space = max(sg / goal_tol, space_norm / field_tol)
    gate = max(2 * (tg + sg) / goal_tol, 2 * (time_norm + space_norm) / field_tol)
    if not math.isfinite(gate):
        raise ArithmeticError("bad gate")
    rec = dict(
        x=plan.x,
        y=plan.y,
        p=plan.degrees,
        q=plan.order,
        steps=s,
        dof=plan.dof,
        values=[a, b, c],
        field_parts=[time_norm, space_norm],
        gate=gate,
        drift=torch.stack((du, dh, dv)).max(0).values.tolist(),
        min_rho=min(base.min_rho, raised.min_rho),
        min_p=min(base.min_p, raised.min_p),
        max_cfl=max(base.max_cfl, raised.max_cfl),
        reverse=False,
        rhs_calls=s * (plan.order + 16),
        importance=[time, space],
    )
    if gate <= 1 or mode == "uniform":
        return base, u, rec, None
    scores = density / (density.sum() + 1e-30)
    if mode != "modal":
        # One-step DWR identity on the enriched state. Resolve the projection defect
        # at the final slab as well as the transported entry discrepancy.
        dt = flow.time / (2 * s)
        adj = gradient(raised, vprev, dt)
        projected = lift(hprev, 5)
        carried = (adj * (vprev - projected)).sum((2, 3, 4))
        defect = raised.step(projected, dt, 4) - lift(h, 5)
        pair = (raised.kernel * defect[..., 0]).sum((2, 3))
        terminal = (raised.kernel * lift(h, 5)[..., 0]).sum((2, 3)) - (base.kernel * h[..., 0]).sum(
            (2, 3)
        )
        weights = carried.abs() + pair.abs() + terminal.abs()
        rec.update(
            reverse=True,
            remainder=float((c - b) - (carried + pair + terminal).sum()),
            rhs_calls=rec["rhs_calls"] + 8,
        )
        scores = scores + weights / (weights.sum() + 1e-30)
    return base, u, rec, scores


def _marginal(ids, scores):
    return [j for i in range(len(scores)) for j in [i] * (1 + int(i in ids))]


def change(plan, flow, rec, scores, mode, limits):
    nx, ny = plan.shape
    a, b = rec["importance"]
    pool = []

    def offer(label, x, y, p, s, q, gain):
        if len(x) - 1 > limits[0] or len(y) - 1 > limits[0] or s > limits[1] or gain <= 0:
            return
        next_plan = Plan(tuple(x), tuple(y), tuple(tuple(row) for row in p), s, q)
        # The hot loop is padded to the highest active degree, not the DOF count.
        m = max(map(max, p)) + 1
        work = (len(x) - 1) * (len(y) - 1) * s * ((q + 8) * m * m + 8 * 25)
        pool.append((gain / work, label, next_plan, gain, work))

    x, y, p, s, q = plan.x, plan.y, plan.degrees, plan.steps, plan.order
    if mode == "uniform":
        ix, iy = list(range(nx)), list(range(ny))
        share = 1.0
    else:
        ix = mark(scores.sum(1).tolist(), 0.65)
        iy = mark(scores.sum(0).tolist(), 0.65)
        chosen = mark(scores.flatten().tolist(), 0.85)
        share = float(scores.flatten()[chosen].sum() / scores.sum()) if scores.sum() > 0 else 1.0
        ranks = [(j // ny, j % ny) for j in chosen if p[j // ny][j % ny] < 3]
        if ranks:
            new = [list(row) for row in p]
            for i, j in ranks:
                new[i][j] += 1
            gain = float(sum(scores[i, j] for i, j in ranks) / (scores.sum() + 1.0e-30))
            offer("p", x, y, new, s, q, 0.85 * b * gain)
        if q < 4:
            offer("q", x, y, p, s, 4, 0.94 * a)
        offer("dt", x, y, p, 2 * s, q, (1 - 2 ** (-q)) * a)
    xx, yy = bisect(x, ix), bisect(y, iy)
    xx_ids, yy_ids = _marginal(ix, x[:-1]), _marginal(iy, y[:-1])
    new = [[p[i][j] for j in yy_ids] for i in xx_ids]
    new_s = max(s, minimum(xx, yy, flow.time))
    gain = 0.88 * b * share + a * (1 - (s / new_s) ** q)
    offer("h", xx, yy, new, new_s, q, gain)
    pool.sort(key=lambda v: -v[0])
    rec["candidates"] = [[z[1], z[3], z[4]] for z in pool]
    if not pool:
        return None
    rec["action"] = pool[0][1]
    return pool[0][2]


def adapt(
    flow,
    goal_tol,
    field_tol,
    mode="joint",
    *,
    start=8,
    degree=None,
    order=None,
    limits=(48, 128),
    rounds=8,
):
    if (
        mode not in ("joint", "direct", "modal", "uniform")
        or type(rounds) is not int
        or rounds < 1
        or not 0 < goal_tol < math.inf
        or not 0 < field_tol < math.inf
        or start < 3
    ):
        raise ValueError("invalid adaptation request")
    low = mode in ("joint", "modal")
    p = degree if degree is not None else (2 if low else 3)
    q = order if order is not None else (2 if low else 4)
    plan = uniform(flow, start, p, q)
    if start > limits[0] or plan.steps > limits[1]:
        raise ValueError("initial cap")
    hist = []
    status = "ROUND_CAP"
    for i in range(rounds):
        mesh, u, r, weights = compare(flow, plan, goal_tol, field_tol, mode)
        hist.append(r)
        if r["gate"] <= 1:
            status = "ESTIMATED"
            break
        if i + 1 == rounds:
            break
        plan = change(plan, flow, r, weights, mode, limits)
        if plan is None:
            status = "PLAN_CAP"
            break
    return mesh, u, dict(status=status, history=hist)


def preview(flow, goal_tol, field_tol, *, start=8, limits=(48, 128), previews=6, rounds=6):
    """Screen proposals over one interval, then insist on the full common gate.

    One-interval temporal differences are scaled by the number of steps. This
    forecast can fail, so it is never a reason to accept the final observation.
    """
    from dataclasses import replace

    if not (
        goal_tol > 0
        and field_tol > 0
        and math.isfinite(goal_tol + field_tol)
        and rounds > 0
        and previews >= 0
    ):
        raise ValueError("bad preview parameters")
    plan = uniform(flow, start, 2, 2)
    if start > limits[0] or plan.steps > limits[1]:
        raise ValueError("initial cap")
    cheap = []
    for _ in range(previews):
        short = replace(flow, time=flow.time / plan.steps)
        # Request scores for the single-interval model even near the stop point.
        _, _, r, weights = compare(
            short, replace(plan, steps=1), goal_tol / plan.steps, field_tol / plan.steps, "joint"
        )
        a, b = r["importance"]
        r["importance"] = [a, b / plan.steps]
        r["target_steps"] = plan.steps
        cheap.append(r)
        if weights is None or 2 * (a + b / plan.steps) <= 1:
            break
        next_plan = change(plan, flow, r, weights, "joint", limits)
        if next_plan is None:
            break
        plan = next_plan
    history = []
    status = "ROUND_CAP"
    for j in range(rounds):
        mesh, u, r, weights = compare(flow, plan, goal_tol, field_tol, "joint")
        history.append(r)
        if r["gate"] <= 1:
            status = "ESTIMATED"
            break
        if j + 1 == rounds:
            break
        plan = change(plan, flow, r, weights, "joint", limits)
        if plan is None:
            status = "PLAN_CAP"
            break
    return mesh, u, dict(status=status, preview=cheap, history=history)
