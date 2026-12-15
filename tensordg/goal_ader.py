"""Smooth scalar ADER-DG. Taylor-mode CK prediction and reverse-mode goal marking.

Only CPU FP64, periodic unit interval, fixed meshes during each trajectory.
All spatial refinements bisect cells and restart from the prescribed initial data.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
import torch

from .ader_burgers import AderBurgers, time_jet
from .burgers_1d import initial_profile


@dataclass(frozen=True)
class Goal:
    """Terminal Gaussian weighted mean of velocity or kinetic energy."""
    center: float = .53
    width: float = .06
    energy: bool = False

    def __post_init__(self):
        if not (0 <= self.center <= 1 and .02 <= self.width <= .3 and type(self.energy) is bool):
            raise ValueError("invalid observation")


def _product(a, b, nt):
    # Cauchy product of normalized Taylor coefficients in (time, space).
    out = {}
    for (i, j), v in a.items():
        for (k, l), w in b.items():
            if i+k <= nt and i+j+k+l <= 3 and j+l <= 3:
                key = i+k, j+l
                term = v*w
                out[key] = out[key]+term if key in out else term
    return out


def taylor_jet(z, power=2, order=4):
    """Forward Taylor AD of f(u)=u**power/power. Output unscaled time derivatives."""
    if type(power) is not int or power not in (1, 2, 3) or order not in (2, 4) or z.ndim < 1 or z.shape[-1] != 4:
        raise ValueError("invalid power, order or spatial jet")
    if z.dtype != torch.float64 or z.device.type != "cpu" or not torch.isfinite(z).all():
        raise ValueError("finite CPU FP64 required")
    if order == 2:
        u, dx, _, _ = z.unbind(-1)
        zero = torch.zeros_like(u)
        return torch.stack((u, -u.pow(power-1)*dx, zero, zero), -1)
    a = {(0, j): x/math.factorial(j) for j, x in enumerate(z.unbind(-1))}
    for i in range(order-1):
        flux = a
        for _ in range(power-1):
            flux = _product(flux, a, i)
        for j in range(3-i):
            a[i+1, j] = -(j+1)*flux[i, j+1]/((i+1)*power)
    return torch.stack([a[i, 0]*math.factorial(i) for i in range(order)], -1)


def _hand(z, power):
    if power == 2:
        return time_jet(z)
    u, p, q, r = z.unbind(-1)
    if power == 1:
        return torch.stack((u, -p, q, -r), -1)
    return torch.stack((u, -u**2*p, 4*u**3*p*p+u**4*q,
                        -30*u**4*p**3-18*u**5*p*q-u**6*r), -1)


@lru_cache(maxsize=1)
def _transfer():
    # Exact degree-three restriction from one parent to its two children.
    x, w = np.polynomial.legendre.leggauss(4)
    basis = np.polynomial.legendre.legvander
    project = basis(x, 3).T*w
    project *= ((2*np.arange(4)+1)/2)[:, None]
    blocks = [project @ basis(.5*(x+side), 3) for side in (-1, 1)]
    return torch.from_numpy(np.concatenate(blocks))


def lift(state):
    return (state @ _transfer().T).reshape(-1, 4)


def bisect(edges, indices):
    marks = set(indices)
    if not marks or not marks.issubset(range(len(edges)-1)):
        raise ValueError("bad cell marks")
    result = []
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        result.append(a)
        if i in marks:
            result.append((a+b)/2)
    return (*result, edges[-1])


class GoalGrid(AderBurgers):
    """P3 per cell. A single intercell flux is shared even for unequal widths."""

    def __init__(self, edges, power=2):
        self.edges = tuple(edges)
        if (type(power) is not int or power not in (1, 2, 3) or len(edges) < 3 or edges[0] != 0 or edges[-1] != 1
                or not all(a < b for a, b in zip(edges, edges[1:]))):
            raise ValueError("strict partition of [0,1] and power 1, 2 or 3 required")
        super().__init__(len(edges)-1, 3)
        self.power = power
        nodes = torch.tensor(edges, dtype=torch.float64)
        self.widths = nodes.diff()
        self.centers = (nodes[1:]+nodes[:-1])/2
        self.scale = self.scale*(self.h/self.widths[:, None])
        factors = (self.h/self.widths[:, None])**torch.arange(4)
        self.local_basis = self.jet_basis[None]*factors[:, None, None, :]
        self.xq = self.centers[:, None]+.5*self.widths[:, None]*self.nodes
        self.dt_limit = .25*float(self.widths.min())/7

    def initial(self):
        return self.widths[:, None]*self.scale/2*((initial_profile(self.xq)*self.weights)@self.phi)

    def mass(self, u):
        return self.widths @ u[:, 0]

    def step(self, u, dt, backend="taylor", order=4):
        if (u.shape != (self.cells, 4) or u.dtype != torch.float64 or u.device.type != "cpu"
                or not 0 < dt <= self.dt_limit*(1+1e-12) or order not in (2, 4)):
            raise ValueError("invalid P3 state, order or CFL")
        if backend not in ("taylor", "analytic", "ad") or (backend == "ad" and self.power != 2):
            raise ValueError("native nested JVP is Burgers only")
        z = torch.einsum("cm,cqmj->cqj", u, self.local_basis)
        if order == 2 or backend == "taylor":
            jets = taylor_jet(z, self.power, order)
        elif backend == "analytic":
            jets = _hand(z, self.power)
        else:
            jets = time_jet(z, "ad")
        return self._correct(u, dt, jets, self.power)

    def observe(self, state, goal):
        x = self.xq
        pdf = torch.exp(-.5*((x-goal.center)/goal.width)**2)/(goal.width*math.sqrt(2*math.pi))
        values = state @ self.phi.T
        if goal.energy:
            values = .5*values.square()
        return (.5*self.widths[:, None]*self.weights*pdf*values).sum()

    def solve(self, final=.05, cfl=.22, backend="taylor"):
        plan = schedule(self, final, cfl, 4)
        states = trajectory(self, plan, backend)
        return states[-1], len(plan)


def _validate_time(grid, final, cfl, order):
    # |u|<=1, |d_x f'(u0)| <= (power-1)*.8*2*pi for power > 1.
    if (not 0 < final <= .18+1e-15 or final*(grid.power-1)*.8*2*math.pi >= 1
            or not 0 < cfl <= .25 or order not in (2, 4)):
        raise ValueError("pre-shock time, CFL and order required")


def schedule(grid, final, cfl, order):
    _validate_time(grid, final, cfl, order)
    steps = math.ceil(final*7/(cfl*float(grid.widths.min())))
    return [(final/steps, order)]*steps


def trajectory(grid, plan, backend, start=None):
    u = grid.initial() if start is None else start
    states = [u]
    for dt, order in plan:
        u = grid.step(u, dt, backend, order)
        states.append(u)
    return states


def _mass_error(grid, states):
    m = grid.mass(states[0]).detach()
    error = max(abs(float(grid.mass(v.detach())-m)) for v in states)
    if not math.isfinite(error) or error > 1.e-12:
        raise ArithmeticError("lost periodic mass")
    return error


def _substep(grid, state, dt, backend):
    return grid.step(grid.step(state, dt/2, backend), dt/2, backend)


def _weighted_indicators(grid, fine, plan, backend, states, adjoints, terminal):
    # e_n = V_n - P U_n. Linearize two fine steps F about V_n, so that
    # e_(n+1) ≈ F'(V_n)e_n + F(P U_n) - P U_(n+1).
    def pair(weight, defect):
        return (weight*defect).reshape(grid.cells, 2, 4).sum((1, 2))

    init = pair(adjoints[0], fine.initial()-lift(states[0]))
    cell_weights = init.abs()
    coord_weights = torch.zeros_like(cell_weights)
    temporal = []
    spatial = []
    for k, (dt, _) in enumerate(plan):
        mid = _substep(grid, states[k], dt, backend)
        time_defect = lift(mid-states[k+1])
        space_defect = _substep(fine, lift(states[k]), dt, backend)-lift(mid)
        weight = adjoints[k+1]
        t = pair(weight, time_defect)
        s = pair(weight, space_defect)
        cell_weights = cell_weights+s.abs()
        coord_weights += space_defect.reshape(grid.cells, -1).norm(dim=1)
        spatial.append(float(s.sum()))
        temporal.append(float(t.sum()))
    space_sum = float(init.sum())+math.fsum(spatial)+terminal
    time_sum = math.fsum(temporal)
    return dict(initial=float(init.sum()), transfer=terminal, spatial=space_sum,
                temporal=time_sum, prediction=space_sum+time_sum,
                cell_weights=cell_weights.tolist(), step_weights=list(map(abs, temporal)),
                residual_weights=coord_weights.tolist())


def evaluate(grid, goal, plan, backend="taylor", dual=True):
    """Evaluate coarse and enriched goals. The exact solution is never an input."""
    if dual and torch.is_inference_mode_enabled():
        raise ValueError("dual evaluation requires autograd")
    if not plan:
        raise ValueError("empty schedule")
    _validate_time(grid, math.fsum(dt for dt, _ in plan), .25, 4)
    coarse = trajectory(grid, plan, backend)
    value = float(grid.observe(coarse[-1], goal))
    fine = GoalGrid(bisect(grid.edges, range(grid.cells)), grid.power)
    paired = [(dt/2, 4) for dt, _ in plan for _ in range(2)]
    with torch.set_grad_enabled(dual):
        init = fine.initial().requires_grad_(dual)
        enriched = trajectory(fine, paired, backend, init)
        goal_fine = fine.observe(enriched[-1], goal)
        if dual:
            adjoints = torch.autograd.grad(goal_fine, enriched[::2])
    gap = float(goal_fine.detach())-value
    mass = max(_mass_error(grid, coarse), _mass_error(fine, enriched))
    if not math.isfinite(gap):
        raise ArithmeticError("nonfinite functional")
    out = dict(value=value, enriched=float(goal_fine.detach()), gap=gap,
               mass_error=mass, cells=grid.cells, steps=len(plan), edges=grid.edges,
               orders=[q for _, q in plan], dt=[dt for dt, _ in plan],
               forward_cell_steps=(11 if dual else 5)*grid.cells*len(plan))
    if dual:
        transfer = float(fine.observe(lift(coarse[-1]), goal))-value
        out.update(_weighted_indicators(grid, fine, plan, backend, coarse, adjoints, transfer))
        out["remainder"] = gap-out["prediction"]
    return out


def mark(weights, fraction=.6):
    """Smallest prefix reaching a fraction of nonnegative contributions."""
    if (not 0 < fraction <= 1 or not weights
            or not all(math.isfinite(x) and x >= 0 for x in weights)):
        raise ValueError("invalid weights")
    target = fraction*math.fsum(weights)
    if not target:
        return list(range(len(weights)))
    indices = sorted(range(len(weights)), key=lambda j: (-weights[j], j))
    picked, total = [], 0.
    for j in indices:
        picked.append(j)
        total += weights[j]
        if total >= target:
            break
    return sorted(picked)


def _update(plan, limit, times):
    # A new smallest cell halves the common stable time step. Keep existing split
    # times if already small enough. Unselected intervals retain their order.
    result = []
    for j, (dt, order) in enumerate(plan):
        if j in times:
            if order == 2:
                order = 4
            else:
                result.extend([(dt/2, 4)]*2)
                continue
        if dt > limit*(1+1e-12):
            result.extend([(dt/2, order)]*2)
        else:
            result.append((dt, order))
    return result


def adapt(goal, budget, *, power=2, final=.05, start=8, cfl=.22, backend="taylor",
          policy="goal", initial_order=4, max_rounds=6, max_cells=128, max_steps=512):
    """Return the coarse numerical observable, estimator status and all attempts.

    The two-grid factor two is a safety heuristic, not a mathematical bound.
    The uniform control uses the same stopping rule without dual calculations.
    """
    if (not isinstance(goal, Goal) or policy not in ("goal", "uniform", "residual")
            or not math.isfinite(budget) or budget <= 0 or type(start) is not int or start < 2
            or any(type(x) is not int or x < 1 for x in (max_rounds, max_cells, max_steps))
            or start > max_cells):
        raise ValueError("invalid goal, policy or limits")
    edges = tuple(j/start for j in range(start+1))
    grid = GoalGrid(edges, power)
    plan = schedule(grid, final, cfl, initial_order)
    if len(plan) > max_steps:
        raise ValueError("initial step cap")
    log = []
    for attempt in range(max_rounds):
        r = evaluate(grid, goal, plan, backend, policy != "uniform")
        r["indicator"] = 2*abs(r["gap"])
        if policy != "uniform":
            # Avoid accepting large spatial and temporal contributions that cancel.
            r["indicator"] = max(r["indicator"], 2*(abs(r["temporal"])+
                                   abs(r["spatial"])+abs(r["remainder"])))
        log.append(r)
        if r["indicator"] <= budget:
            status = "ESTIMATED"
            break
        if attempt+1 == max_rounds:
            status = "ROUND_CAP"
            break
        if policy == "uniform":
            cells, times = list(range(grid.cells)), []
        else:
            space = abs(r["spatial"])+abs(r["remainder"])
            time = abs(r["temporal"])
            # A spatial split also reduces the CFL ceiling. Resolve both components
            # together if both contribute. Avoid repeated time-only refinement of
            # the fourth-order predictor on an unchanged grid.
            promote = any(q == 2 for _, q in plan)
            cells = []
            if space >= .25*budget or not promote:
                key = "cell_weights" if policy == "goal" else "residual_weights"
                selected = mark(r[key], .75)
                # Include one adjacent cell on either side for the Rusanov stencil.
                cells = sorted({(j+k) % grid.cells for j in selected for k in (-1, 0, 1)})
            times = mark(r["step_weights"], .9) if time >= .25*budget or not cells else []
        r.update(marked_cells=cells, marked_steps=times)
        if grid.cells+len(cells) > max_cells:
            status = "CELL_CAP"
            break
        if cells:
            edges = bisect(edges, cells)
            grid = GoalGrid(edges, power)
        plan = _update(plan, cfl*float(grid.widths.min())/7, times)
        if len(plan) > max_steps:
            status = "STEP_CAP"
            break
    return dict(status=status, value=log[-1]["value"], history=log)
