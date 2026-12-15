"""R16--18. Split stopping, terminal-window VJPs and budget-aware ADER-DG.

CPU FP64, periodic smooth power fluxes only. Time stepping is global here.
The returned indicator is empirical. ESTIMATED always needs external validation.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import torch

from .goal_ader import Goal, GoalGrid, bisect, lift, mark, schedule


@dataclass(frozen=True)
class Plan:
    edges: tuple[float, ...]
    degrees: tuple[int, ...]
    steps: int
    order: int

    def __post_init__(self):
        if (not self.degrees or len(self.edges) != len(self.degrees)+1 or
                any(p not in (2, 3) for p in self.degrees) or self.order not in (2, 4)
                or type(self.steps) is not int or self.steps < 1 or self.edges[0] != 0
                or self.edges[-1] != 1 or any(not a < b for a,b in zip(self.edges,self.edges[1:]))):
            raise ValueError("invalid hp/time plan")

    @property
    def size(self):
        return len(self.degrees)

    @property
    def dofs(self):
        return sum(p+1 for p in self.degrees)


def start_plan(power, final, degree=3, order=4, n=8):
    edges = tuple(j/n for j in range(n+1))
    grid = GoalGrid(edges, power)
    return Plan(edges, (degree,)*n, len(schedule(grid, final, .22, order)), order)


def _advance(grid, count, dt, order, backend, keep, degrees=None):
    # Projection in an orthogonal basis leaves the cell mean unchanged.
    mask = None
    if degrees is not None and 2 in degrees:
        mask = (torch.arange(4) <= torch.tensor(degrees)[:, None])
    state = grid.initial()
    if mask is not None:
        state = state*mask
    mass = grid.mass(state)
    peak = 0.
    records = deque([state], maxlen=keep+1)
    for _ in range(count):
        state = grid.step(state, dt, backend, order)
        if mask is not None:
            state = state*mask
        peak = max(peak, abs(float(grid.mass(state)-mass)))
        records.append(state)
    if peak > 1e-12:
        raise ArithmeticError("periodic mass drift")
    return list(records), peak


@dataclass
class Tail:
    fine: GoalGrid
    parent: GoalGrid
    goal: Goal
    dt: float
    backend: str
    high: list
    low: list


@torch.no_grad()
def split(plan, goal, power, final, backend="taylor", window=4):
    """U, H, P, V differ by time, degree and cell subdivision, respectively."""
    if type(window) is not int or window < 0 or backend not in ("taylor", "analytic"):
        raise ValueError("invalid window/backend")
    grid = GoalGrid(plan.edges, power)
    if plan.steps < len(schedule(grid, final, .22, plan.order)):
        raise ValueError("unsafe step")
    fine = GoalGrid(bisect(plan.edges, range(plan.size)), power)
    s, dt = plan.steps, final/plan.steps
    k = min(window, 2*s)
    base, m0 = _advance(grid, s, dt, plan.order, backend, 0, plan.degrees)
    half, m1 = _advance(grid, 2*s, dt/2, 4, backend, k, plan.degrees)
    same = 2 not in plan.degrees
    raised, m2 = (half, m1) if same else _advance(grid, 2*s, dt/2, 4, backend, 0)
    rich, m3 = _advance(fine, 2*s, dt/2, 4, backend, k)
    a,b,c,d = (float(g.observe(path[-1], goal))
               for g,path in ((grid,base),(grid,half),(grid,raised),(fine,rich)))
    pieces = (b-a,c-b,d-c)
    indicator = 2*math.fsum(map(abs,pieces))
    if not math.isfinite(indicator):
        raise ArithmeticError("nonfinite split")
    record = dict(edges=plan.edges, degrees=plan.degrees, steps=s, order=plan.order,
                  dofs=plan.dofs, value=a, half=b, raised=c, fine=d, indicator=indicator,
                  parts=pieces, mass=max(m0,m1,m2,m3), forward=(7 if same else 9)*s*plan.size,
                  reverse=0, tape_steps=0, retained_pairs=k+1)
    return record, Tail(fine, grid, goal, dt/2, backend, rich, half)


def _goal_cells(grid, u, obs):
    x = grid.xq
    pdf = torch.exp(-.5*((x-obs.center)/obs.width)**2)/(obs.width*math.sqrt(2*math.pi))
    z = u @ grid.phi.T
    v = .5*z.square() if obs.energy else z
    return (.5*grid.widths[:, None]*grid.weights*pdf*v).sum(1)


def localize(tail, window=None):
    """Attribute V-H to parent cells. Replay only the last k fine steps on rejection."""
    if torch.is_inference_mode_enabled():
        raise ValueError("reverse AD needs inference mode disabled")
    k = len(tail.high)-1 if window is None else window
    if type(k) is not int or not 1 <= k < len(tail.high):
        raise ValueError("window not retained")
    fine, parent, obs = tail.fine, tail.parent, tail.goal
    lows = [lift(v) for v in tail.low[-k-1:]]
    with torch.enable_grad():
        states = [tail.high[-k-1].detach().requires_grad_(True)]
        for _ in range(k):
            states.append(fine.step(states[-1], tail.dt, tail.backend))
        j = fine.observe(states[-1], obs)
        dual = torch.autograd.grad(j, states)
    if not torch.equal(states[-1].detach(), tail.high[-1]):
        raise ArithmeticError("replay differs")

    def pair(a,b):
        return (a*b).reshape(parent.cells,2,4).sum((1,2))

    with torch.no_grad():
        carry = pair(dual[0], states[0]-lows[0])
        transfer = (_goal_cells(fine, lows[-1], obs).reshape(-1,2).sum(1)
                    - _goal_cells(parent, tail.low[-1], obs))
        signed = carry+transfer
        weights = carry.abs()+transfer.abs()
        for i in range(k):
            defect = fine.step(lows[i], tail.dt, tail.backend)-lows[i+1]
            term = pair(dual[i+1], defect)
            signed += term
            weights += term.abs()
        diff = float(j.detach()-parent.observe(tail.low[-1], obs))
        remainder = diff-float(signed.sum())
    return dict(weights=weights.tolist(), adjoint_sum=float(signed.sum()), remainder=remainder,
                carry=float(carry.sum()), transfer=float(transfer.sum()), tape_steps=k,
                replay=4*k*parent.cells, reverse=2*k*parent.cells)


def _children(plan, selected, final):
    edges = bisect(plan.edges, selected)
    deg = tuple(p for i,p in enumerate(plan.degrees) for _ in range(1+int(i in selected)))
    limit = .22*min(b-a for a,b in zip(edges,edges[1:]))/7
    # Retain nested time grids; each h bisection can halve the stable step at most.
    s = plan.steps*(2 if final/plan.steps > limit*(1+1e-12) else 1)
    return Plan(edges,deg,s,plan.order)


def forecast(plan):
    """Proxy cell updates, not seconds. A padded P2 state costs a P3 update."""
    return plan.size*plan.steps*((1. if plan.order == 4 else .65)+6+2*(2 in plan.degrees))


def actions(plan, r, final, selected, max_cells, max_steps):
    """Rank feasible changes by forecast removed indicator per complete next trial."""
    t,p,h = [2*abs(x) for x in r["parts"]]
    pool = []
    def add(action, candidate, gain):
        if candidate.size <= max_cells and candidate.steps <= max_steps and gain > 0:
            cost = forecast(candidate)
            pool.append((gain/cost, action, candidate, gain, cost))

    if plan.order == 2:
        add("q", Plan(plan.edges,plan.degrees,plan.steps,4), .9*t)
    add("dt", Plan(plan.edges,plan.degrees,2*plan.steps,plan.order),
        (1-2**(-plan.order))*t)
    weights = r["weights"]
    def fraction(ids, domain):
        denom = math.fsum(weights[j] for j in domain)
        return math.fsum(weights[j] for j in ids)/denom if denom else len(ids)/len(domain)
    low = [i for i,degree in enumerate(plan.degrees) if degree == 2]
    if low:
        promote = [i for i in selected if i in low] or low
        raised = tuple(3 if j in promote else v for j,v in enumerate(plan.degrees))
        add("p", Plan(plan.edges,raised,plan.steps,plan.order), p*fraction(promote,low))
    finer = _children(plan, selected, final)
    gain = fraction(selected, range(plan.size))*(.875*p+.9375*h)
    if finer.steps > plan.steps:
        gain += t*(1-2**(-plan.order))
    add("h", finer, gain)
    return sorted(pool, key=lambda item: -item[0])


def control(goal, power, final, tol, policy="joint", *, max_rounds=7,
            max_cells=64, max_steps=192, window=4):
    """Matched split gate. joint and joint_raw start at P2/q2, joint4 at P3/q4."""
    if (policy not in ("hand","uniform","local","full","raw","joint","joint_raw","joint4")
            or not math.isfinite(tol) or tol <= 0 or not isinstance(goal, Goal)
            or any(type(i) is not int or i < 1 for i in (max_cells,max_steps,max_rounds,window))):
        raise ValueError("invalid controller")
    hp = policy.startswith("joint")
    uniform = policy in ("hand","uniform")
    raw = policy in ("raw","joint_raw")
    backend = "analytic" if policy == "hand" else "taylor"
    start = 2 if policy in ("joint","joint_raw") else 3
    plan = start_plan(power, final, start, 2 if start == 2 else 4)
    if max_cells < plan.size or max_steps < plan.steps:
        raise ValueError("initial plan over cap")
    history = []
    status = "ROUND_CAP"
    for index in range(max_rounds):
        k = 2*plan.steps if policy == "full" else (0 if uniform or raw else window)
        r, tail = split(plan, goal, power, final, backend, k)
        history.append(r)
        if r["indicator"] <= tol:
            status = "ESTIMATED"
            break
        if index == max_rounds-1:
            break
        if uniform:
            selected = list(range(plan.size))
        else:
            if raw:
                error = tail.high[-1]-lift(tail.low[-1])
                r["weights"] = error.reshape(plan.size,-1).norm(dim=1).tolist()
            else:
                r.update(localize(tail))
                r["forward"] += r["replay"]
            marked = mark(r["weights"],.75)
            selected = sorted({(j+d)%plan.size for j in marked for d in (-1,0,1)})
        del tail
        r["selected"] = selected
        if hp:
            options = actions(plan,r,final,selected,max_cells,max_steps)
            r["ranking"] = [[name,gain,cost] for _,name,_,gain,cost in options]
            if not options:
                status = "PLAN_CAP"
                break
            _, r["action"], plan, _, _ = options[0]
        else:
            plan = _children(plan,selected,final)
            if plan.size > max_cells or plan.steps > max_steps:
                status = "PLAN_CAP"
                break
            r["action"] = "h"
    return dict(status=status, value=history[-1]["value"], history=history)


def guarded(goal, power, final, tol, **limits):
    """One extra independent attempt after a cap. Charge both attempts.

    Never retry based on the true error. Caps are per attempt, not a global bound.
    """
    trial = control(goal, power, final, tol, "joint4", **limits)
    if trial["status"] == "ESTIMATED":
        return trial
    fallback = control(goal, power, final, tol, "hand", **limits)
    return dict(status=fallback["status"], value=fallback["value"],
                history=trial["history"]+fallback["history"],
                restart_after=len(trial["history"]), first_status=trial["status"])
