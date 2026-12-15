"""R16. One initial decision per sensor. The controller never sees the reference."""
import argparse
from functools import lru_cache
import math
from pathlib import Path
import random

import torch

from benchmarks.goal_ader_study import encode
from benchmarks.goal_reference import reference
from tensordg.goal_ader import Goal, GoalGrid, schedule, trajectory

SEED = 16192026
CONTROLS = [(2, .495, .04, False, .06, 1e-7), (2, .385, .03, False, .12, 2e-7)]
NEW = [(1, .314, .058, False, .038, 1e-7), (1, .728, .044, True, .041, 2e-7),
       (2, .264, .061, False, .051, 2e-7), (2, .612, .074, True, .055, 1e-7),
       (3, .412, .048, False, .042, 2e-7), (3, .815, .065, True, .035, 2e-7)]


def inputs():
    rng = random.Random(SEED)
    for _ in range(512):
        m = rng.choice((1, 2, 3))
        t = rng.choice((.03, .06, .08))
        yield (m, rng.uniform(.08, .92), rng.uniform(.03, .09),
               rng.choice((False, True)), t, 10**rng.uniform(-7, -3))


@lru_cache(maxsize=16)
def fields(m, t):
    coarse, fine = [GoalGrid(tuple(i/n for i in range(n+1)), m) for n in (8, 16)]
    plan = schedule(coarse, t, .22, 4)
    half = [(dt/2, 4) for dt, _ in plan for _ in range(2)]
    states = []
    for grid, steps in ((coarse, plan), (coarse, half), (fine, half)):
        path = trajectory(grid, steps, "analytic")
        mass = max(abs(float(grid.mass(x) - grid.mass(path[0]))) for x in path)
        if mass > 1e-12:
            raise ArithmeticError("mass drift")
        states.append((grid, path[-1], mass))
    return states


def initial(case):
    m, x, w, energy, t, tol = case
    goal = Goal(x, w, energy)
    states = fields(m, t)
    a, b, c = [float(grid.observe(u, goal)) for grid, u, _ in states]
    gap = 2*abs(c-a)
    split = 2*(abs(b-a)+abs(c-b))
    rec = dict(case=case, values=[a,b,c], gap=gap, split=split,
               mass=max(row[2] for row in states), accept=[gap <= tol, split <= tol])
    try:
        ref = reference(goal, m, t)
        error = abs(a-ref["material"])
        rec.update(reference=ref, error=error, safe=error <= tol)
    except ArithmeticError as exc:
        rec["reference_failure"] = str(exc)
    if not math.isfinite(split):
        raise ArithmeticError("nonfinite estimate")
    return rec


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    torch.set_num_threads(1)
    with parser.parse_args().output.open("x") as out:
        for j, case in enumerate([*CONTROLS, *inputs()], -2):
            print(encode(dict(id=j, **initial(case))), file=out, flush=True)
