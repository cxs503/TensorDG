"""Frozen schedules on different input phases. Independent scoring after solve."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

from scipy.integrate import quad
import torch

from benchmarks.goal_ader_study import CASES, ROUTES, encode
from tensordg.burgers_1d import initial_profile
from tensordg.goal_ader import GoalGrid, trajectory


SHIFTS = (-1/16, -1/32, -1/128, 1/128, 1/32, 1/16)
METHODS = ("goal", "goal4", "uniform", "hand_uniform", "hand_fixed", "hand_goal")


def truth(obs, power, final, shift):
    # Integrate in an Eulerian coordinate by inverting the characteristic map.
    from scipy.optimize import brentq
    def u(a):
        return .2+.8*math.sin(2*math.pi*(a-shift))

    def point(x):
        a = brentq(lambda xi: xi+final*u(xi)**(power-1)-x, x-2*final, x+2*final, xtol=1e-15)
        v = u(a)
        w = math.exp(-.5*((x-obs.center)/obs.width)**2)/(obs.width*math.sqrt(2*math.pi))
        return w*(.5*v*v if obs.energy else v)

    val, err = quad(point, 0., 1., epsabs=1e-13, epsrel=1e-13, points=[obs.center])
    if err > 2e-12:
        raise ArithmeticError("unreliable phase reference")
    return val


def replay(schedule, power, obs, phase, backend):
    n = schedule["cells"]
    edges = schedule.get("edges", tuple(i/n for i in range(n+1)))
    grid = GoalGrid(edges, power)
    plan = list(zip(schedule["dt"], schedule["orders"], strict=True))
    start = grid.widths[:,None]*grid.scale/2*((initial_profile(grid.xq-phase)*grid.weights)@grid.phi)
    states = trajectory(grid, plan, backend, start)
    m = float(grid.mass(start))
    drift = max(abs(float(grid.mass(y))-m) for y in states)
    if drift > 1.e-12:
        raise ArithmeticError("mass drift")
    return float(grid.observe(states[-1], obs)), drift


def main(root, output):
    torch.set_num_threads(1)
    rng = random.Random(1405)
    samples = [json.loads(line) for line in (root/"timings.jsonl").read_text().splitlines()]
    with output.open("x") as f:
        for name,(power,obs,t,budget) in CASES.items():
            paths = {hashlib.sha256(line.encode()).hexdigest(): json.loads(line)
                     for line in (root/(name+".jsonl")).read_text().splitlines()}
            trained = {r["route"]: r for r in samples if r["case"] == name and r["block"] == 0}
            refs = {x: truth(obs, power, t, x) for x in SHIFTS}
            for block in range(-1, 5):
                for method in rng.sample(METHODS,len(METHODS)):
                    rec = trained[method]
                    if not rec["passed"]:
                        raise ArithmeticError("failed training case")
                    path = paths[rec["sha256"]]["history"][-1]
                    rows = []
                    for x in SHIFTS:
                        start = time.perf_counter_ns()
                        value, drift = replay(path, power, obs, x, ROUTES[method][1])
                        elapsed = time.perf_counter_ns()-start
                        rows.append(dict(phase=x, ns=elapsed, mass=drift, value=value,
                                         reference=refs[x], passed=abs(value-refs[x]) <= budget))
                    print(encode(dict(case=name,route=method,block=block,
                                      trained=rec["sha256"],rows=rows)), file=f,flush=True)
            print(name,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    main(args.root, args.output)
