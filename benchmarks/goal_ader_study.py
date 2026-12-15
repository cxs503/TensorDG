"""CPU cost to tolerance with all retries included and independent scoring."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import time

import numpy as np
import scipy
import torch

from tensordg import goal_ader as ga
from benchmarks.goal_reference import reference


CASES = {
    # (flux power, observation, final time, absolute tolerance)
    "velocity": (2, ga.Goal(.53, .055), .06, 1.e-7),
    "energy": (2, ga.Goal(.23, .055, True), .06, 1.e-7),
    "transport": (1, ga.Goal(.65, .055), .06, 1.e-7),
    "cubic": (3, ga.Goal(.47, .055), .06, 1.e-7),
    # Separate parameter choices not used in the controller pilot.
    "offset": (2, ga.Goal(.704, .042), .045, 2.e-7),
    "cubic_energy": (3, ga.Goal(.346, .075, True), .04, 2.e-7),
}
ROUTES = {
    "goal": ("goal", "taylor", 2),
    "goal4": ("goal", "taylor", 4),
    "hand_goal": ("goal", "analytic", 2),
    "residual": ("residual", "taylor", 2),
    "uniform": ("uniform", "taylor", 4),
    "hand_uniform": ("uniform", "analytic", 4),
    "fixed": ("fixed", "taylor", 4),
    "hand_fixed": ("fixed", "analytic", 4),
}


def encode(x):
    return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":"))


def solve(case, route):
    power, goal, final, budget = CASES[case]
    policy, backend, order = ROUTES[route]
    if policy != "fixed":
        return ga.adapt(goal, budget, final=final, power=power, policy=policy,
                        initial_order=order, backend=backend, max_rounds=5,
                        max_steps=192, max_cells=64)
    n = 32
    grid = ga.GoalGrid(tuple(i/n for i in range(n+1)), power)
    plan = ga.schedule(grid, final, .22, 4)
    states = ga.trajectory(grid, plan, backend)
    value = float(grid.observe(states[-1], goal))
    drift = max(abs(float(grid.mass(v)-grid.mass(states[0]))) for v in states)
    if drift > 1.e-12:
        raise ArithmeticError("mass drift")
    row = dict(value=value, cells=n, steps=len(plan), dt=[dt for dt,_ in plan],
               orders=[4]*len(plan), mass_error=drift, forward_cell_steps=n*len(plan))
    return dict(status="FIXED", value=value, history=[row])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    names = ["tensordg/ader_burgers.py", "tensordg/burgers_1d.py", "tensordg/goal_ader.py",
             "benchmarks/goal_ader_study.py", "benchmarks/goal_reference.py"]
    cases = {}
    for name, (power, goal, final, budget) in CASES.items():
        cases[name] = dict(power=power, goal=asdict(goal), final=final, budget=budget,
                           reference=reference(goal, power, final))
    seed = 1405
    meta = dict(cases=cases, routes=ROUTES, seed=seed, threads=torch.get_num_threads(),
                python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                scipy=scipy.__version__, cpu=platform.machine(), precision="float64",
                source={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in names})
    (out/"protocol.json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n")
    rng = random.Random(seed)
    with (out/"timings.jsonl").open("x") as log:
        for case, ctx in cases.items():
            seen = set()
            with (out/(case+".jsonl")).open("x") as records:
                for block in range(-1, 5):
                    for route in rng.sample(list(ROUTES), len(ROUTES)):
                        start = time.perf_counter_ns()
                        result = solve(case, route)
                        ns = time.perf_counter_ns()-start
                        payload = encode(result)
                        digest = hashlib.sha256(payload.encode()).hexdigest()
                        if digest not in seen:
                            print(payload, file=records, flush=True)
                            seen.add(digest)
                        error = abs(result["value"]-ctx["reference"]["material"])
                        accepted = result["status"] in ("FIXED", "ESTIMATED")
                        ok = accepted and math.isfinite(error) and error <= ctx["budget"]
                        sample = dict(case=case, block=block, route=route, elapsed_ns=ns,
                                      status=result["status"], error=error, passed=ok, sha256=digest)
                        print(encode(sample), file=log, flush=True)
                    print(case, block, len(seen), flush=True)


if __name__ == "__main__":
    main()
