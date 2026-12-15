"""R15 误差抵消复核 / Two deliberately selected smooth Burgers stress cases.

Run with a checkout of https://github.com/cxs503/TensorDG at
b5942a23bfb0494a8f75600c5bfba963e070da1b on PYTHONPATH, with PyTorch,
NumPy and SciPy installed. Python 3.12, CPU FP64. Example:
    PYTHONPATH=/path/to/TensorDG python -m benchmarks.goal_stopping_audit

This is an exploratory post-selection check, separate from the R15 archive.
Centers, widths and horizons were searched for cancellation of two-grid errors.
These examples cannot estimate how frequently any method fails.
No runtime ranking. The continuous reference is only used after each solve.
The new split control uses explicit fourth-order jets, uniform bisection,
and an extra trajectory with half time steps on the current mesh. It uses
neither a Taylor AD predictor nor a reverse pass. Reuse the current R15
factor of two as an empirical diagnostic, without a claim of certification.
"""
import hashlib
import json
from pathlib import Path

import torch
from benchmarks import goal_reference
from tensordg import goal_ader as ga

CASES = ((0.495, 0.04, 0.06, 1e-7), (0.385, 0.03, 0.12, 2e-7))
HASHES = {
    "tensordg/goal_ader.py": "201db55b137c8f5367b0abd1a9b0112bc5612c0ee5510606b05ac21ba84505f9",
    "tensordg/ader_burgers.py": "6fc2eb374185f9c3af84f368b5426896955afe62f9781ac623dd310bf03ee324",
    "tensordg/burgers_1d.py": "29d319e96560d5b6b10d52a8b33ba233c2bdfdf5f6d1048e17d3e4929271d505",
    "benchmarks/goal_reference.py": "bbad1ae3a9454c46fde36571f17689452f8a0c5c8db94c9c495a95e446281f83",
}


def verify():
    root = Path(ga.__file__).resolve().parents[1]
    for path, sha in HASHES.items():
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != sha:
            raise RuntimeError("R15 dependency mismatch in " + path)
    if Path(goal_reference.__file__).resolve() != root / "benchmarks/goal_reference.py":
        raise RuntimeError("Reference from a different checkout")


@torch.no_grad()
def separate(goal, final, budget):
    def value(grid, schedule):
        states = ga.trajectory(grid, schedule, "analytic")
        return float(grid.observe(states[-1], goal))

    mesh = ga.GoalGrid(tuple(i/8 for i in range(9)), 2)
    plan = ga.schedule(mesh, final, .22, 4)
    history = []
    for _ in range(5):
        fine = ga.GoalGrid(ga.bisect(mesh.edges, range(mesh.cells)), 2)
        half = [(dt/2, 4) for dt, _ in plan for _ in range(2)]
        u = value(mesh, plan)
        v = value(mesh, half)
        w = value(fine, half)
        indicator = 2*(abs(v-u) + abs(w-v))
        history.append(dict(cells=mesh.cells, steps=len(plan), value=u, temporal=v-u,
                            spatial=w-v, gap=w-u, indicator=indicator))
        if indicator <= budget:
            return dict(status="ESTIMATED", value=u, history=history)
        if fine.cells > 64 or len(half) > 192:
            break
        mesh, plan = fine, half
    return dict(status="CAP", value=u, history=history)


def audit(center, width, final, budget):
    goal = ga.Goal(center, width)
    args = dict(final=final, power=2, max_rounds=5, max_steps=192, max_cells=64)
    methods = {}
    for name, policy, order in (("gap4", "uniform", 4), ("goal4", "goal", 4),
                                ("goal2", "goal", 2)):
        methods[name] = ga.adapt(goal, budget, policy=policy, initial_order=order, **args)
    methods["split_no_ad"] = separate(goal, final, budget)
    ref = goal_reference.reference(goal, 2, final)
    report = dict(center=center, width=width, final=final, budget=budget, reference=ref, routes={})
    for name, result in methods.items():
        records = []
        for trial in result["history"]:
            entry = {k: trial[k] for k in ("cells", "steps", "value", "indicator", "gap",
                     "temporal", "spatial", "remainder") if k in trial}
            entry["error"] = abs(trial["value"] - ref["material"])
            records.append(entry)
        met = result["status"] == "ESTIMATED" and records[-1]["error"] <= budget
        report["routes"][name] = dict(status=result["status"], met=met, history=records)
    # Only order-four starts should have identical initial observation values.
    first = [report["routes"][n]["history"][0]["value"] for n in ("gap4","goal4","split_no_ad")]
    if max(first)-min(first) > 2e-13:
        raise ArithmeticError("initial states disagree")
    return report


if __name__ == "__main__":
    torch.set_num_threads(1)
    verify()
    print(json.dumps([audit(*c) for c in CASES], indent=2, allow_nan=False))
