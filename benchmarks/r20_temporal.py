"""Secondary, deliberately time-sensitive ablation after the spatial pilot."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import torch

from benchmarks.r20_vortex import CASES, GOAL, FIELD, assess
from tensordg.temporal_budget import constrained


def run(out):
    torch.set_num_threads(1)
    with out.open("x") as f:
        for i, problem in enumerate(CASES):
            tic = perf_counter_ns()
            mesh, u, trial = constrained(problem, GOAL, FIELD, 5e-10)
            ns = perf_counter_ns() - tic
            score = assess(mesh, u, 14)
            passed = (
                trial["status"] == "ESTIMATED"
                and score["field"] <= FIELD
                and score["goal_error"] <= GOAL
            )
            item = dict(case=i, ns=ns, time_tol=5e-10, trial=trial, score=score, passed=passed)
            print(json.dumps(item, separators=(",", ":"), allow_nan=False), file=f, flush=True)
            print(
                i, trial["status"], [x.get("action") for x in trial["history"]], score, flush=True
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
