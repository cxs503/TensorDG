"""Post-pilot comparison on a new, fixed panel of vortex parameters."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter_ns

import torch

from benchmarks.r20_vortex import GOAL, FIELD, assess
from tensordg.vortex_budget import Flow, adapt
from tensordg.temporal_budget import coverage

PARAMS = (
    (0.53, 0.73, 2.65, 0.039, 0.21, 0.38, 0.49),
    (0.76, 0.46, 3.05, 0.041, -0.4, 0.19, 0.54),
    (0.61, 0.86, 3.45, 0.037, 0.33, -0.25, 0.51),
    (0.8, 0.6, 3.65, 0.042, -0.23, -0.34, 0.46),
)
METHODS = ("coverage", "direct", "plain", "uniform")
SEED = 20062026


def campaign(out):
    torch.set_num_threads(1)
    rng = random.Random(SEED)

    def dump(data):
        return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))

    out.mkdir(exist_ok=False)
    with (out / "samples.jsonl").open("x") as timings:
        for i, (a, b, s, t, x, y, w) in enumerate(PARAMS):
            f = Flow((a, b), s, t, (x, y), w)
            seen = set()
            with (out / f"trials{i}.jsonl").open("x") as records:
                for block in range(-1, 3):
                    for method in rng.sample(METHODS, len(METHODS)):
                        tic = perf_counter_ns()
                        if method in ("plain", "coverage"):
                            mesh, u, trial = coverage(f, GOAL, FIELD, weighted=method == "coverage")
                        else:
                            mesh, u, trial = adapt(f, GOAL, FIELD, method)
                        elapsed = perf_counter_ns() - tic
                        s1, s2 = assess(mesh, u), assess(mesh, u, 14)
                        if max(abs(s1[k] - s2[k]) for k in ("field", "reference")) > 5.0e-11:
                            raise ArithmeticError("quadrature")
                        line = dump(
                            dict(
                                problem=asdict(f),
                                trial=trial,
                                score=s1,
                                check=s2,
                                state_sha=hashlib.sha256(u.numpy().tobytes()).hexdigest(),
                            )
                        )
                        digest = hashlib.sha256(line.encode()).hexdigest()
                        if digest not in seen:
                            print(line, file=records, flush=True)
                            seen.add(digest)
                        passed = (
                            trial["status"] == "ESTIMATED"
                            and s2["goal_error"] <= GOAL
                            and s2["field"] <= FIELD
                        )
                        print(
                            dump(
                                dict(
                                    method=method,
                                    case=i,
                                    block=block,
                                    passed=passed,
                                    ns=elapsed,
                                    sha=digest,
                                )
                            ),
                            file=timings,
                            flush=True,
                        )
                    print(i, block, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    campaign(p.parse_args().out)
