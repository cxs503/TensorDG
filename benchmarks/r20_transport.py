"""Matched CPU end-to-end timings of R19 vs block propagation, including setup."""

import argparse
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter_ns as clock

import torch

from benchmarks.goal_confirmation import reference, VELOCITY, CENTER, WIDTH, TIME
from tensordg.ader_stripes import Strips, mark_strips
from tensordg.strip_blocks import choose, solve

METHODS = ("native_local", "block_local", "native_uniform", "block_uniform", "block_global")
SEED = 20032026


def one(name):
    fast = name.startswith("block")
    which = name.split("_")[1]
    tic = clock()
    sel = None
    if which != "uniform":
        selector = choose if fast else mark_strips
        sel = selector(64, TIME, CENTER, WIDTH, VELOCITY)
    middle = clock()
    g = Strips(64 if sel else 72, sel["strips"] if sel else (), VELOCITY)
    u, info = (solve if fast else Strips.run)(g, TIME, which == "local")
    obs = float((u * g.kernel(CENTER, WIDTH)).sum())
    stop = clock()
    return u, dict(
        method=name,
        ns=stop - tic,
        select_ns=middle - tic,
        solve_ns=stop - middle,
        grid=g.n,
        selection=sel,
        diagnostics=info,
        goal=obs,
        l2=g.error(u, TIME),
        sha=hashlib.sha256(u.numpy().tobytes()).hexdigest(),
    )


def run(out):
    torch.set_num_threads(1)
    rng = random.Random(SEED)
    refs = [reference(n) for n in (96, 144)]
    if abs(refs[0] - refs[1]) > 2e-13:
        raise ArithmeticError("reference disagreement")
    with out.open("x") as stream:
        for block in range(-1, 3):
            batch = {}
            for name in rng.sample(METHODS, len(METHODS)):
                u, r = one(name)
                err = abs(r["goal"] - refs[-1])
                r.update(
                    block=block, err=err, refs=refs, passed=err <= 2.0e-9 and r["l2"] <= 1.0e-7
                )
                batch[name] = (u, r)
            for name, (u, r) in batch.items():
                if name in ("block_local", "block_uniform"):
                    v, d = batch[name.replace("block", "native")]
                    delta = float((u - v).abs().max())
                    r["max_modal_delta"] = delta
                    if delta > 3e-11 or (
                        r["selection"] and r["selection"]["strips"] != d["selection"]["strips"]
                    ):
                        raise ArithmeticError("not a matched speed comparison")
                print(
                    json.dumps(r, allow_nan=False, separators=(",", ":")), file=stream, flush=True
                )
            print(block, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
