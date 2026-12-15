"""R17/R18. Same split acceptance across methods. Export every trial, including caps."""
import argparse
import hashlib
from pathlib import Path
import random
import time

import torch

from benchmarks.goal_ader_study import encode
from benchmarks.goal_holdout import CONTROLS, NEW
from benchmarks.goal_reference import reference
from tensordg.goal_budget import Goal, control, guarded, localize, split, start_plan, mark

METHODS = ("hand","uniform","full","local","raw","joint","joint_raw","joint4","guarded")
SEED = 17182026


def vjp(case, stream, rng):
    power,x,w,energy,t,tol = case
    plan = start_plan(power,t)
    r, tail = split(plan, Goal(x,w,energy), power, t, window=2*plan.steps)
    paths = {}
    for name,k in (("full",2*plan.steps),("local",4)):
        sizes = []
        def pack(v):
            sizes.append(v.numel()*v.element_size())
            return v
        with torch.autograd.graph.saved_tensors_hooks(pack,lambda v:v):
            result = localize(tail,k)
        paths[name] = dict(**result, saved_bytes=sum(sizes), marked=mark(result["weights"],.75))
    timings = []
    for block in range(-1,5):
        for method in rng.sample(("full","local"),2):
            start = time.perf_counter_ns()
            result = localize(tail,paths[method]["tape_steps"])
            ns = time.perf_counter_ns()-start
            if result["weights"] != paths[method]["weights"]:
                raise ArithmeticError("unstable localization")
            timings.append([block,method,ns])
    print(encode(dict(case=case, path=r, methods=paths, timings=timings)),
          file=stream, flush=True)


def campaign(out):
    torch.set_num_threads(1)
    rng = random.Random(SEED)
    out.mkdir(exist_ok=False)
    with (out/"vjp.jsonl").open("x") as stream:
        for case in CONTROLS+NEW:
            vjp(case,stream,rng)
    rng = random.Random(SEED)
    with (out/"cost.jsonl").open("x") as stream:
        for j,case in enumerate(CONTROLS+NEW):
            m,x,w,e,t,tol = case
            obs = Goal(x,w,e)
            ref = reference(obs,m,t)
            seen = set()
            with (out/f"history{j}.jsonl").open("x") as rec:
                for block in range(-1,3):
                    for method in rng.sample(METHODS,len(METHODS)):
                        start = time.perf_counter_ns()
                        trial = (guarded(obs,m,t,tol) if method == "guarded" else
                                 control(obs,m,t,tol,method))
                        elapsed = time.perf_counter_ns()-start
                        data = encode(trial)
                        digest = hashlib.sha256(data.encode()).hexdigest()
                        if digest not in seen:
                            print(data,file=rec,flush=True)
                            seen.add(digest)
                        err = abs(trial["value"]-ref["material"])
                        passed = trial["status"] == "ESTIMATED" and err <= tol
                        print(encode(dict(id=j, case=case, block=block, method=method, ns=elapsed,
                                          sha=digest, status=trial["status"], error=err,
                                          reference=ref, passed=passed)), file=stream,flush=True)
            print(j,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    campaign(parser.parse_args().out)
