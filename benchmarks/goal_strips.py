"""R19. Paired 2D transport test. One calibration per goal-oriented solve."""
import argparse
import hashlib
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from benchmarks.goal_ader_study import encode
from tensordg.ader_stripes import Strips, mark_strips

SIZES = (8,16,32,64)
METHODS = ("uniform", "shift", "global", "local")
SEED = 19192026
CENTER = (.66,.45)
WIDTH = .07
TIME = .08
VELOCITY = (.85,.55)


def reference(n):
    # Independent tensor quadrature in physical coordinates, no DG projection.
    q,w = np.polynomial.legendre.leggauss(n)
    x = (q[:,None]+1)*.5
    y = x.T
    pdf = np.exp(-.5*((x-CENTER[0])**2+(y-CENTER[1])**2)/WIDTH**2)/(2*np.pi*WIDTH**2)
    X,Y = x-VELOCITY[0]*TIME, y-VELOCITY[1]*TIME
    v = .18+.53*np.sin(2*np.pi*(X+Y))+.27*np.cos(2*np.pi*(2*X-Y))+.12*np.cos(2*np.pi*Y)
    return float(w @ (pdf*v) @ w / 4)


def sensitivity():
    grid = Strips(8,(0,1,6,7))
    initial = grid.project().requires_grad_()
    v = torch.randn(initial.shape, generator=torch.Generator().manual_seed(SEED),
                    dtype=torch.float64)
    v /= v.norm()
    kernel = grid.kernel()
    def goal(state):
        return (grid.run(.012,True,state)[0]*kernel).sum()
    grad, = torch.autograd.grad(goal(initial),initial)
    eps = 1.e-5
    with torch.no_grad():
        fd = float((goal(initial+eps*v)-goal(initial-eps*v))/(2*eps))
    ad = float((grad*v).sum())
    if abs(fd-ad)>1e-9 or abs(ad)<1e-6:
        raise ArithmeticError("invalid synchronized gradient")
    return dict(ad=ad,fd=fd,eps=eps)


def campaign(out):
    torch.set_num_threads(1)
    rng = random.Random(SEED)
    refs = [reference(n) for n in (96,144)]
    if abs(refs[0]-refs[1]) > 2e-13:
        raise ArithmeticError("reference")
    with out.open("x") as f:
        print(encode(dict(velocity=VELOCITY,center=CENTER,width=WIDTH,final=TIME,
                          refs=refs,sensitivity=sensitivity())),file=f,flush=True)
        for n in SIZES:
            for block in range(-1,3):
                for method in rng.sample(METHODS,len(METHODS)):
                    start = time.perf_counter_ns()
                    if method in ("global","local","shift"):
                        selection = mark_strips(n,TIME,CENTER,WIDTH,VELOCITY)
                        ids = selection["strips"]
                        if method == "shift":
                            ids = sorted((i+n//2)%n for i in ids)
                    else:
                        selection,ids = None,[]
                    selected = time.perf_counter_ns()
                    grid = Strips(n,ids,VELOCITY)
                    u, meta = grid.run(TIME,method in ("local","shift"))
                    value = float((u*grid.kernel(CENTER,WIDTH)).sum())
                    stop = time.perf_counter_ns()
                    error = grid.error(u,TIME)
                    if not math.isfinite(error) or error <= 0:
                        raise ArithmeticError("invalid L2 error")
                    digest = hashlib.sha256(u.numpy().tobytes()).hexdigest()
                    print(encode(dict(n=n,block=block,method=method,ns=stop-start,
                                      selection_ns=selected-start,solve_ns=stop-selected,
                                      ids=ids, selection=selection, sha=digest, l2=error,
                                      value=value, error=abs(value-refs[-1]),**meta)),file=f,flush=True)
            print(n,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    campaign(p.parse_args().out)
