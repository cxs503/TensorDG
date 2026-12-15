"""Post-primary R19 check with shared spatial selection and a new target."""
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

CENTER = (.39,.59)
WIDTH = .065
TIME = .067
VELOCITY = (.63,.77)
METHODS = ("local","global","uniform")


def reference(n):
    # Factorized Gaussian Fourier moments, independently of the DG grid.
    q,w = np.polynomial.legendre.leggauss(n)
    x = (q+1)/2
    def moment(dim,k):
        g = np.exp(-.5*((x-CENTER[dim])/WIDTH)**2)/(math.sqrt(2*math.pi)*WIDTH)
        return (w*g/2) @ np.exp((2j*math.pi*k)*(x-TIME*VELOCITY[dim]))
    def mode(k,l):
        return moment(0,k)*moment(1,l)
    return float(.18*mode(0,0).real+.53*mode(1,1).imag+.27*mode(2,-1).real+.12*mode(0,1).real)


def campaign(out):
    torch.set_num_threads(1)
    rng = random.Random(191961)
    refs = [reference(n) for n in (96,144)]
    if abs(refs[0]-refs[1]) > 2e-13:
        raise ArithmeticError("reference")
    with out.open("x") as f:
        print(encode(dict(velocity=VELOCITY,center=CENTER,width=WIDTH,final=TIME,
                          refs=refs,sensor_tol=2e-9,field_tol=1e-7)),file=f,flush=True)
        for block in range(-1,5):
            start = time.perf_counter_ns()
            calibration = mark_strips(64,TIME,CENTER,WIDTH,VELOCITY)
            shared = time.perf_counter_ns()-start
            for method in rng.sample(METHODS,len(METHODS)):
                uniform = method == "uniform"
                n = 72 if uniform else 64
                ids = [] if uniform else calibration["strips"]
                select_ns = 0 if uniform else shared
                tic = time.perf_counter_ns()
                grid = Strips(n,ids,VELOCITY)
                u, result = grid.run(TIME,method=="local")
                value = float((u*grid.kernel(CENTER,WIDTH)).sum())
                solve_ns = time.perf_counter_ns()-tic
                l2 = grid.error(u,TIME)
                err = abs(value-refs[1])
                passed = l2 <= 1.e-7 and err <= 2.e-9
                sha = hashlib.sha256(u.numpy().tobytes()).hexdigest()
                print(encode(dict(block=block,method=method,ns=solve_ns+select_ns,
                                  solve_ns=solve_ns,selection_ns=select_ns,n=n,ids=ids,
                                  value=value,l2=l2,sha=sha,error=err,passed=passed,
                                  selection=None if uniform else calibration,**result)),
                      file=f,flush=True)
            print(block,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    campaign(p.parse_args().out)
