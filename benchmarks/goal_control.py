"""Minimum-norm control of a terminal sensor, same P3 solver, linear flux only.

This is a rank-one inverse problem. It makes no claim to identify a general
space-time field from one observation. Parameters tie groups of modal impulses.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from benchmarks.goal_ader_study import encode
from tensordg.goal_ader import Goal, GoalGrid

N = 50
STEPS = 50
DT = .03/STEPS
DIM = N*STEPS*4
SHIFT = .0001
OBS = Goal(.61,.07)
SIZES = (1, 10, 100, 1000, 10000)


def linear_blocks():
    """Direct integration of a translated cubic predictor and one sided flux."""
    x, wx = np.polynomial.legendre.leggauss(6)
    t, wt = np.polynomial.legendre.leggauss(5)
    c = DT*N
    polynomials = [np.polynomial.legendre.Legendre.basis(k) for k in range(4)]
    dx = np.stack([p.deriv()(x) for p in polynomials])
    volume = np.zeros((4,4))
    face = np.zeros(4)
    for tau, w in zip(.5*(t+1), wt/2):
        pred = np.stack([p(x-2*c*tau) for p in polynomials])
        volume += w*(pred*wx) @ dx.T
        face += w*np.array([p(1-2*c*tau) for p in polynomials])
    scales = c*(2*np.arange(4)+1)
    d = np.eye(4)+(volume-face[:,None])*scales
    left = face[:,None]*((-1.)**np.arange(4))*scales
    return torch.from_numpy(d), torch.from_numpy(left)


def propagate(grid, p, blocks=None):
    controls = p.repeat(DIM//len(p)).reshape(STEPS,N,4)/math.sqrt(DIM//len(p))
    u = grid.initial()
    for step in range(STEPS):
        if blocks is None:
            u = grid.step(u,DT,"taylor")
        else:
            d, left = blocks
            u = u @ d + u.roll(1,0) @ left
        u = u+DT*controls[step]
    return grid.observe(u,OBS), u


def adjoint(grid, blocks, k):
    d,left = blocks
    pdf = torch.exp(-.5*((grid.xq-OBS.center)/OBS.width)**2)/(OBS.width*math.sqrt(2*math.pi))
    lam = (.5*grid.widths[:,None]*grid.weights*pdf) @ grid.phi
    history = []
    for _ in range(STEPS):
        history.append(DT*lam)
        lam = lam @ d.T + lam.roll(-1,0) @ left.T
    return torch.stack(history[::-1]).reshape(-1,k).sum(0)/math.sqrt(DIM//k)


def solve(grid, k, route):
    if k not in SIZES or route not in ("native", "blocks_ad", "hand", "fd"):
        raise ValueError("invalid control")
    p = torch.zeros(k, dtype=torch.float64)
    blocks = None if route=="native" else linear_blocks()
    if route in ("native","blocks_ad"):
        p.requires_grad_()
        j = propagate(grid,p,blocks)[0]
        g, = torch.autograd.grad(j,p)
        j = j.detach()
    else:
        j = propagate(grid,p,blocks)[0]
        if route == "hand":
            g = adjoint(grid,blocks,k)
        else:
            g = torch.zeros_like(p)
            for i in range(k):
                h = torch.zeros_like(p)
                h[i] = .1  # affine response, no truncation term
                g[i] = (propagate(grid,h,blocks)[0]-propagate(grid,-h,blocks)[0])/.2
    control = SHIFT*g/(g@g)
    end, field = propagate(grid, control, blocks)
    return j, g, control, end, field


def measure(grid,k,route,ref):
    start = time.perf_counter_ns()
    j, grad, control, end, field = solve(grid,k,route)
    ns = time.perf_counter_ns()-start
    # Replay every control on the original DG map after stopping the timer.
    direct, actual = propagate(grid,control)
    err = float((grad-ref[1]).norm()/ref[1].norm())
    deviation = float((control-ref[2]).norm()/ref[2].norm())
    mismatch = float((field-actual).abs().max())
    residual = abs(float(direct-ref[0])-SHIFT)
    ok = (err <= 1.e-9 and deviation <= 1.e-9 and mismatch <= 1.e-11
          and abs(float(j-ref[0])) <= 1.e-12 and abs(float(end-j)-SHIFT)<1.e-12
          and residual <= 1.e-12)
    return dict(ns=ns, size=k, method=route, derivative_error=err, min_norm_error=deviation,
                state_difference=mismatch, terminal_residual=residual, passed=ok,
                control_norm=float(control.norm()), baseline=float(j), final=float(end))


def run(file):
    torch.set_num_threads(1)
    rng = random.Random(1405)
    grid = GoalGrid(tuple(i/N for i in range(N+1)),1)
    with file.open("x") as f:
        for k in SIZES:
            routes = ["native","blocks_ad","hand","fd"]
            ref = solve(grid,k,"hand")
            for block in range(-1,5):
                for route in rng.sample(routes,len(routes)):
                    sample = measure(grid,k,route,ref)
                    print(encode(dict(block=block,**sample)),file=f,flush=True)
            print(k,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    run(p.parse_args().output)
