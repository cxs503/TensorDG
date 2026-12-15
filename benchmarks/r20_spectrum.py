"""R20 secondary check: dense broad-spectrum input, no harmonic trimming."""

import argparse
import json
from pathlib import Path
import random
from time import perf_counter_ns

import numpy as np
import torch

from tensordg.ader_stripes import Strips
from tensordg.strip_blocks import solve

N = 48
FINAL = 0.047
SENSOR = (0.44, 0.67)
WIDTH = 0.065
VEL = (0.56, 0.63)


def field(x, y, t):
    # Wrapped smooth pulse plus oblique waves. Distinct from the primary case.
    x, y = 2 * np.pi * (x - VEL[0] * t - 0.45), 2 * np.pi * (y - VEL[1] * t - 0.64)
    return (
        np.exp(6 * (np.cos(x) + np.cos(y) - 2))
        + 0.12 * np.sin(x + 2 * y)
        + 0.22 * np.cos(3 * x - y)
    )


def run_one(name):
    fast = name.startswith("block")
    refined = name.endswith("strip")
    tic = perf_counter_ns()
    g = Strips(N, tuple(range(16, 28)) if refined else (), VEL)
    x, y = g.points(g.nodes)
    vals = field(x.numpy()[:, None, :, None], y.numpy()[None, :, None, :], 0.0)
    p = g.w[:, None] * g.phi * g.scale / 2
    initial = p.T @ torch.from_numpy(vals) @ p
    if fast:
        u, info = solve(g, FINAL, True, initial, trim=False)
    else:
        u, info = g.run(FINAL, True, initial)
    goal = float((g.kernel(SENSOR, WIDTH) * u).sum())
    ns = perf_counter_ns() - tic
    xi, w = np.polynomial.legendre.leggauss(14)
    basis = np.polynomial.legendre.legvander(xi, 3)
    x, y = g.points(torch.tensor(xi))
    diff = basis @ u.numpy() @ basis.T - field(
        x.numpy()[:, None, :, None], y.numpy()[None, :, None, :], FINAL
    )
    l2 = float(np.sqrt(np.sum((w @ diff**2 @ w) * g.h.numpy()[:, None]) / (4 * N)))
    return u, dict(ns=ns, l2=l2, goal=goal, diagnostics=info)


def run(out):
    rng = random.Random(20052026)
    torch.set_num_threads(1)
    methods = ("native_strip", "block_strip", "native_uniform", "block_uniform")
    with out.open("x") as f:
        for b in range(-1, 3):
            data = {m: run_one(m) for m in rng.sample(methods, len(methods))}
            for m, (u, r) in data.items():
                same = data[m.replace("block", "native")][0]
                diff = float((same - u).abs().max())
                if not diff < 3e-11:
                    raise ArithmeticError("field disagreement")
                print(
                    json.dumps(
                        dict(method=m, block=b, delta=diff, **r),
                        separators=(",", ":"),
                        allow_nan=False,
                    ),
                    file=f,
                    flush=True,
                )
            print(b, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
