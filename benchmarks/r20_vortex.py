"""Matched 2D nonlinear Euler adaptive solves; independent numpy verification."""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import random
from time import perf_counter_ns

import numpy as np
import torch

from tensordg.vortex_budget import Flow, Mesh, uniform, adapt, preview

CASES = (
    Flow((0.68, 0.52), 2.8, 0.043, (0.27, -0.36), 0.5),
    Flow((0.47, 0.78), 3.1, 0.038, (-0.29, 0.41), 0.52),
    Flow((0.84, 0.39), 3.3, 0.036, (0.32, 0.2), 0.51),
)
METHODS = ("joint", "modal", "direct", "uniform", "preview")
GOAL = 2.0e-4
FIELD = 7.5e-4
SEED = 20042026


def assess(mesh, u, nq=10):
    """Exact point fields in a separate implementation. Marginal periodic tails."""
    case = mesh.flow
    nodes, w = np.polynomial.legendre.leggauss(nq)
    basis = np.polynomial.legendre.legvander(nodes, mesh.m - 1)
    pts = []
    for e in (mesh.plan.x, mesh.plan.y):
        h = np.diff(e)
        pts.append(np.asarray(e[:-1])[:, None] + h[:, None] * (1 + nodes) / 2)
    x, y = pts[0][:, None, :, None], pts[1][None, :, None, :]
    a, b = case.velocity
    dx = (x - a * case.time + 6) % 12 - 6
    dy = (y - b * case.time + 6) % 12 - 6
    omega = case.strength * np.exp((1 - dx * dx - dy * dy) * 0.5) / (2 * np.pi)
    density = (1 - omega**2 / 7) ** 2.5
    ux = a - omega * dy
    uy = b + omega * dx
    fields = np.stack(
        (density, density * ux, density * uy, 2.5 * density**1.4 + 0.5 * density * (ux**2 + uy**2)),
        axis=-1,
    )
    pred = np.einsum("xyijv,ai,bj->xyabv", u.detach().numpy(), basis, basis, optimize=True)
    measure = mesh.area.numpy()[:, :, None, None] * np.outer(w, w) / 4
    mse = np.sum((fields - pred) ** 2 * measure[..., None], axis=(0, 1, 2, 3)) / 144
    g = np.exp(-0.5 * ((x - case.center[0]) ** 2 + (y - case.center[1]) ** 2) / case.width**2)
    ref = np.sum(g * density * measure) / (2 * np.pi * case.width**2)
    return dict(
        reference=float(ref),
        components=np.sqrt(mse).tolist(),
        field=float(np.sqrt(mse.mean())),
        goal_error=abs(float(mesh.observe(u)) - float(ref)),
    )


def sensitivity(flow):
    def obs(beta):
        problem = replace(flow, strength=beta)
        plan = uniform(problem)
        grid = Mesh(problem, plan)
        u = grid.initial
        for _ in range(plan.steps):
            u = grid.step(u, flow.time / plan.steps, 4)
        return grid.observe(u)

    h = 1.0e-4
    beta = torch.tensor(flow.strength, dtype=torch.float64, requires_grad=True)
    (grad,) = torch.autograd.grad(obs(beta), beta)
    fd = float((obs(flow.strength + h) - obs(flow.strength - h)) / (2 * h))
    if not abs(float(grad) - fd) < 1.0e-8 or abs(fd) < 1.0e-5:
        raise ArithmeticError("directional check")
    return dict(ad=float(grad), fd=fd, step=h)


def refine(flow):
    rows = []
    for n in (8, 16, 32):
        p = uniform(flow, n)
        grid = Mesh(flow, p)
        u, _, mass = grid.evolve(p.steps, 4)
        score = assess(grid, u)
        eoc = None if not rows else math.log2(rows[-1]["field"] / score["field"])
        rows.append(
            dict(
                n=n,
                steps=p.steps,
                eoc=eoc,
                drift=mass.tolist(),
                min_rho=grid.min_rho,
                min_p=grid.min_p,
                **score,
            )
        )
    return rows


def campaign(out):
    torch.set_num_threads(1)
    rng = random.Random(SEED)
    out.mkdir(exist_ok=False)

    def dump(x):
        return json.dumps(x, allow_nan=False, sort_keys=True, separators=(",", ":"))

    # Restricted-axis control. The limits intentionally exclude h and p changes.
    _, _, restricted = adapt(
        CASES[0], 1.0e-7, 1.0e-6, "joint", degree=3, order=2, limits=(8, 32), rounds=3
    )
    meta = dict(
        cases=[asdict(x) for x in CASES],
        goal_tol=GOAL,
        field_tol=FIELD,
        derivative=sensitivity(CASES[0]),
        series=refine(CASES[0]),
        restricted=restricted,
    )
    (out / "setup.json").write_text(dump(meta) + "\n")
    with (out / "samples.jsonl").open("x") as timings:
        for i, flow in enumerate(CASES):
            seen = set()
            with (out / f"trials{i}.jsonl").open("x") as output:
                for block in range(-1, 3):
                    for name in rng.sample(METHODS, len(METHODS)):
                        start = perf_counter_ns()
                        mesh, u, trial = (
                            preview(flow, GOAL, FIELD)
                            if name == "preview"
                            else adapt(flow, GOAL, FIELD, name)
                        )
                        ns = perf_counter_ns() - start
                        score = assess(mesh, u)
                        higher = assess(mesh, u, 14)
                        if max(abs(score[k] - higher[k]) for k in ("reference", "field")) > 5e-11:
                            raise ArithmeticError("reference quadrature")
                        data = dump(
                            dict(
                                trial=trial,
                                score=score,
                                check=higher,
                                state_sha=hashlib.sha256(u.numpy().tobytes()).hexdigest(),
                            )
                        )
                        sha = hashlib.sha256(data.encode()).hexdigest()
                        if sha not in seen:
                            print(data, file=output, flush=True)
                            seen.add(sha)
                        passed = (
                            trial["status"] == "ESTIMATED"
                            and higher["goal_error"] <= GOAL
                            and higher["field"] <= FIELD
                        )
                        print(
                            dump(
                                dict(
                                    case=i, method=name, block=block, ns=ns, sha=sha, passed=passed
                                )
                            ),
                            file=timings,
                            flush=True,
                        )
                    print(i, block, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    campaign(parser.parse_args().out)
