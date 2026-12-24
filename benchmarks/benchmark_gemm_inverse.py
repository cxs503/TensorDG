"""Recover a scalar advection speed using the production differentiable DG solver."""
import argparse
import json
import os
import time
import math
import statistics

import torch
from tensordg.differentiable import advance_advection_1d


def run(device, n, degree, backend):
    os.environ["TENSORDG_GEMM_BACKEND"] = "matmul"
    x = (torch.arange(n, device=device, dtype=torch.float64) + 0.5) / n
    initial = torch.zeros(n, degree + 1, device=device, dtype=x.dtype)
    initial[:, 0] = torch.sin(2 * torch.pi * x)
    dt = 0.1 / (n * (2 * degree + 1))
    steps = 20
    def solve(speed):
        return advance_advection_1d(initial, n, degree, speed=speed, nsteps=steps, dt=dt)
    with torch.no_grad():
        target = solve(0.8)
    os.environ["TENSORDG_GEMM_BACKEND"] = backend
    speed = torch.tensor(1.1, device=device, dtype=x.dtype, requires_grad=True)
    optimizer = torch.optim.LBFGS([speed], max_iter=40, tolerance_grad=1e-12,
                                  tolerance_change=1e-15, line_search_fn="strong_wolfe")
    calls = 0
    def closure():
        nonlocal calls
        optimizer.zero_grad()
        loss = (solve(speed) - target).square().mean()
        loss.backward()
        calls += 1
        return loss
    def sync():
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(torch.device(device))
    sync()
    cuda = torch.device(device).type == 'cuda'
    if cuda:
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    optimizer.step(closure)
    sync()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) - baseline if cuda else None
    with torch.no_grad():
        loss = float((solve(speed)-target).square().mean())
    estimate = float(speed.detach())
    if not math.isfinite(estimate) or not math.isfinite(loss) or abs(estimate-0.8) > 1e-5 or loss > 1e-10:
        raise RuntimeError(f"inversion failed: {backend}, {estimate}, {loss}")
    return dict(backend=backend, cells=n, degree=degree, speed=estimate,
                absolute_error=abs(estimate-0.8), loss=loss, evaluations=calls,
                seconds=elapsed, peak_extra_bytes=peak)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    old = os.environ.get("TENSORDG_GEMM_BACKEND")
    try:
        rows = []
        for n in (16, 64):
            for p in (1, 2):
                for b in ("matmul", "flatten", "einsum", "custom_ad"):
                    run(args.device, n, p, b)  # untimed warmup
                    samples = [run(args.device, n, p, b) for _ in range(args.repeats)]
                    rows.append(dict(cells=n, degree=p, backend=b,
                                     median_seconds=statistics.median(r["seconds"] for r in samples),
                                     samples=samples))
    finally:
        if old is None:
            os.environ.pop("TENSORDG_GEMM_BACKEND", None)
        else:
            os.environ["TENSORDG_GEMM_BACKEND"] = old
    print(json.dumps(dict(device=args.device, torch_version=torch.__version__,
                          results=rows), indent=2))


if __name__ == "__main__":
    main()
