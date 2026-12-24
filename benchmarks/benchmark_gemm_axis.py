"""Run: python -m benchmarks.benchmark_gemm_axis --device cpu (or cuda)."""
import argparse
import json
import statistics
import time

import torch
from tensordg.gemm import apply_axis


def run(device, cells, modes, repeats, train_operator):
    x = torch.randn(cells, modes, modes, dtype=torch.float64, device=device,
                    requires_grad=True)
    a = torch.randn(modes, modes, dtype=x.dtype, device=device, requires_grad=train_operator)
    inputs = (x, a) if train_operator else (x,)
    funcs = {"einsum": lambda: torch.einsum("eij,ki->ekj", x, a)}
    for backend in ("matmul", "flatten", "einsum", "custom_ad"):
        funcs["gemm_" + backend] = lambda backend=backend: apply_axis(x, a, 1, backend=backend)
    def sync():
        if x.is_cuda:
            torch.cuda.synchronize(x.device)
    ref = funcs["einsum"]()
    g = torch.randn_like(ref)
    expected = torch.autograd.grad(ref, inputs, g)
    for name, fn in funcs.items():
        if name == "einsum":
            continue
        actual = fn()
        torch.testing.assert_close(actual, ref)
        for lhs, rhs in zip(torch.autograd.grad(actual, inputs, g), expected):
            torch.testing.assert_close(lhs, rhs)
    del ref, actual, expected, lhs, rhs
    result = {}
    for name, fn in funcs.items():
        for mode in ("forward", "forward_backward"):
            times = []
            peaks = []
            for i in range(repeats + 3):
                sync()
                if x.is_cuda:
                    baseline = torch.cuda.memory_allocated(x.device)
                    torch.cuda.reset_peak_memory_stats(x.device)
                start = time.perf_counter()
                if mode == "forward":
                    with torch.no_grad():
                        y = fn()
                else:
                    y = fn()
                    torch.autograd.grad(y, inputs, g)
                sync()
                elapsed = time.perf_counter() - start
                if i >= 3:
                    times.append(elapsed)
                    if x.is_cuda:
                        peaks.append(torch.cuda.max_memory_allocated(x.device) - baseline)
                del y
            result[name + "_" + mode + "_seconds"] = statistics.median(times)
            if peaks:
                result[name + "_" + mode + "_peak_extra_bytes"] = max(peaks)
    for mode in ("forward", "forward_backward"):
        candidates = ("matmul", "flatten", "einsum", "custom_ad")
        result["fastest_observed_" + mode] = min(
            candidates, key=lambda b: result["gemm_" + b + "_" + mode + "_seconds"])
    return dict(cells=cells, modes=modes, train_operator=train_operator, **result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--repeats", type=int, default=10)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("repeats must be positive")
    torch.manual_seed(42)
    rows = [run(args.device, c, m, args.repeats, train)
            for c in (256, 4096, 16384) for m in (3, 5, 9)
            for train in (False, True)]
    print(json.dumps(dict(torch_version=torch.__version__, device=args.device,
                          dtype="float64", threads=torch.get_num_threads(),
                          gpu_name=torch.cuda.get_device_name(torch.device(args.device))
                          if torch.device(args.device).type == "cuda" else None,
                          repeats=args.repeats, results=rows), indent=2))


if __name__ == "__main__":
    main()
