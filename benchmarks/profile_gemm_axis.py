"""Profile reference and shared DG contractions outside timed benchmarks."""
import argparse
from pathlib import Path

import torch
from tensordg.gemm import apply_axis


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cells", type=int, default=4096)
    parser.add_argument("--degree", type=int, default=4)
    parser.add_argument("--output-dir", default="gemm-profile")
    args = parser.parse_args()
    device = torch.device(args.device)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    m = args.degree + 1
    x = torch.randn(args.cells, m, m, device=device, dtype=torch.float64,
                    requires_grad=True)
    a = torch.randn(m, m, device=device, dtype=x.dtype, requires_grad=True)
    g = torch.randn_like(x)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    funcs = {"einsum": lambda: torch.einsum("eij,ki->ekj", x, a),
             "gemm": lambda: apply_axis(x, a, 1)}
    for name, fn in funcs.items():
        for backward in (False, True):
            def step():
                if backward:
                    torch.autograd.grad(fn(), (x, a), g)
                else:
                    with torch.no_grad():
                        fn()
            for _ in range(3):
                step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            with torch.profiler.profile(activities=activities, record_shapes=True,
                                        profile_memory=True) as prof:
                step()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
            stem = name + ("-forward-backward" if backward else "-forward")
            prof.export_chrome_trace(str(out / (stem + ".json")))
            (out / (stem + ".txt")).write_text(
                prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=100),
                encoding="utf-8")


if __name__ == "__main__":
    main()
