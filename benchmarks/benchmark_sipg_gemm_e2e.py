"""Run from current checkout with --baseline pointing to a pinned baseline worktree."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

WORKER = """
import json, sys, time, statistics, torch
from tensordg.sipg_matrixfree import solve_poisson_2d_matrixfree
n,p,device,repeats,output=sys.argv[1:]
def sync():
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(torch.device(device))
times=[]
for i in range(int(repeats)+1):
    sync()
    t=time.perf_counter()
    x,y,u,meta=solve_poisson_2d_matrixfree(ncells=int(n),degree=int(p),device=device)
    sync()
    if not meta['cg_converged']:
        raise RuntimeError('CG did not converge')
    if i:
        times.append(time.perf_counter()-t)
torch.save(u.detach().cpu(),output)
print(json.dumps(dict(seconds=statistics.median(times),iterations=meta['cg_iterations'],
                      relative_residual=meta['cg_relative_residual'])))
"""


def run(root, n, p, device, repeats, output, backend):
    env = dict(os.environ, PYTHONPATH=str(root), TENSORDG_GEMM_BACKEND=backend)
    result = subprocess.check_output(
        [sys.executable, "-c", WORKER, str(n), str(p), device, str(repeats), str(output)],
        cwd=root, env=env, text=True)
    return json.loads(result.strip().splitlines()[-1])


def sha(root):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def main():
    import torch
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--backends", nargs="+", choices=("matmul", "flatten", "einsum", "custom_ad"), default=["matmul", "flatten", "einsum", "custom_ad"])
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    current = Path(__file__).resolve().parents[1]
    baseline = args.baseline.resolve()
    if sha(baseline) != "c0572166a0d0726c72b45c047de4ae484149d5e9":
        parser.error("baseline must be pinned to pre-GEMM c0572166")
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        a, b = Path(tmp)/"baseline.pt", Path(tmp)/"current.pt"
        for n in (8, 16, 32):
            for p in (1, 2):
                ref = run(baseline, n, p, args.device, args.repeats, a, "matmul")
                reference = torch.load(a, weights_only=True)
                for backend in args.backends:
                    opt = run(current, n, p, args.device, args.repeats, b, backend)
                    torch.testing.assert_close(reference, torch.load(b, weights_only=True),
                                               rtol=1e-9, atol=1e-10)
                    rows.append(dict(cells=n, degree=p, backend=backend,
                                     baseline=ref, current=opt,
                                     speedup=ref["seconds"]/opt["seconds"]))
    print(json.dumps(dict(baseline_sha=sha(baseline), current_sha=sha(current),
                          device=args.device, results=rows), indent=2))


if __name__ == "__main__":
    main()
