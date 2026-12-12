"""C08 matched DG implicit solver benchmark, CPU FP64."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import scipy
import torch

from tensordg.burgers_1d import burgers_error
from tensordg.burgers_implicit import BurgersImplicitOperator, solve_burgers_implicit

MODES = ("analytic", "fd", "ad")


def timed(fn, repeats):
    fn()
    samples = []
    for _ in range(repeats):
        t = time.perf_counter(); result = fn(); samples.append(time.perf_counter()-t)
    return result, samples


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    data = dict(schema="adnum-c08/1", python=platform.python_version(), torch=torch.__version__,
                numpy=np.__version__, scipy=scipy.__version__, machine=platform.machine(),
                threads=1, dtype="float64", device="cpu", base="6a00f2c2a3ade9e6c41ef2dbf2d98e28421bebaa",
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), kernel=[], solves=[], temporal=[])
    if args.resume:
        path = Path("c08_evidence.json")
        saved = path.read_bytes()
        existing = json.loads(saved)
        for key in ("schema", "python", "torch", "numpy", "scipy", "machine", "threads", "dtype", "device", "base"):
            if existing[key] != data[key]:
                raise ValueError(f"incompatible resumed evidence: {key}")
        existing.setdefault("resume_history", []).append(dict(previous_sha256=hashlib.sha256(saved).hexdigest(), script_sha256=data["source_sha256"]))
        data = existing
    for n in (48, 384, 3072):
        op = BurgersImplicitOperator(n)
        u = torch.randn(n, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(23))
        ref = op.jacobian(u)
        for mode in MODES:
            if any(r["cells"] == n and r["backend"] == mode and len(r["seconds"]) == 7 for r in data["kernel"]):
                continue
            a, times = timed(lambda: op.jacobian(u, backend=mode), 7)
            err = float(np.linalg.norm((a-ref).data)/np.linalg.norm(ref.data))
            assert err < 1e-7
            data["kernel"].append(dict(cells=n, backend=mode, seconds=times, relative_error=err,
                                       colors=op.ncolors, nnz=a.nnz, csr_bytes=a.data.nbytes+a.indices.nbytes+a.indptr.nbytes))
            print("kernel", n, mode, statistics.median(times)*1e3, err, flush=True)
    for n in (16, 32, 64):
        steps = round(.1*n**1.5/.25)
        _, ref, _ = solve_burgers_implicit(n, nsteps=steps)
        for mode in MODES:
            if any(r["cells"] == n and r["backend"] == mode and len(r["samples"]) == 5 for r in data["solves"]):
                continue
            samples = []
            def work():
                x,u,meta = solve_burgers_implicit(n, nsteps=steps, derivative_backend=mode)
                error = burgers_error(x,u,.1)["relative_l2"]
                diff = float(torch.linalg.vector_norm(u-ref)/torch.linalg.vector_norm(ref))
                assert error < .03 and meta["mass_drift"] < 1e-12 and diff < 1e-10
                assert meta["max_final_residual"] <= 1e-11
                return x,u,meta,error,diff
            work()
            for _ in range(5):
                t=time.perf_counter(); x,u,meta,error,diff=work(); elapsed=time.perf_counter()-t
                samples.append(dict(seconds=elapsed,jacobian_seconds=meta["jacobian_seconds"],linear_seconds=meta["linear_seconds"],
                                    corrections=meta["corrections"],mass_drift=meta["mass_drift"],error=error,
                                    relative_backend_difference=diff,max_final_residual=meta["max_final_residual"]))
            row=dict(cells=n,backend=mode,steps=steps,dt=meta["dt"],samples=samples,histories=meta["histories"],
                     centers=x.tolist(),coeff=u.tolist())
            data["solves"].append(row)
            print("solve",n,mode,statistics.median(s["seconds"] for s in samples)*1e3,error,flush=True)
            Path("c08_evidence.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    _, ref, _ = solve_burgers_implicit(64, nsteps=512)
    for steps in (4,8,16,32,64):
        if any(r["steps"] == steps for r in data["temporal"]):
            continue
        x,u,meta = solve_burgers_implicit(64,nsteps=steps)
        row=dict(steps=steps,dt=meta["dt"],relative_to_fine_time=float(torch.linalg.vector_norm(u-ref)/torch.linalg.vector_norm(ref)),
                 exact_pde_error=burgers_error(x,u,.1)["relative_l2"],mass_drift=meta["mass_drift"],corrections=meta["corrections"])
        data["temporal"].append(row); print("time",row,flush=True)
    Path("c08_evidence.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
