"""Matched direct and matrix-free C08 CPU comparison. No precomputed timings."""
import json
import time
import platform
from pathlib import Path
import torch
from tensordg.burgers_implicit import solve_burgers_implicit
from tensordg.burgers_1d import burgers_error

def main():
    torch.set_num_threads(1)
    rows=[]
    for n, steps in ((16,26),(32,72),(64,205)):
        _, ref, _=solve_burgers_implicit(n,nsteps=steps)
        for linear in ("direct","matrixfree"):
            for derivative in ("analytic","fd","ad"):
                kw=dict(ncells=n,nsteps=steps,linear_backend=linear,derivative_backend=derivative)
                samples=[]
                for repeat in range(6):
                    t=time.perf_counter()
                    try:
                        x,u,meta=solve_burgers_implicit(**kw)
                        elapsed=time.perf_counter()-t
                        err=burgers_error(x,u,.1)["relative_l2"]
                        delta=float(torch.linalg.vector_norm(u-ref)/torch.linalg.vector_norm(ref))
                        assert delta<1e-9 and meta["mass_drift"]<1e-12 and meta["max_final_residual"]<=1e-11
                        row=dict(status="PASS",seconds=elapsed,error=err,relative_state_difference=delta,diagnostics=meta)
                    except (RuntimeError,AssertionError) as exc:
                        row=dict(status="FAIL",seconds=time.perf_counter()-t,reason=str(exc))
                    if repeat: samples.append(row)
                rows.append(dict(config=kw,samples=samples))
                Path("c08_matrixfree.json").write_text(json.dumps(dict(python=platform.python_version(),torch=torch.__version__,machine=platform.machine(),threads=1,rows=rows),indent=2,allow_nan=False))
if __name__=="__main__":main()
