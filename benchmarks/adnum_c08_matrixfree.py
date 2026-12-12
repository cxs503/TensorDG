"""Matched direct and matrix-free C08 CPU comparison; independent mesh batches."""
import argparse
import json
import time
import platform
import hashlib
from pathlib import Path
import torch
import scipy
import numpy as np
from tensordg.burgers_implicit import solve_burgers_implicit
from tensordg.burgers_1d import burgers_error


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cells', type=int, choices=(16, 32, 64), nargs='+', default=[16, 32, 64])
    p.add_argument('--linear', choices=('direct', 'matrixfree'), nargs='+', default=['direct', 'matrixfree'])
    p.add_argument('--derivative', choices=('analytic', 'fd', 'ad'), nargs='+', default=['analytic', 'fd', 'ad'])
    p.add_argument('--output', default='c08_matrixfree.json')
    a = p.parse_args()
    torch.set_num_threads(1)
    data = dict(python=platform.python_version(), torch=torch.__version__, scipy=scipy.__version__,
                numpy=np.__version__, machine=platform.machine(), threads=1, dtype='float64',
                source_sha256={name: hashlib.sha256(Path(__file__).resolve().parents[1].joinpath(name).read_bytes()).hexdigest()
                               for name in ('tensordg/burgers_implicit.py', 'tensordg/burgers_matrixfree.py', 'benchmarks/adnum_c08_matrixfree.py')}, rows=[])
    for n in a.cells:
        steps = {16:26, 32:72, 64:205}[n]
        _, ref, _ = solve_burgers_implicit(n, nsteps=steps)
        for linear in a.linear:
            for derivative in a.derivative:
                kw = dict(ncells=n, nsteps=steps, linear_backend=linear, derivative_backend=derivative)
                samples = []
                for repeat in range(6):
                    t = time.perf_counter()
                    try:
                        x, u, meta = solve_burgers_implicit(**kw)
                        elapsed = time.perf_counter()-t
                        err = burgers_error(x, u, .1)['relative_l2']
                        delta = float(torch.linalg.vector_norm(u-ref)/torch.linalg.vector_norm(ref))
                        assert delta < 1e-9 and meta['mass_drift'] < 1e-12 and meta['max_final_residual'] <= 1e-11
                        row = dict(status='PASS', seconds=elapsed, error=err, relative_state_difference=delta, diagnostics=meta)
                    except (RuntimeError, AssertionError) as exc:
                        row = dict(status='FAIL', seconds=time.perf_counter()-t, reason=str(exc))
                    if repeat:
                        samples.append(row)
                data['rows'].append(dict(config=kw, samples=samples))
                Path(a.output).write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
                print(n, linear, derivative, [s['status'] for s in samples],
                      round(1000*np.median([s['seconds'] for s in samples]), 3), flush=True)


if __name__ == '__main__':
    main()
