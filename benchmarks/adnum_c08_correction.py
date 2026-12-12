"""Matched single Newton correction, independent analytic residual audit."""
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
import torch
from scipy.sparse import eye
from scipy.sparse.linalg import spsolve
from tensordg.burgers_implicit import BurgersImplicitOperator
from tensordg.burgers_matrixfree import matrixfree_correction


def main():
    torch.set_num_threads(1)
    data = dict(python=platform.python_version(), torch=torch.__version__, scipy=scipy.__version__,
                numpy=np.__version__, machine=platform.machine(), dtype='float64', threads=1,
                source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                (Path('tensordg/burgers_implicit.py'), Path('tensordg/burgers_matrixfree.py'), Path(__file__))}, rows=[])
    for n in (384, 3072, 24576):
        x = (torch.arange(n, dtype=torch.float64)+.5)/n
        u = torch.stack((.2+.8*torch.sin(2*torch.pi*x),
                         .01*torch.cos(2*torch.pi*x), .001*torch.sin(2*torch.pi*x)), 1)
        r = torch.cos(u)
        dt = .01/n
        op = BurgersImplicitOperator(n, 2)
        rhs = -r.numpy().ravel()
        J = eye(u.numel(), format='csr')-.5*dt*op.jacobian(u)
        ref = spsolve(J, rhs)
        for linear in ('direct', 'matrixfree'):
            for backend in ('analytic', 'fd', 'ad'):
                samples = []
                for repeat in range(6):
                    start = time.perf_counter()
                    try:
                        op = BurgersImplicitOperator(n, 2)
                        if linear == 'direct':
                            A = eye(u.numel(),format='csr')-.5*dt*op.jacobian(u, backend=backend)
                            du = spsolve(A, rhs)
                            count = None
                        else:
                            step, count, _ = matrixfree_correction(op,u,r,dt,backend=backend)
                            du = step.numpy().ravel()
                        elapsed = time.perf_counter()-start
                        residual = float(np.linalg.norm(J@du-rhs)/np.linalg.norm(rhs))
                        delta = float(np.linalg.norm(du-ref)/np.linalg.norm(ref))
                        row = dict(status='PASS' if max(residual,delta)<1e-8 else 'FAIL',
                                   seconds=elapsed, relative_true_residual=residual,
                                   relative_correction_error=delta, krylov_iterations=count)
                    except (RuntimeError, ValueError) as exc:
                        row = dict(status='FAIL', seconds=time.perf_counter()-start, reason=str(exc))
                    if repeat:
                        samples.append(row)
                data['rows'].append(dict(cells=n, dofs=3*n, dt=dt, linear=linear, backend=backend, samples=samples))
                print(n,linear,backend, [s['status'] for s in samples],
                      round(1000*np.median([s['seconds'] for s in samples]),3), flush=True)
                Path('c08_correction.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
