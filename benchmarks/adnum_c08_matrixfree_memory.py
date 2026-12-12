"""Independent-process CPU RSS for one DG linear correction, Linux KiB."""
import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path


def probe(n, mode):
    import torch
    from scipy.sparse import eye
    from scipy.sparse.linalg import spsolve
    from tensordg.burgers_implicit import BurgersImplicitOperator
    from tensordg.burgers_matrixfree import matrixfree_correction
    torch.set_num_threads(1)

    def run(n):
        op = BurgersImplicitOperator(n, 2)
        x = (torch.arange(n, dtype=torch.float64)+.5)/n
        u = torch.stack((.2+.8*torch.sin(2*torch.pi*x),
                         .01*torch.cos(2*torch.pi*x), .001*torch.sin(2*torch.pi*x)), 1)
        r = torch.cos(u)
        dt = .01/n
        if mode == 'direct':
            J = eye(u.numel(), format='csr')-.5*dt*op.jacobian(u, backend='ad')
            du = spsolve(J, -r.numpy().ravel())
            residual = float(torch.linalg.vector_norm(torch.from_numpy(J@du)+r.ravel()))
            count = None
            csr_bytes = J.data.nbytes+J.indices.nbytes+J.indptr.nbytes
        else:
            du, count, residual = matrixfree_correction(op, u, r, dt, backend='ad')
            csr_bytes = 0
        return dict(residual=residual, krylov_iterations=count, csr_bytes=csr_bytes,
                    indices_bytes=0 if getattr(op,'_rows',None) is None and hasattr(op,'_rows')
                    else op.rows.nbytes+op.cols.nbytes, solution_norm=float(torch.linalg.vector_norm(torch.as_tensor(du))))

    for _ in range(3):
        run(12)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    start = time.perf_counter()
    result = run(n)
    elapsed = time.perf_counter()-start
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(cells=n, mode=mode, baseline_kib=before, peak_kib=after,
                delta_kib=after-before, seconds=elapsed, **result)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--probe', nargs=2)
    p.add_argument('--output',default='c08_matrixfree_memory.json')
    a=p.parse_args()
    if a.probe:
        print(json.dumps(probe(int(a.probe[0]),a.probe[1])))
    else:
        rows=[]
        for n in (384,3072,24576):
            for mode in ('direct','matrixfree'):
                row=json.loads(subprocess.check_output([sys.executable,__file__,'--probe',str(n),mode],text=True))
                rows.append(row);print(row,flush=True)
        Path(a.output).write_text(json.dumps(rows,indent=2)+'\n')
