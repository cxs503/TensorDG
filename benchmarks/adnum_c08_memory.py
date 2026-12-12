"""CPU high-water RSS probe in separate processes for matched sparse Jacobians."""
import json
import resource
import subprocess
import sys
from pathlib import Path


def probe(n, mode):
    import torch
    from tensordg.burgers_implicit import BurgersImplicitOperator

    torch.set_num_threads(1)
    small = BurgersImplicitOperator(12)
    for _ in range(3):
        small.jacobian(torch.ones(12, 3, dtype=torch.float64), backend=mode)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    op = BurgersImplicitOperator(n)
    u = torch.randn(n, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(23))
    matrix = op.jacobian(u, backend=mode)
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(cells=n, backend=mode, baseline_kib=before, peak_kib=after,
                delta_kib=after-before, nnz=matrix.nnz,
                csr_bytes=matrix.data.nbytes+matrix.indices.nbytes+matrix.indptr.nbytes)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        print(json.dumps(probe(int(sys.argv[1]), sys.argv[2])))
    else:
        rows = []
        for n in (3072, 24576):
            for mode in ("analytic", "fd", "ad"):
                row = json.loads(subprocess.check_output([sys.executable, __file__, str(n), mode], text=True))
                rows.append(row)
                print(row, flush=True)
        Path("c08_memory.json").write_text(json.dumps(rows, indent=2)+"\n")
