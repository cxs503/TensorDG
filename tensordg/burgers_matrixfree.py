"""Matrix-free Newton linear corrections for the periodic Burgers DG operator."""
import numpy as np
import torch
from torch.func import jvp


def matrixfree_correction(op, u, residual, dt, *, backend="ad", rtol=1e-10):
    """Solve (I-dt/2 L'(u)) du=-residual without assembling a global matrix.

    The shared block-Jacobi preconditioner uses analytic local diagonal blocks.
    AD refers to the operator action, not an entirely AD-derived preconditioner.
    FD uses direction-normalized central perturbations. Fail closed on GMRES
    failure or an independently recomputed linear residual above tolerance.
    """
    from scipy.sparse.linalg import LinearOperator, gmres
    if backend not in {"analytic", "ad", "fd"}:
        raise ValueError("unknown matrix-free backend")
    if not (0 < rtol < 1 and dt > 0):
        raise ValueError("invalid linear solver controls")
    blocks = op._analytic(u)
    diagonal = torch.eye(op.m, dtype=u.dtype) - .5*dt*blocks[:, 1]
    size = u.numel()
    count = 0

    def action(v):
        q = torch.from_numpy(np.asarray(v)).reshape_as(u)
        if backend == "analytic":
            neighbors = torch.stack((q.roll(1, 0), q, q.roll(-1, 0)), 1)
            z = torch.einsum("csij,csj->ci", blocks, neighbors)
        elif backend == "ad":
            z = jvp(op.rhs, (u,), (q,))[1]
        else:
            scale = float(q.abs().max())
            if scale == 0:
                return np.zeros_like(v)
            eps = 1e-5*max(1., float(u.abs().max()))/scale
            z = (op.rhs(u+eps*q)-op.rhs(u-eps*q))/(2*eps)
        return (q-.5*dt*z).detach().numpy().reshape(-1)

    def precondition(v):
        q = torch.from_numpy(np.asarray(v)).reshape_as(u)
        return torch.linalg.solve(diagonal, q[..., None]).squeeze(-1).numpy().reshape(-1)

    def callback(_):
        nonlocal count
        count += 1

    rhs = -residual.detach().numpy().reshape(-1)
    A = LinearOperator((size, size), matvec=action, dtype=np.float64)
    M = LinearOperator((size, size), matvec=precondition, dtype=np.float64)
    x, info = gmres(A, rhs, M=M, rtol=rtol, atol=1e-13,
                    restart=min(40, size), maxiter=20, callback=callback,
                    callback_type="pr_norm")
    error = float(np.linalg.norm(action(x)-rhs))
    if info != 0 or not np.isfinite(error) or error > max(rtol*np.linalg.norm(rhs), 1e-13):
        raise RuntimeError(f"matrix-free GMRES failed: info={info}, residual={error}")
    return torch.from_numpy(x).reshape_as(u), count, error
