import pytest
import torch

from tensordg.differentiable import advance_advection_1d


@pytest.mark.parametrize("backend,tol", [
    ("tensorphysics_fp64", 1e-12),
    ("tensorphysics_fp32", 1e-5),
])
def test_shared_vjp_advection(monkeypatch, backend, tol):
    pytest.importorskip("tensorphysics.mixed_vjp")
    n, degree = 16, 2
    x = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    u = torch.stack((torch.sin(2 * torch.pi * x),
                     torch.zeros_like(x), torch.zeros_like(x)), dim=1)
    u.requires_grad_()
    speed = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    results = []
    for selected in ("matmul", backend):
        monkeypatch.setenv("TENSORDG_GEMM_BACKEND", selected)
        y = advance_advection_1d(u, n, degree, speed, nsteps=20, dt=0.001)
        loss = (y[:, 0] * torch.cos(2 * torch.pi * x)).mean()
        gradients = torch.autograd.grad(loss, (u, speed))
        results.append((y, *gradients))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=1e-12, atol=1e-12)
    for ref, actual in zip(results[0][1:], results[1][1:]):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, ref, rtol=tol, atol=tol)
