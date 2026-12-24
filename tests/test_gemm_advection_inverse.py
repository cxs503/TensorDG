import pytest
import torch
from tensordg.differentiable import advance_advection_1d


@pytest.mark.parametrize("backend", ["flatten", "einsum", "custom_ad"])
def test_inverse_objective_backend(monkeypatch, backend):
    n, p = 16, 2
    generator = torch.Generator().manual_seed(42)
    initial = torch.randn(n, p+1, generator=generator, dtype=torch.float64)
    target = advance_advection_1d(initial, n, p, speed=0.8, nsteps=8, dt=0.001).detach()

    def evaluate(name):
        monkeypatch.setenv("TENSORDG_GEMM_BACKEND", name)
        x = initial.clone().requires_grad_()
        speed = torch.tensor(1.1, dtype=x.dtype, requires_grad=True)
        final = advance_advection_1d(x, n, p, speed=speed, nsteps=8, dt=0.001)
        loss = (final-target).square().mean()
        return (final, loss, *torch.autograd.grad(loss, (x, speed)))

    ref = evaluate("matmul")
    for actual, expected in zip(evaluate(backend), ref):
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
