import pytest
import torch
from tensordg.gemm import apply_axis, tensor_product


@pytest.mark.parametrize("backend", ["matmul", "flatten", "einsum"])
@pytest.mark.parametrize("axis", [0, 1, -1])
def test_backend_equivalence(backend, axis):
    x = torch.randn(3, 4, 5, dtype=torch.float64).transpose(0, 1).requires_grad_()
    a = torch.randn(7, x.shape[axis], dtype=x.dtype, requires_grad=True)
    y = apply_axis(x, a, axis, backend=backend)
    ref = torch.tensordot(x, a, dims=([axis], [1])).movedim(-1, axis)
    torch.testing.assert_close(y, ref)
    g = torch.randn_like(y)
    for actual, expected in zip(torch.autograd.grad(y, (x, a), g),
                                torch.autograd.grad(ref, (x, a), g)):
        torch.testing.assert_close(actual, expected)


def test_environment_and_explicit_override(monkeypatch):
    x = torch.randn(2, 3)
    a = torch.randn(4, 3)
    monkeypatch.setenv("TENSORDG_GEMM_BACKEND", "invalid")
    with pytest.raises(ValueError):
        apply_axis(x, a, -1)
    torch.testing.assert_close(tensor_product(x, [a], [-1], backend="einsum"), x @ a.T)
