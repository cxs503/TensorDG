import pytest
import torch
from tensordg.gemm import apply_axis


@pytest.mark.parametrize("train_operator", [False, True])
def test_custom_ad(train_operator):
    x = torch.randn(2, 3, 4, dtype=torch.float64).transpose(0, 1).requires_grad_()
    a = torch.randn(5, 3, dtype=x.dtype, requires_grad=train_operator)
    def fn(x, a):
        return apply_axis(x, a, 0, backend="custom_ad")
    torch.testing.assert_close(fn(x, a), apply_axis(x, a, 0, backend="einsum"))
    assert torch.autograd.gradcheck(fn, (x, a))
    assert torch.autograd.gradgradcheck(fn, (x, a))
