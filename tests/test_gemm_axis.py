import pytest
import torch

from tensordg.gemm import apply_axis, tensor_product


@pytest.mark.parametrize("axis", [0, 1, 2, -1])
def test_axis_matches_reference_and_gradients(axis):
    x = torch.randn(3, 4, 5, dtype=torch.float64).transpose(0, 1).requires_grad_()
    a = torch.randn(7, x.shape[axis], dtype=x.dtype, requires_grad=True)
    actual = apply_axis(x, a, axis)
    expected = torch.tensordot(x, a, dims=([axis], [1])).movedim(-1, axis)
    torch.testing.assert_close(actual, expected)
    g = torch.randn_like(actual)
    ga = torch.autograd.grad(actual, (x, a), g)
    ge = torch.autograd.grad(expected, (x, a), g)
    for lhs, rhs in zip(ga, ge):
        torch.testing.assert_close(lhs, rhs)


def test_tensor_product():
    x = torch.randn(8, 3, 4, dtype=torch.float64)
    a = torch.randn(5, 3, dtype=x.dtype)
    b = torch.randn(6, 4, dtype=x.dtype)
    torch.testing.assert_close(tensor_product(x, [a, b], [1, 2]),
                               torch.einsum("eij,ki,lj->ekl", x, a, b))


def test_gradcheck():
    x = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    a = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x, a: apply_axis(x, a, -1), (x, a))
