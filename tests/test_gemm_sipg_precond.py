import torch
from tensordg.sipg_matrixfree import _block_jacobi_precond


def test_batched_block_jacobi():
    generator = torch.Generator().manual_seed(42)
    a = torch.randn(5, 4, 4, generator=generator, dtype=torch.float64)
    blocks = a @ a.transpose(-1, -2) + torch.eye(4, dtype=a.dtype)
    v = torch.randn(20, generator=generator, dtype=a.dtype)
    actual = _block_jacobi_precond(list(blocks), 4, 20)(v)
    expected = torch.linalg.solve(blocks, v.reshape(5, 4, 1)).reshape(-1)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
