import math

import numpy as np
import pytest
import torch

from tensordg.burgers_1d import burgers_error
from tensordg.burgers_implicit import BurgersImplicitOperator, solve_burgers_implicit


@pytest.mark.parametrize("n,degree", [(3, 0), (4, 1), (5, 2), (7, 3), (12, 2)])
def test_sparse_coloring_and_derivatives(n, degree):
    op = BurgersImplicitOperator(n, degree)
    u = torch.randn(n, degree+1, generator=torch.Generator().manual_seed(23), dtype=torch.float64)
    a = op.jacobian(u)
    ad = op.jacobian(u, backend="ad")
    fd = op.jacobian(u, backend="fd")
    assert a.nnz <= 3*n*(degree+1)**2
    assert np.linalg.norm((a-ad).data)/np.linalg.norm(a.data) < 1e-12
    assert np.linalg.norm((a-fd).data)/np.linalg.norm(a.data) < 1e-7
    direction = torch.cos(u)
    eps = 1e-7
    numerical = (op.rhs(u+eps*direction)-op.rhs(u-eps*direction))/(2*eps)
    np.testing.assert_allclose(a@direction.numpy().ravel(), numerical.numpy().ravel(), rtol=1e-6, atol=1e-5)
    mass = np.zeros(n*(degree+1)); mass[::degree+1] = 1
    np.testing.assert_allclose(mass@a, 0, atol=1e-11)


def test_tie_convention_and_zero_state():
    op = BurgersImplicitOperator(4, 0)
    for u in (torch.zeros(4, 1, dtype=torch.float64),
              torch.tensor([[1.], [-1.], [1.], [-1.]], dtype=torch.float64)):
        a = op.jacobian(u)
        ad = op.jacobian(u, backend="ad")
        np.testing.assert_allclose(a.toarray(), ad.toarray(), atol=1e-12)


@pytest.mark.parametrize("backend", ["analytic", "fd", "ad"])
def test_cn_solution(backend):
    x, u, meta = solve_burgers_implicit(32, final_time=.1, nsteps=72, derivative_backend=backend)
    assert burgers_error(x, u, .1)["relative_l2"] < .001
    assert meta["mass_drift"] < 1e-12
    assert meta["max_final_residual"] <= 1e-11
    _, ref, _ = solve_burgers_implicit(32, final_time=.1, nsteps=72)
    torch.testing.assert_close(u, ref, atol=1e-10, rtol=1e-10)


def test_spatial_order_and_no_ad(monkeypatch):
    import tensordg.burgers_implicit as module

    def forbidden(*args, **kwargs):
        raise AssertionError("AD unexpectedly called")
    monkeypatch.setattr(module, "jvp", forbidden)
    errors = []
    for n in (16, 32, 64):
        x, u, _ = solve_burgers_implicit(n, final_time=.1, nsteps=round(.1*n**1.5/.25))
        errors.append(burgers_error(x, u, .1)["relative_l2"])
    assert min(math.log2(a/b) for a,b in zip(errors, errors[1:])) > 2.7


def test_fail_closed():
    with pytest.raises(ValueError, match="pre-shock"):
        solve_burgers_implicit(8, final_time=.3)
    with pytest.raises(RuntimeError, match="Newton"):
        solve_burgers_implicit(8, nsteps=1, max_iterations=1, tolerance=1e-15)
