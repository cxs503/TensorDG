import numpy as np
import pytest
import torch
from scipy.sparse import eye
from scipy.sparse.linalg import spsolve
from tensordg.burgers_implicit import BurgersImplicitOperator
from tensordg.burgers_matrixfree import matrixfree_correction

@pytest.mark.parametrize("backend", ["analytic", "ad", "fd"])
@pytest.mark.parametrize("n,p", [(7,1),(16,2),(32,3)])
def test_matrixfree_correction(backend,n,p):
    op=BurgersImplicitOperator(n,p)
    g=torch.Generator().manual_seed(42)
    u=torch.randn(n,p+1,dtype=torch.float64,generator=g)
    r=torch.randn(u.shape,dtype=u.dtype,generator=g)
    dt=.01/n
    J=eye(u.numel())-.5*dt*op.jacobian(u)
    ref=spsolve(J,-r.numpy().ravel())
    got,count,error=matrixfree_correction(op,u,r,dt,backend=backend)
    np.testing.assert_allclose(got.numpy().ravel(),ref,rtol=1e-8,atol=1e-9)
    assert count>0 and error<1e-8

def test_no_global_assembly(monkeypatch):
    op=BurgersImplicitOperator(8,2)
    def forbidden(*a,**kw):
        raise AssertionError("global assembly called")
    monkeypatch.setattr(op,"jacobian",forbidden)
    u=torch.ones(8,3,dtype=torch.float64)
    matrixfree_correction(op,u,u,.001,backend="ad")


@pytest.mark.parametrize("backend", ["analytic", "ad", "fd"])
def test_full_implicit_path(backend):
    from tensordg.burgers_implicit import solve_burgers_implicit
    from tensordg.burgers_1d import burgers_error
    x, u, meta = solve_burgers_implicit(16, nsteps=26,
        derivative_backend=backend, linear_backend="matrixfree")
    _, ref, _ = solve_burgers_implicit(16, nsteps=26)
    torch.testing.assert_close(u, ref, atol=1e-10, rtol=1e-10)
    assert meta["mass_drift"] < 1e-12
    assert meta["max_final_residual"] <= 1e-11
    assert burgers_error(x,u,.1)["relative_l2"] < .001
    assert meta["krylov_iterations"] > 0


def test_lazy_indices_and_diagonal_only():
    op = BurgersImplicitOperator(13, 2)
    u = torch.randn(13, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    assert op._rows is None and op._cols is None and op._seeds is None
    torch.testing.assert_close(op._analytic(u, diagonal_only=True), op._analytic(u)[:, 1])
    for backend in ("analytic", "ad", "fd"):
        matrixfree_correction(op, u, u, .001, backend=backend)
        assert op._rows is None and op._cols is None and op._seeds is None
    op.jacobian(u)
    assert op.rows.size == op.cols.size == 13 * 3 * 9


@pytest.mark.parametrize("backend", ["ad", "fd"])
def test_matrixfree_uses_only_diagonal_preconditioner(backend, monkeypatch):
    op = BurgersImplicitOperator(8, 2)
    original = op._analytic
    def diagonal_only(u, *, diagonal_only=False):
        assert diagonal_only
        return original(u, diagonal_only=True)
    monkeypatch.setattr(op, "_analytic", diagonal_only)
    u = torch.ones(8, 3, dtype=torch.float64)
    matrixfree_correction(op, u, u, .001, backend=backend)


def test_invalid_controls():
    op = BurgersImplicitOperator(8, 2)
    u = torch.ones(8, 3, dtype=torch.float64)
    with pytest.raises(ValueError, match="controls"):
        matrixfree_correction(op, u, u, float("inf"))
    with pytest.raises(ValueError, match="CPU FP64"):
        matrixfree_correction(op, u.float(), u.float(), .001)
    with pytest.raises(ValueError, match="non-finite"):
        matrixfree_correction(op, u, u * float("nan"), .001)
