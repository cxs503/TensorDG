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
