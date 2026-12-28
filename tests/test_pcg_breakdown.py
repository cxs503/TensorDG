import pytest
import torch
from tensordg.sipg_matrixfree import _pcg

DT = torch.float64

@pytest.mark.parametrize('b', [[1., 1.], [0., 1.]])
def test_nonpositive_curvature(b):
    a = torch.diag(torch.tensor([1., -1.], dtype=DT))
    with pytest.raises(RuntimeError, match=r'PCG breakdown: p\^T A p'):
        _pcg(lambda v: a @ v, torch.tensor(b, dtype=DT), maxiter=4)

@pytest.mark.parametrize('scale', [0., -1., float('nan'), float('inf')])
def test_invalid_preconditioner(scale):
    with pytest.raises(RuntimeError, match='PCG breakdown: r'):
        _pcg(lambda v: v, torch.ones(2, dtype=DT), precond=lambda v: scale*v)

def test_nonfinite_operator():
    with pytest.raises(RuntimeError, match='PCG breakdown: nonfinite'):
        _pcg(lambda v: v*float('nan'), torch.ones(2, dtype=DT))

def test_spd_and_iteration_budget():
    a = torch.tensor([[4.,1.],[1.,3.]],dtype=DT)
    b = torch.tensor([1.,2.],dtype=DT)
    x, info = _pcg(lambda v:a@v,b)
    assert info['converged'] and torch.allclose(x, torch.linalg.solve(a,b), atol=1e-12, rtol=1e-12)
    for budget in (0,1):
        x, info = _pcg(lambda v:a@v,b,maxiter=budget)
        assert not info['converged'] and info['iterations']==budget
        assert torch.isfinite(x).all()

def test_zero_rhs():
    x, info = _pcg(lambda v:v,torch.zeros(2,dtype=DT),precond=lambda v: -v)
    assert info['converged'] and info['iterations']==0 and torch.count_nonzero(x)==0
