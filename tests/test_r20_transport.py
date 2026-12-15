"""Native-vs-transformed regression, including genuinely dense discrete spectra."""

import pytest
import torch

from tensordg.ader_stripes import Strips, mark_strips
from tensordg.strip_blocks import solve, choose, uniform, _advance_operator


@pytest.mark.parametrize("ids", [(), (0, 2, 3, 7), tuple(range(8))])
@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("trim", [False, True])
def test_random_state(ids, local, trim):
    g = Strips(8, ids, (0.71, 0.38))
    u = torch.randn(
        (g.nx, g.n, 4, 4), generator=torch.Generator().manual_seed(81), dtype=torch.float64
    )
    v, _ = g.run(0.045, local, u)
    z, d = solve(g, 0.045, local, u, trim)
    torch.testing.assert_close(v, z, rtol=3e-12, atol=3e-13)
    assert d["terminal_mass"] < 1e-13


@pytest.mark.parametrize("n", [7, 10, 16])
def test_selection(n):
    args = (n, 0.055, (0.52, 0.34), 0.075, (0.58, 0.76))
    r = mark_strips(*args)
    a = choose(*args)
    assert r["strips"] == a["strips"]
    assert max(abs(x - y) for x, y in zip(r["weights"], a["weights"])) < 2e-13


def test_single_block_and_transpose():
    g = Strips(9)
    dt = g.max_dt
    a = g.project().requires_grad_()
    b = _advance_operator(g, dt)(a)
    c = g.global_step(a, dt)
    torch.testing.assert_close(b, c, atol=1e-14, rtol=1e-13)
    v = torch.randn_like(a)
    (db,) = torch.autograd.grad(b, a, v)
    (dc,) = torch.autograd.grad(c, a, v)
    torch.testing.assert_close(db, dc, atol=1e-14, rtol=1e-13)


def test_guards():
    g = Strips(8, (1,))
    with pytest.raises(ValueError):
        uniform(g, g.project(), 0.001, 8)
    with pytest.raises(ValueError):
        solve(g, 0.1, initial=g.project().requires_grad_())
    with pytest.raises(ValueError):
        choose(8, 0.04, window=0)
