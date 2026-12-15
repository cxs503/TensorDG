import math
from dataclasses import replace

import pytest
import torch

from benchmarks.r20_vortex import CASES, FIELD, GOAL, assess, sensitivity
from tensordg import euler_dg_2d as native
from tensordg.temporal_budget import constrained, coverage
from tensordg.vortex_budget import Flow, Mesh, Plan, adapt, preview, uniform


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_original_rhs(degree):
    flow = Flow()
    g = Mesh(flow, uniform(flow, 6, degree))
    z, w, b, d, s = native.legendre_operators(degree, 5)
    ref = native._rhs(g.initial, b, d, w, s, 2.0, 2.0, (True, True))
    torch.testing.assert_close(g.rhs(g.initial), ref, atol=3e-13, rtol=1e-12)


@pytest.mark.parametrize("q", [2, 3, 4])
def test_mixed_hp(q):
    f = Flow(time=0.01)
    p = Plan(
        (-6.0, -3.0, 1.0, 4.0, 6.0),
        (-6.0, -4.0, 0.0, 6.0),
        ((1, 3, 2), (3, 2, 2), (2, 1, 2), (3, 1, 3)),
        4,
        q,
    )
    g = Mesh(f, p)
    u, _, drift = g.evolve(4, q)
    assert not torch.any(u * ~g.mask)
    assert max(drift) < 2e-11
    assert g.min_rho > 0 and g.min_p > 0 and 0 < g.max_cfl < 0.5


def test_constant_state():
    f = Flow()
    p = uniform(f, 6)
    g = Mesh(f, p)
    u = torch.zeros_like(g.initial)
    u[:, :, 0, 0, :] = torch.tensor([1.0, 0.2, 0.4, 3.0], dtype=torch.float64)
    assert g.rhs(u).abs().max() < 5e-13


def test_vortex_gradient():
    v = sensitivity(CASES[0])
    assert abs(v["ad"] - v["fd"]) < 1e-8


def test_reference():
    f = CASES[0]
    errors = []
    for n in (8, 16):
        p = uniform(f, n)
        mesh = Mesh(f, p)
        u, _, drift = mesh.evolve(p.steps, p.order)
        s = assess(mesh, u)
        errors.append(s["field"])
        assert abs(assess(mesh, u, 14)["reference"] - s["reference"]) < 1e-10
        assert max(drift) < 2e-10
    assert math.log2(errors[0] / errors[1]) > 3.4


def test_cap_and_temporal_tightening():
    f = CASES[0]
    _, _, r = adapt(f, 1e-7, 1e-6, degree=3, order=2, rounds=3, limits=(8, 32))
    assert r["status"] == "ROUND_CAP"
    assert [x.get("action") for x in r["history"]] == ["q", "dt", None]
    _, _, r = constrained(f, GOAL, FIELD, 5e-10, rounds=2)
    assert r["status"] == "ROUND_CAP" and r["history"][0]["action"] == "q"


@pytest.mark.parametrize("method", ["preview", "direct", "coverage", "uniform"])
def test_physical_gate(method):
    f = CASES[0]
    if method == "preview":
        m, u, d = preview(f, GOAL, FIELD)
        assert d["preview"]
    elif method == "coverage":
        m, u, d = coverage(f, GOAL, FIELD)
    else:
        m, u, d = adapt(f, GOAL, FIELD, method)
    assert d["status"] == "ESTIMATED"
    assert all(x["gate"] > 1 for x in d["history"][:-1])
    assert d["history"][-1]["gate"] <= 1
    score = assess(m, u, 14)
    assert score["field"] < FIELD and score["goal_error"] < GOAL


def test_unsafe():
    f = CASES[0]
    with pytest.raises(ValueError):
        Mesh(f, replace(uniform(f), steps=1))
    with pytest.raises(ValueError):
        adapt(f, 0.0, FIELD)
    with pytest.raises(ValueError):
        preview(f, GOAL, FIELD, rounds=0)
    with pytest.raises(ValueError):
        constrained(f, GOAL, FIELD, 2 * FIELD)
    g = Mesh(f, uniform(f))
    with pytest.raises(ArithmeticError):
        g.step(-g.initial, 0.001, 4)
