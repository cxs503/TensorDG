import math

import pytest
import torch

from tensordg.ader_burgers import AderBurgers, time_jet
from tensordg.goal_ader import (Goal, GoalGrid, _hand, adapt, bisect, evaluate, lift,
                                mark, schedule, taylor_jet, trajectory)

DT = torch.float64


def grid(n, power):
    return GoalGrid(tuple(i/n for i in range(n+1)), power)


@pytest.mark.parametrize("power", [1,2,3])
def test_jet_and_reverse(power):
    z = torch.randn(48,4, generator=torch.Generator().manual_seed(8), dtype=DT).requires_grad_()
    v = torch.randn(z.shape, generator=torch.Generator().manual_seed(42), dtype=DT)
    a = taylor_jet(z, power)
    b = _hand(z, power)
    torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(torch.autograd.grad(a,z,v)[0], torch.autograd.grad(b,z,v)[0],
                               rtol=1e-12, atol=1e-12)
    if power == 2:
        torch.testing.assert_close(a, time_jet(z, "ad"), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("power", [1,2,3])
def test_local_order(power):
    z = torch.tensor([[.73,.8,-.4,.2],[-.32,.8,.2,.1]], dtype=DT)
    u, a, b, c = z.unbind(-1)
    jets = taylor_jet(z, power)
    errors = []
    for dt in (.02, .01, .005):
        y = u
        for _ in range(25):
            x = -dt*y**(power-1)
            y = u+x*(a+x*(b/2+x*c/6))
        pred = jets @ z.new_tensor([1.,dt,dt*dt/2,dt**3/6])
        errors.append(float((pred-y).norm()))
    if power == 1:
        assert max(errors) < 1e-14
    else:
        assert min(math.log2(a/b) for a,b in zip(errors,errors[1:])) > 3.7


def test_legacy_and_new_burgers():
    old = AderBurgers(10)
    new = grid(10,2)
    ref, n = old.solve(.027, .22)
    for backend in ("analytic","taylor","ad"):
        u, steps = new.solve(.027, .22, backend)
        assert n == steps
        torch.testing.assert_close(u, ref, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("power", [1,2,3])
def test_nonuniform_mass_and_free_stream(power):
    g = GoalGrid((0., .25, .375, .5, .75, 1.),power)
    u = torch.zeros(g.cells,4,dtype=DT)
    u[:,0] = .54
    plan = schedule(g, .02, .22, 4)
    torch.testing.assert_close(trajectory(g, plan, "taylor", u)[-1],u,atol=1e-13,rtol=1e-13)
    r = evaluate(g,Goal(.42,.045,True),plan)
    assert r["mass_error"] < 1e-12
    assert abs(r["gap"]-r["spatial"]-r["temporal"]-r["remainder"]) < 1e-14


def test_linear_telescoping_with_nonuniform_time_and_mesh():
    g = GoalGrid((0.,.25,.375,.5,1.), 1)
    r = evaluate(g,Goal(.33),[(.002,2),(.001,4),(.003,2)])
    assert abs(r["remainder"]) < 2e-15
    assert abs(r["gap"]) > 1e-8


@pytest.mark.parametrize("power", [1,2,3])
def test_reverse_impulse_against_central_difference(power):
    g = grid(8,power)
    step = schedule(g,.019,.22,4)
    y = g.initial().requires_grad_()
    f = lambda v: g.observe(trajectory(g,step,"taylor",v)[-1], Goal(.55,.062,True))
    d = torch.randn(y.shape,dtype=DT,generator=torch.Generator().manual_seed(28))
    ad = (torch.autograd.grad(f(y),y)[0]*d).sum()
    h = 1e-6
    fd = (f(y.detach()+h*d)-f(y.detach()-h*d))/(2*h)
    assert math.isclose(float(ad),float(fd),abs_tol=2e-9,rel_tol=2e-7)


def test_sensor_moves_marks():
    g = grid(16,2)
    p = schedule(g, .012, .22, 4)
    marks = [mark(evaluate(g,Goal(x,.035),p)["cell_weights"]) for x in (.23,.78)]
    assert set(marks[0]).isdisjoint(marks[1])
    assert max(marks[0]) < 8 <= min(marks[1])


def test_weighted_transfer_conserves_integral():
    g = GoalGrid((0.,.125,.25,.5,1.))
    h = GoalGrid(bisect(g.edges,range(g.cells)))
    v = torch.randn(g.cells,4,dtype=DT,generator=torch.Generator().manual_seed(19))
    assert abs(g.mass(v)-h.mass(lift(v))) < 1e-14


def test_cancellation_and_cap():
    a = adapt(Goal(.47,.055),1e-7,final=.06,power=3,initial_order=2,max_rounds=1)
    r = a["history"][0]
    assert 2*abs(r["gap"]) < 1e-7 < r["indicator"]
    assert a["status"] == "ROUND_CAP"


def test_mixed_path():
    a = adapt(Goal(.53,.055),1e-7,final=.06,initial_order=2)
    h = a["history"]
    assert a["status"] == "ESTIMATED"
    assert any(x.get("marked_cells") for x in h)
    assert any(x.get("marked_steps") for x in h)
    assert any(set(x["orders"]) == {2,4} for x in h)
    assert all(math.isclose(math.fsum(x["dt"]),.06) for x in h)
    assert all(x["mass_error"] <= 1.e-12 for x in h)


def test_independent_observation():
    pytest.importorskip("scipy")
    from benchmarks.goal_reference import reference
    goal = Goal(.53,.055)
    result = reference(goal,2,.06)
    g = grid(32,2)
    u,_ = g.solve(.06)
    assert abs(float(g.observe(u,goal))-result["material"]) <= 1.e-7


@pytest.mark.parametrize("power", [1,2,3])
def test_spatial_convergence(power):
    errors = []
    for n in (12,24,48):
        g = grid(n,power)
        u,_ = g.solve(.03)
        exact = .2+.8*torch.sin(2*math.pi*g.xq)
        for _ in range(45):
            exact = .2+.8*torch.sin(2*math.pi*(g.xq-.03*exact**(power-1)))
        errors.append(float(torch.sqrt(((u@g.phi.T-exact).square()*g.weights).sum()/(2*n))))
    assert min(math.log2(a/b) for a,b in zip(errors,errors[1:])) > 3.55


@pytest.mark.parametrize("bad", [dict(final=.2),dict(final=.1,power=3),dict(cfl=.3),
                                 dict(max_rounds=0),dict(backend="unknown"),dict(initial_order=3),
                                 dict(policy="unknown"),dict(max_steps=1),dict(power=4)])
def test_invalid(bad):
    with pytest.raises(ValueError):
        adapt(Goal(),1.e-6,**bad)


def test_boundaries():
    with pytest.raises(ValueError):
        GoalGrid((0.,.4,.4,1.))
    with pytest.raises(ValueError):
        Goal(width=.0)
    with pytest.raises(ValueError):
        mark([1., math.nan])
    with pytest.raises(ValueError):
        taylor_jet(torch.full((1,4),math.inf,dtype=DT))
    with pytest.raises(ValueError):
        adapt(Goal(),math.nan)
    assert adapt(Goal(),1.e-16,max_cells=8)["status"] == "CELL_CAP"
    assert adapt(Goal(),1.e-16,max_steps=13)["status"] == "STEP_CAP"


def test_same_grid_native_jet_and_dual_parity():
    g = GoalGrid((0., .125, .25, .5, .75, 1.))
    p = [(.002,4),(.001,2)]
    a = evaluate(g,Goal(.57,.06),p,"ad")
    b = evaluate(g,Goal(.57,.06),p)
    for key in ("value","enriched","prediction","temporal","spatial"):
        assert abs(a[key]-b[key]) < 2e-13


def test_linear_forward_map_and_transpose():
    pytest.importorskip("scipy")
    from benchmarks.goal_control import N, DT as dt, linear_blocks, propagate, adjoint
    g = grid(N,1)
    d,left = linear_blocks()
    u = torch.randn(N,4,dtype=DT,generator=torch.Generator().manual_seed(16))
    torch.testing.assert_close(g.step(u,dt),u@d+u.roll(1,0)@left,rtol=1e-12,atol=1e-12)
    x = torch.zeros(10000,dtype=DT,requires_grad=True)
    z = propagate(g,x)[0]
    torch.testing.assert_close(torch.autograd.grad(z,x)[0],adjoint(g,(d,left),len(x)),
                               rtol=1e-11,atol=1e-15)


def test_frozen_plan_zero_shift():
    pytest.importorskip("scipy")
    from benchmarks.goal_reuse import replay,truth
    obs = Goal(.5,.06)
    solution = adapt(obs,1.e-4,policy="goal",final=.02)
    row = solution["history"][-1]
    value,drift = replay(row,2,obs,0.,"taylor")
    assert abs(value-solution["value"]) < 1.e-13
    assert drift < 1e-12
    assert abs(value-truth(obs,2,.02,0.)) < 1e-4
