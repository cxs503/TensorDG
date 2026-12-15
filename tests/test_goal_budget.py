"""Regression and failure controls for matched R16--18 experiments."""
import math
import pytest
import torch

from tensordg.goal_budget import (Goal, Plan, actions, control, guarded, localize,
                                  split, start_plan)
from benchmarks.goal_holdout import CONTROLS, initial, inputs
from benchmarks.goal_reference import reference


@pytest.mark.parametrize("case", CONTROLS)
def test_observed_cancellation(case):
    o = initial(case)
    assert o["accept"] == [True,False] and not o["safe"]
    m,x,w,e,t,budget = case
    plan = start_plan(m,t)
    a,_ = split(plan,Goal(x,w,e),m,t,"analytic")
    assert a["indicator"] == o["split"]
    assert a["forward"] == 7*plan.size*plan.steps
    assert math.isclose(math.fsum(a["parts"]), a["fine"]-a["value"], abs_tol=1e-15)


@pytest.mark.parametrize("m",[1,2,3])
@pytest.mark.parametrize("degree",[2,3])
def test_tail(m,degree):
    plan = start_plan(m,.025,degree,4)
    r,tail = split(plan,Goal(.41,.06),m,.025,window=2*plan.steps)
    assert r["mass"] < 1e-13
    assert r["forward"] == (7 if degree == 3 else 9)*plan.steps*plan.size
    assert r["indicator"] >= 2*abs(r["fine"]-r["value"])-1e-15
    for k in (1,4,2*plan.steps):
        v = localize(tail,k)
        assert v["tape_steps"] == k and v["reverse"] == 2*k*plan.size
        assert math.fsum((v["adjoint_sum"],v["remainder"])) == pytest.approx(
            r["fine"]-r["half"],abs=1e-14)
        if m == 1:
            assert abs(v["remainder"]) < 1e-13
        assert len(v["weights"]) == plan.size and min(v["weights"]) >= 0
        assert math.fsum(v["weights"]) >= abs(v["adjoint_sum"])-1e-14
    with pytest.raises(ValueError):
        localize(tail,2*plan.steps+1)


def test_mixed_projection_mass_and_agreement():
    p = Plan((0.,.125,.25,.5,.75,1.), (2,3,3,2,3), 12, 2)
    a,_ = split(p,Goal(),2,.04,"taylor")
    b,_ = split(p,Goal(),2,.04,"analytic")
    assert p.dofs == 18
    assert a["mass"] < 1e-13
    for k in ("indicator","fine","raised","half","value"):
        assert a[k] == pytest.approx(b[k],abs=1e-14)


def test_cost_rank_and_caps():
    goal = Goal(.495,.04)
    p = start_plan(2,.06,2,2)
    r,tail = split(p,goal,2,.06)
    r.update(localize(tail))
    pool = actions(p,r,.06,[2,3,4],64,192)
    assert {entry[1] for entry in pool} == {"h","dt","p","q"}
    assert all(item[0] == item[3]/item[4] for item in pool)
    assert all(a[0]>=b[0] for a,b in zip(pool,pool[1:]))
    cap = control(goal,2,.06,1.e-7,"local",max_cells=8)
    assert cap["status"] == "PLAN_CAP"
    restart = guarded(goal,2,.06,1.e-7,max_rounds=1)
    assert restart["status"] == restart["first_status"] == "ROUND_CAP"
    assert restart["restart_after"] == 1 and len(restart["history"]) == 2


def test_postselected_time_dominated_case():
    # First R16 random draw with temporal > 3*spatial and split rejection.
    # Post-selection tests dt selection, not independent generalization.
    m,x,w,e,t,tol = list(inputs())[119]
    out = control(Goal(x,w,e),m,t,tol,"joint4")
    a,b = out["history"][:2]
    assert a["action"] == "dt" and a["steps"]*2 == b["steps"]
    assert a["edges"] == b["edges"]


@pytest.mark.parametrize("policy",["hand","uniform","local","full","joint","joint4","raw","joint_raw"])
def test_end_to_end(policy):
    goal = Goal(.314,.058)
    budget = 1e-7
    r = control(goal,1,.038,budget,policy)
    err = abs(r["value"]-reference(goal,1,.038)["material"])
    assert r["status"] == "ESTIMATED" and err <= budget
    assert r["history"][-1]["indicator"] <= budget
    assert all(h["indicator"]>budget for h in r["history"][:-1])
    assert r["history"][-1]["reverse"] == 0


def test_guarded_restarts_on_cap_only():
    goal = Goal(.385,.03)
    r = guarded(goal,2,.12,2e-7)
    assert r["first_status"] == "PLAN_CAP" and r["status"] == "ESTIMATED"
    assert r["history"][r["restart_after"]]["steps"] == 31
    assert abs(r["value"]-reference(goal,2,.12)["material"]) < 2e-7
    assert "first_status" not in guarded(goal,2,.12,1e-3)


def test_rejection():
    with pytest.raises(ValueError):
        control(Goal(),2,.06,float("nan"))
    with pytest.raises(ValueError):
        split(Plan((0.,.5,1.),(2,3),1,4),Goal(),1,.1)
    with pytest.raises(ValueError):
        Plan((0.,.5,1.),(2,2),1,3)
    with torch.inference_mode(),pytest.raises(ValueError):
        localize(split(start_plan(2,.03),Goal(),2,.03)[1])


def test_random_panel_size_and_monotonicity():
    cases = list(inputs())
    assert len(cases) == len(set(cases)) == 512
    for case in cases[::53]:
        o = initial(case)
        assert o["gap"] <= o["split"]+1.e-15
        assert not (o["accept"][1] and not o["accept"][0])


def test_actual_window_bound():
    p = start_plan(1,.038)
    full,large = split(p,Goal(),1,.038,window=2*p.steps)
    short,small = split(p,Goal(),1,.038,window=4)
    assert full["indicator"] == short["indicator"]
    assert len(small.low) == len(small.high) == 5
    assert torch.equal(small.low[0],large.low[-5])
    assert localize(large,4) == localize(small)
