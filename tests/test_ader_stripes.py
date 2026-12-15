"""2D strip reflux, local rates, order, reference and reverse sensitivities."""
import math
import pytest
import torch

from benchmarks.goal_strips import reference, sensitivity, TIME
from tensordg.ader_stripes import Strips, mark_strips, _lift_x


@pytest.mark.parametrize("ids",[(),(0,),(2,3),(0,1,6,7),tuple(range(8))])
def test_conservation_for_arbitrary_modal_data(ids):
    grid = Strips(8,ids)
    x = torch.randn((grid.nx,8,4,4), generator=torch.Generator().manual_seed(292),
                    dtype=torch.float64)
    dt = grid.max_dt
    y = grid.local_step(x,dt)
    assert abs(float(grid.mass(y)-grid.mass(x))) < 1e-13
    one = torch.zeros_like(x)
    one[:,:,0,0] = 1.
    torch.testing.assert_close(grid.local_step(one,dt),one,rtol=0.,atol=1e-13)
    if not ids:
        assert torch.equal(y,grid.global_step(x,dt))
    elif len(ids)==8:
        assert torch.equal(y,grid.global_step(grid.global_step(x,dt/2),dt/2))
    else:
        assert not torch.equal(y,grid.global_step(grid.global_step(x,dt/2),dt/2))


def test_interface_flux_ledger():
    # Choose data for which a coarse outgoing face changes during a macro step.
    grid = Strips(8,(0,2,5))
    x = grid.project()
    dt = grid.max_dt
    c,f = grid.c, grid.f
    rows = grid._coeff(x[c],grid.h[c],dt)
    avg = grid._avg(rows)
    halves = [grid._avg(rows,0,.5),grid._avg(rows,.5,1)]
    assert (halves[0]-halves[1]).abs().max() > 1.e-4
    torch.testing.assert_close(avg,(halves[0]+halves[1])*.5,rtol=1e-13,atol=1e-14)
    # Independent balance of a single refined pair bounded by coarse and fine faces.
    left = int(f[0])-1  # periodic predecessor
    right = int(f[1])
    u1 = grid.local_step(x,dt)
    half_grid = grid.global_step(x,dt/2)
    outgoing = sum(grid._avg(grid._coeff(z[right:right+1],grid.h[right:right+1],
                                         dt/2)).sum(2)[0,:,0] for z in (x,half_grid))*.5
    incoming = avg[left,:, :,0].sum(-1)
    delta = ((u1-x)[f[:2],:,0,0]*grid.h[f[:2],None]).sum()
    assert abs(float(delta-dt*grid.velocity[0]*(incoming-outgoing).sum())) < 1e-13


def test_linear_vjp_and_lift():
    coarse,fine = Strips(8),Strips(8,tuple(range(8)))
    assert abs(float(fine.mass(_lift_x(coarse.project()))-coarse.mass(coarse.project()))) < 1e-13
    a = mark_strips(8,TIME,center=(.23,.45))
    b = mark_strips(8,TIME,center=(.81,.45))
    assert a["strips"] != b["strips"]
    assert max(abs(row["residual"]) for row in (a,b)) < 1e-13
    d = sensitivity()
    assert abs(d["ad"]-d["fd"]) < 1e-9


@pytest.mark.parametrize("local",[True,False])
def test_solution(local):
    errs = []
    for n in (8,16,32):
        mesh = Strips(n,mark_strips(n,TIME)["strips"])
        u,info = mesh.run(TIME,local)
        errs.append(mesh.error(u,TIME))
        assert info["mass"] <= 1e-13
        assert info["updates"] == (7 if local else 10)*n*n*info["steps"]//4
    assert all(math.log2(a/b)>3.75 for a,b in zip(errs,errs[1:]))
    assert abs(float((mesh.kernel()*u).sum())-reference(96)) < 5e-8


def test_unsafe():
    for ids in ((2,2),(8,),(-1,)):
        with pytest.raises(ValueError):
            Strips(8,ids)
    grid = Strips(8,(1,))
    with pytest.raises(ValueError):
        grid.global_step(grid.project(),grid.max_dt)
    with pytest.raises(ValueError):
        grid.run(.5,steps=1)
    with pytest.raises(ValueError):
        Strips(8,velocity=(-1.,.1))


def test_second_sensor_reference():
    from benchmarks import goal_confirmation as conf
    mesh = Strips(16,(),conf.VELOCITY)
    u,_ = mesh.run(conf.TIME)
    est = float((mesh.kernel(conf.CENTER,conf.WIDTH)*u).sum())
    assert abs(conf.reference(96)-conf.reference(144)) < 2e-13
    assert abs(est-conf.reference(144)) < 1e-5
