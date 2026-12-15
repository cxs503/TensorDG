"""Export convergence, tangent, locality and conservative rejection diagnostics."""
import argparse
import math
from pathlib import Path

import torch

from benchmarks.goal_ader_study import encode
from tensordg.ader_burgers import time_jet
from tensordg.goal_ader import Goal, GoalGrid, adapt, evaluate, mark, schedule, taylor_jet, trajectory


def audit():
    torch.set_num_threads(1)
    series = []
    for power in (1,2,3):
        for n in (12,24,48):
            grid = GoalGrid(tuple(i/n for i in range(n+1)),power)
            u,steps = grid.solve(.03)
            hand,_ = grid.solve(.03,backend="analytic")
            x = grid.xq
            v = .2+.8*torch.sin(2*math.pi*x)
            for _ in range(45):
                v = .2+.8*torch.sin(2*math.pi*(x-.03*v**(power-1)))
            err = float(torch.sqrt(((u@grid.phi.T-v).square()*grid.weights).sum()/(2*n)))
            slope = math.log2(series[-1]["l2"]/err) if n>12 else None
            series.append(dict(power=power, n=n, steps=steps, l2=err, slope=slope,
                               mass=float(abs(grid.mass(u)-grid.mass(grid.initial()))),
                               hand=float(abs(u-hand).max())))
    grid = GoalGrid(tuple(i/16 for i in range(17)),2)
    plan = schedule(grid,.012,.22,4)
    sites = []
    for center in (.23,.78):
        r = evaluate(grid,Goal(center,.035),plan)
        sites.append(dict(center=center, weights=r["cell_weights"], marks=mark(r["cell_weights"],.75)))
    g = torch.Generator().manual_seed(1405)
    x = torch.randn(256,4,dtype=torch.float64,generator=g)
    v = time_jet(x,"ad")
    rel = [float((a-b).norm()/b.norm()) for a,b in zip(taylor_jet(x).T,v.T)]
    control = adapt(Goal(.47,.055),1.e-7,power=3,final=.06,initial_order=2,max_rounds=1)
    return dict(series=series, sensors=sites, nested_jvp_relative=rel, capped_control=control)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    with p.parse_args().out.open("x") as f:
        print(encode(audit()),file=f)
