import sys
sys.path.insert(0, "/root/tp-agent/work/m31941")
import numpy as np
import torch
from tensordg.burgers_shock_1d import RiemannData, solve_burgers_shock

data = RiemannData(u_left=0.0, u_right=1.0, x0=0.0)
x, coeff, meta = solve_burgers_shock(
    ncells=200, degree=2, final_time=1.0, cfl=0.4,
    flux="rusanov", limiter=None, data=data, periodic=False,
    lower=-1.0, upper=2.0, device="cpu", dtype=torch.float64,
)
dx = meta["dx"]

def trace(cell, xi):
    c = coeff[cell].tolist()
    return sum(c[k] * np.polynomial.legendre.legval([xi], np.array([0.0]*k + [1.0]))[0]
               for k in range(3))

# x=0.5 is the right edge of cell 99 and left edge of cell 100
v99 = trace(99, +1.0)   # right trace of cell 99
v100 = trace(100, -1.0)  # left trace of cell 100
print("trace cell99 right edge:", v99)
print("trace cell100 left edge:", v100)
print("average:", 0.5 * (v99 + v100))
print("rel err (avg) vs 0.5:", abs(0.5 * (v99 + v100) - 0.5) / 0.5)
