import sys
sys.path.insert(0, "/root/tp-agent/work/m31941")
import numpy as np
import torch
from tensordg.burgers_shock_1d import RiemannData, exact_solution

data = RiemannData(u_left=0.0, u_right=1.0, x0=0.0)

# fine-grid reference integral of u_ex^2 on [-1, 2] at t=1
N = 2_000_000
x = np.linspace(-1.0, 2.0, N)
u = np.where(x < 0, 0.0, np.where(x < 1, x, 1.0))
print("fine-grid ||u||^2 =", np.trapezoid(u**2, x), " (expect 1/3 = 0.3333)")

# now the quadrature-based norm as in run.py
ncells, degree, nq = 200, 2, 7
dx = 3.0 / ncells
x_c = -1.0 + (np.arange(ncells) + 0.5) * dx
nodes_np, weights_np = np.polynomial.legendre.leggauss(nq)
xq = x_c[:, None] + 0.5 * dx * nodes_np[None, :]
u_ex = exact_solution(torch.as_tensor(xq, dtype=torch.float64), 1.0, data).numpy()
norm2 = 0.5 * dx * np.sum(weights_np[None, :] * u_ex**2)
print("quadrature ||u||^2 =", norm2)

# check exact_solution values at a few points
for xx in (-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
    print(f"u_ex({xx}) =", float(exact_solution(torch.tensor([xx], dtype=torch.float64), 1.0, data)))
