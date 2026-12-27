"""Benchmark: DG-HEAT-2D-POINT-SOURCE
2D heat equation with an impulsive point source (heat kernel / fundamental solution).

Physical problem (design spec DG-HEAT-2D-POINT-SOURCE):
    u_t = alpha * lap(u) + Q*delta(x)*delta(y)*delta(t)   on [-5,5]^2
    u = 0 on boundary (Dirichlet far-field),  u(x,0) = 0
Exact solution (free space, Carslaw & Jaeger 1959 Sec. 2.2):
    u(x,y,t) = Q/(4*pi*alpha*t) * exp(-r^2/(4*alpha*t)),  r^2 = x^2+y^2

The solver tensordg.transient_diffusion_2d.solve_transient_diffusion_2d assembles
on the unit square, so we map [-5,5]^2 -> [0,1]^2 with xi=(x+5)/10, tau=alpha*t/L^2:
    v_tau = lap(v) on [0,1]^2, v=0 on boundary,
    v(xi,0) = (Q/L^2) * delta(xi-0.5)*delta(eta-0.5)
The singular delta is regularized as a Gaussian of width sigma = h/2 (smallest
resolvable width); the solver L2-projects it onto the DG space. The exact solution
for the regularized initial data is the heat kernel convolved with the Gaussian,
which is again a heat kernel at a shifted time:
    v_exact(xi,eta,tau) = (Q/L^2) / (2*pi*(sigma^2+2*tau)) * exp(-r^2/(2*(sigma^2+2*tau)))
The ideal (unregularized) heat kernel is
    v_ideal(xi,eta,tau) = (Q/L^2) / (4*pi*tau) * exp(-r^2/(4*tau))

Primary metric: relative L2 error of the DG solution vs v_exact (the true exact
solution of the problem actually solved). Diagnostics: relative L2 vs v_ideal
(scheme error + regularization bias), regularization bias alone, peak, total heat.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from tensordg.transient_diffusion_2d import solve_transient_diffusion_2d
from tensordg.poisson_2d import _operators

with open(os.path.join(HERE, "case.json")) as f:
    CASE = json.load(f)

# ---------------- parameters ----------------
Q = float(CASE["params"]["Q"])
alpha = float(CASE["params"]["alpha"])
ncells = int(CASE["params"]["cells"][0])
degree = int(CASE["params"]["degree"])
t_end = float(CASE["params"]["final_time"])
L = float(CASE["solver_mapping"]["L"])          # physical domain length ([-5,5] -> 10)
tau_end = alpha * t_end / L ** 2                 # scaled final time
q_scaled = Q / L ** 2                            # scaled source strength
sigma = float(CASE["regularization"]["sigma"])   # Gaussian width (scaled coords)
theta = float(CASE["time_integration"]["theta"])
nsteps = int(CASE["time_integration"]["nsteps"])

hx = 1.0 / ncells
hy = 1.0 / ncells
center = (0.5, 0.5)

# ---------------- exact solutions (scaled coords) ----------------
def v_exact(xi, eta, tau):
    """Exact solution for the regularized (Gaussian) initial data."""
    r2 = (xi - center[0]) ** 2 + (eta - center[1]) ** 2
    S = sigma ** 2 + 2.0 * tau
    return (q_scaled / (2.0 * np.pi * S)) * torch.exp(-r2 / (2.0 * S))

def v_ideal(xi, eta, tau):
    """Ideal (unregularized) 2D heat kernel, scaled coords."""
    r2 = (xi - center[0]) ** 2 + (eta - center[1]) ** 2
    return (q_scaled / (4.0 * np.pi * tau)) * torch.exp(-r2 / (4.0 * tau))

# ---------------- initial condition (regularized delta) ----------------
def initial_temp(xi, eta):
    r2 = (xi - center[0]) ** 2 + (eta - center[1]) ** 2
    return (q_scaled / (2.0 * np.pi * sigma ** 2)) * torch.exp(-r2 / (2.0 * sigma ** 2))

# ---------------- run solver ----------------
times = np.linspace(0.0, tau_end, nsteps + 1)
x, y, coeffs = solve_transient_diffusion_2d(
    initial_temperature=initial_temp,
    times=times,
    ncells=ncells,
    degree=degree,
    capacity=1.0,
    theta=theta,
    # bc defaults to homogeneous Dirichlet on all four sides
)
coeff_final = coeffs[-1]

# ---------------- quadrature evaluation ----------------
dev, dtype = x.device, x.dtype
nodes, weights, phi, *_ = _operators(degree, dev, dtype)
xq = x[:, None, None, None] + 0.5 * hx * nodes[None, None, :, None]
yq = y[None, :, None, None] + 0.5 * hy * nodes[None, None, None, :]

numerical = torch.einsum("xykl,ak,bl->xyab", coeff_final, phi, phi)
ref_reg = v_exact(xq, yq, tau_end)
ref_id = v_ideal(xq, yq, tau_end)

w2 = weights[None, None, :, None] * weights[None, None, None, :]
scale = 0.25 * hx * hy

def rel_l2(num, ref):
    err2 = scale * torch.sum(w2 * (num - ref) ** 2)
    ref2 = scale * torch.sum(w2 * ref ** 2)
    e = float(torch.sqrt(err2).item())
    r = float(torch.sqrt(ref2).item())
    return e, r, (e / r if r > 0 else float("nan"))

abs_err_reg, ref_norm_reg, rel_l2_reg = rel_l2(numerical, ref_reg)
abs_err_id, ref_norm_id, rel_l2_id = rel_l2(numerical, ref_id)
# regularization bias: exact-regularized vs ideal heat kernel (no DG involved)
abs_bias, _, rel_bias = rel_l2(ref_reg, ref_id)

# ---------------- peak ----------------
peak_got = float(numerical.max().item())
peak_exact_reg = float(ref_reg.max().item())
peak_exact_id = float(v_ideal(torch.tensor(center[0], dtype=dtype),
                              torch.tensor(center[1], dtype=dtype),
                              torch.tensor(tau_end, dtype=dtype)).item())
# ideal peak in physical units (== scaled, since v = u pointwise)
peak_ideal_physical = Q / (4.0 * np.pi * alpha * t_end)

# ---------------- total heat ----------------
# coeff[:,:,0,0] is the cell average; integral over unit square = sum * hx*hy (scaled).
total_scaled = float((coeff_final[:, :, 0, 0].sum() * hx * hy).item())
total_heat_got = L ** 2 * total_scaled            # physical units
total_heat_ref = Q                                 # conserved injected heat

# ---------------- results ----------------
results = {
    "case": CASE["code"],
    "params": {
        "Q": Q, "alpha": alpha, "ncells": ncells, "degree": degree,
        "t_end_physical": t_end, "L": L, "tau_end_scaled": tau_end,
        "sigma": sigma, "sigma_over_h": sigma / hx,
        "theta": theta, "nsteps": nsteps,
    },
    "relative_l2_vs_regularized_exact": rel_l2_reg,
    "absolute_l2_vs_regularized_exact": abs_err_reg,
    "reference_l2_regularized_exact": ref_norm_reg,
    "relative_l2_vs_ideal_heat_kernel": rel_l2_id,
    "absolute_l2_vs_ideal_heat_kernel": abs_err_id,
    "reference_l2_ideal_heat_kernel": ref_norm_id,
    "regularization_bias_l2": rel_bias,
    "peak_got": peak_got,
    "peak_exact_regularized": peak_exact_reg,
    "peak_exact_ideal": peak_exact_id,
    "peak_ideal_physical": peak_ideal_physical,
    "peak_rel_error_vs_ideal": abs(peak_got - peak_ideal_physical) / peak_ideal_physical,
    "total_heat_got": total_heat_got,
    "total_heat_ref": total_heat_ref,
    "total_heat_rel_error": abs(total_heat_got - total_heat_ref) / total_heat_ref,
}

out = os.path.join(HERE, "results.json")
with open(out, "w") as f:
    json.dump(results, f, indent=2)

print(json.dumps(results, indent=2))
print("Results saved to", out)
