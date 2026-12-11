#!/usr/bin/env python3
"""
Benchmark: DG-TG-NS-2D — 2D Taylor-Green vortex decay.

Runs the compressible Navier-Stokes DG solver on the Taylor-Green vortex
initial condition and compares kinetic energy decay and field errors
against the exact incompressible solution.

Usage:
    PYTHONPATH=. python3 benchmarks/DG-TG-NS-2D/run.py
"""
import sys
import os
import json
import numpy as np
import torch

# Add TensorDG to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tensordg'))

from tensordg.ns_dg_2d import solve_taylor_green_dg_2d, taylor_green_exact
from tensordg.euler_dg_2d import legendre_operators

# ---------------------------------------------------------------------------
# Benchmark parameters (from case.json)
# ---------------------------------------------------------------------------
RE = 100.0
CFL = 0.1
GAMMA = 1.4
DEGREE = 2
DOMAIN = ((0.0, 2.0 * np.pi), (0.0, 2.0 * np.pi))
NCELLS = (32, 32)  # Default: 32x32 (runs in <2min locally)
PRANDTL = 0.71
FINAL_TIME = 0.1
AMPLITUDE = 1.0  # u = sin(x)*cos(y) => max velocity = 1
WAVENUMBER = 1.0  # matches u = sin(x)*cos(y) on [0, 2pi]

# Kinematic viscosity: nu = U*L/Re. U=1 (max velocity), L=1 (characteristic length)
# Dynamic viscosity: mu = nu * rho, with rho = p/T = 1
NU = AMPLITUDE * 1.0 / RE  # = 0.01
MU = NU  # since rho = 1

# ---------------------------------------------------------------------------
# Exact solution reference values
# ---------------------------------------------------------------------------
EXACT_DECAY_RATE = 4.0 * NU * WAVENUMBER ** 2  # = 0.04
EXACT_E_RATIO = np.exp(-EXACT_DECAY_RATE * FINAL_TIME)  # = 0.996008

# ---------------------------------------------------------------------------
# Run solver
# ---------------------------------------------------------------------------
print("=" * 60)
print("Benchmark: DG-TG-NS-2D (2D Taylor-Green vortex decay)")
print("=" * 60)
print(f"  ncells       = {NCELLS}")
print(f"  degree       = {DEGREE}")
print(f"  final_time   = {FINAL_TIME}")
print(f"  amplitude    = {AMPLITUDE}")
print(f"  wavenumber   = {WAVENUMBER}")
print(f"  Re           = {RE}")
print(f"  nu (kinematic) = {NU}")
print(f"  mu (dynamic)   = {MU}")
print(f"  CFL          = {CFL}")
print(f"  domain       = {DOMAIN}")
print(f"  Exact decay rate = {EXACT_DECAY_RATE}")
print(f"  Exact E(t)/E0  = {EXACT_E_RATIO:.6f}")
print("-" * 60)

x, y, coeff, metadata = solve_taylor_green_dg_2d(
    ncells=NCELLS,
    degree=DEGREE,
    final_time=FINAL_TIME,
    amplitude=AMPLITUDE,
    wavenumber=WAVENUMBER,
    mu=MU,
    pressure=1.0,
    temperature=1.0,
    cfl=CFL,
    domain=DOMAIN,
    device='cpu',
    dtype=torch.float64,
)

steps = metadata.get('steps', 0)
dt = metadata.get('dt', 0)
print(f"  Solver completed: {steps} steps, dt={dt:.6e}")
print("-" * 60)

# ---------------------------------------------------------------------------
# Extract primitive fields from conservative modes
# ---------------------------------------------------------------------------
nodes, weights, basis, derivative, signs = legendre_operators(
    DEGREE, max(DEGREE + 2, 3), device=torch.device('cpu'), dtype=torch.float64
)
nx, ny = NCELLS
dx, dy = 2.0 * np.pi / nx, 2.0 * np.pi / ny

# Quadrature points (Gauss-Lobatto nodes for evaluation)
xq = x[:, None, None, None] + 0.5 * dx * nodes[None, None, :, None]
yq = y[None, :, None, None] + 0.5 * dy * nodes[None, None, None, :]

# Recover nodal values from modal coefficients
nodal = torch.einsum("xyklv,ak,bl->xyabv", coeff, basis, basis)
rho = nodal[..., 0].clamp_min(1e-12)
u_num = nodal[..., 1] / rho
v_num = nodal[..., 2] / rho
p_num = (GAMMA - 1.0) * (nodal[..., 3] - 0.5 * rho * (u_num ** 2 + v_num ** 2))

# ---------------------------------------------------------------------------
# Exact solution at t=FINAL_TIME
# ---------------------------------------------------------------------------
exact = taylor_green_exact(xq, yq, FINAL_TIME, AMPLITUDE, WAVENUMBER, NU, 1.0, 1.0)
u_ex = exact["velocity_x"]
v_ex = exact["velocity_y"]
p_ex = exact["pressure"]
rho_ex = exact["density"]

# ---------------------------------------------------------------------------
# Compute kinetic energy
# ---------------------------------------------------------------------------
quad_weights = torch.einsum("k,l->kl", weights, weights)  # shape (nq, nq)
dA = dx * dy

E_num = 0.0
E_ex = 0.0
E0_ex = 0.0
exact0 = taylor_green_exact(xq, yq, 0.0, AMPLITUDE, WAVENUMBER, NU, 1.0, 1.0)
for i in range(nx):
    for j in range(ny):
        E_num += float(torch.sum(rho[i, j] * (u_num[i, j] ** 2 + v_num[i, j] ** 2) * quad_weights) * dA)
        E_ex += float(torch.sum(rho_ex[i, j] * (u_ex[i, j] ** 2 + v_ex[i, j] ** 2) * quad_weights) * dA)
        E0_ex += float(torch.sum(exact0["density"][i, j] * (exact0["velocity_x"][i, j] ** 2 + exact0["velocity_y"][i, j] ** 2) * quad_weights) * dA)

E_ratio_num = E_num / E0_ex if E0_ex > 0 else 0.0
E_ratio_ex = E_ex / E0_ex if E0_ex > 0 else 0.0

print(f"  E0 (exact at t=0)  = {E0_ex:.6f}")
print(f"  E(t=0.1) (num)     = {E_num:.6f}")
print(f"  E(t=0.1) (exact)   = {E_ex:.6f}")
print(f"  E(t)/E0 (num)      = {E_ratio_num:.6f}")
print(f"  E(t)/E0 (exact)    = {E_ratio_ex:.6f}")
print(f"  E(t)/E0 (analytic) = {EXACT_E_RATIO:.6f}")
print("-" * 60)

# ---------------------------------------------------------------------------
# Compute L2 errors for velocity and pressure
# ---------------------------------------------------------------------------
def relative_l2(num, ex):
    """Relative L2 error: ||num - ex||_2 / ||ex||_2."""
    diff = num - ex
    num_err = float(torch.sqrt(torch.sum(diff ** 2 * quad_weights) * dA))
    ex_norm = float(torch.sqrt(torch.sum(ex ** 2 * quad_weights) * dA))
    return num_err / ex_norm if ex_norm > 0 else 0.0

err_u = relative_l2(u_num, u_ex)
err_v = relative_l2(v_num, v_ex)
err_p = relative_l2(p_num, p_ex)

# Vorticity: omega = dv/dx - du/dy
# Exact: omega = -2*A*k*sin(kx)*sin(ky)*exp(-2*nu*k^2*t)
du_dx = torch.zeros_like(u_num)
dv_dy = torch.zeros_like(v_num)
for i in range(nx):
    for j in range(ny):
        if i > 0 and i < nx - 1:
            du_dx[i, j] = (u_num[i+1, j] - u_num[i-1, j]) / (2 * dx)
        elif i == 0:
            du_dx[i, j] = (u_num[1, j] - u_num[-1, j]) / (2 * dx)
        else:
            du_dx[i, j] = (u_num[0, j] - u_num[-2, j]) / (2 * dx)
        if j > 0 and j < ny - 1:
            dv_dy[i, j] = (v_num[i, j+1] - v_num[i, j-1]) / (2 * dy)
        elif j == 0:
            dv_dy[i, j] = (v_num[i, 1] - v_num[i, -1]) / (2 * dy)
        else:
            dv_dy[i, j] = (v_num[i, 0] - v_num[i, -2]) / (2 * dy)

omega_num = dv_dy - du_dx
k = WAVENUMBER
A = AMPLITUDE
decay_vel = np.exp(-2.0 * NU * k**2 * FINAL_TIME)
omega_ex = -2.0 * A * k * torch.sin(k * xq) * torch.sin(k * yq) * decay_vel
err_omega = relative_l2(omega_num, omega_ex)

print(f"  L2 error u: {err_u:.6e}")
print(f"  L2 error v: {err_v:.6e}")
print(f"  L2 error p: {err_p:.6e}")
print(f"  L2 error omega: {err_omega:.6e}")
print("-" * 60)

# ---------------------------------------------------------------------------
# Compute kinetic energy decay rate from simulation
# ---------------------------------------------------------------------------
if E_ratio_num > 0 and FINAL_TIME > 0:
    decay_rate_num = -np.log(E_ratio_num) / FINAL_TIME
else:
    decay_rate_num = 0.0

print(f"  Decay rate (num): {decay_rate_num:.6f}")
print(f"  Decay rate (exact): {EXACT_DECAY_RATE:.6f}")
print("-" * 60)

# ---------------------------------------------------------------------------
# Verdict
# ---------------------------------------------------------------------------
rel_tol = 0.03

# Check kinetic energy ratio (primary metric per spec)
err_E = abs(E_ratio_num - EXACT_E_RATIO) / EXACT_E_RATIO
pass_E = err_E <= rel_tol

# Check decay rate (secondary metric)
err_decay = abs(decay_rate_num - EXACT_DECAY_RATE) / EXACT_DECAY_RATE
pass_decay = err_decay <= rel_tol

# Check velocity L2 errors
pass_u = err_u < 0.05
pass_v = err_v < 0.05
pass_p = err_p < 0.05

overall_pass = pass_E and pass_decay and pass_u and pass_v and pass_p

verdict = "PASS" if overall_pass else "FAIL"

print(f"  === VERDICT: {verdict} ===")
print(f"  E(t)/E0 error: {err_E:.6f} (tol={rel_tol}) {'PASS' if pass_E else 'FAIL'}")
print(f"  Decay rate error: {err_decay:.6f} (tol={rel_tol}) {'PASS' if pass_decay else 'FAIL'}")
print(f"  L2 error u: {err_u:.6e} {'PASS' if pass_u else 'FAIL'}")
print(f"  L2 error v: {err_v:.6e} {'PASS' if pass_v else 'FAIL'}")
print(f"  L2 error p: {err_p:.6e} {'PASS' if pass_p else 'FAIL'}")
print("=" * 60)

# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------
out_dir = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(out_dir, 'artifacts'), exist_ok=True)

results = {
    "mission_id": "m31361",
    "case": "DG-TG-NS-2D",
    "params": {
        "ncells": list(NCELLS),
        "degree": DEGREE,
        "final_time": FINAL_TIME,
        "amplitude": AMPLITUDE,
        "wavenumber": WAVENUMBER,
        "Re": RE,
        "nu": NU,
        "mu": MU,
        "cfl": CFL,
        "gamma": GAMMA,
        "prandtl": PRANDTL,
        "domain": [list(DOMAIN[0]), list(DOMAIN[1])]
    },
    "solver_output": {
        "steps": steps,
        "dt": dt
    },
    "energy": {
        "E0_exact": E0_ex,
        "E_t_num": E_num,
        "E_t_exact": E_ex,
        "E_ratio_num": E_ratio_num,
        "E_ratio_exact": EXACT_E_RATIO,
        "E_ratio_error": err_E,
        "decay_rate_num": decay_rate_num,
        "decay_rate_exact": EXACT_DECAY_RATE,
        "decay_rate_error": err_decay
    },
    "l2_errors": {
        "u": err_u,
        "v": err_v,
        "p": err_p,
        "omega": err_omega
    },
    "verdict": {
        "overall": verdict,
        "energy_ratio": {"pass": pass_E, "error": err_E, "tol": rel_tol},
        "decay_rate": {"pass": pass_decay, "error": err_decay, "tol": rel_tol},
        "velocity_u": {"pass": pass_u, "error": err_u, "tol": 0.05},
        "velocity_v": {"pass": pass_v, "error": err_v, "tol": 0.05},
        "pressure": {"pass": pass_p, "error": err_p, "tol": 0.05}
    }
}

with open(os.path.join(out_dir, 'results.json'), 'w') as f:
    json.dump(results, f, indent=2)

print(f"\nResults saved to {os.path.join(out_dir, 'results.json')}")

# ---------------------------------------------------------------------------
# Generate plots
# ---------------------------------------------------------------------------
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # u field (numerical, cell-averaged)
    u_avg = u_num.mean(axis=(2, 3)).numpy()
    v_avg = v_num.mean(axis=(2, 3)).numpy()
    p_avg = p_num.mean(axis=(2, 3)).numpy()

    X, Y = np.meshgrid(x.numpy(), y.numpy(), indexing='ij')

    im0 = axes[0, 0].pcolormesh(X, Y, u_avg, shading='auto', cmap='RdBu_r')
    axes[0, 0].set_title(f'u (num, cell-avg)')
    fig.colorbar(im0, ax=axes[0, 0])

    im1 = axes[0, 1].pcolormesh(X, Y, v_avg, shading='auto', cmap='RdBu_r')
    axes[0, 1].set_title(f'v (num, cell-avg)')
    fig.colorbar(im1, ax=axes[0, 1])

    im2 = axes[0, 2].pcolormesh(X, Y, p_avg, shading='auto', cmap='RdBu_r')
    axes[0, 2].set_title(f'p (num, cell-avg)')
    fig.colorbar(im2, ax=axes[0, 2])

    # u error
    u_err = (u_num - u_ex).mean(axis=(2, 3)).numpy()
    im3 = axes[1, 0].pcolormesh(X, Y, u_err, shading='auto', cmap='RdBu_r')
    axes[1, 0].set_title(f'u error (L2 rel={err_u:.4e})')
    fig.colorbar(im3, ax=axes[1, 0])

    # v error
    v_err = (v_num - v_ex).mean(axis=(2, 3)).numpy()
    im4 = axes[1, 1].pcolormesh(X, Y, v_err, shading='auto', cmap='RdBu_r')
    axes[1, 1].set_title(f'v error (L2 rel={err_v:.4e})')
    fig.colorbar(im4, ax=axes[1, 1])

    # p error
    p_err = (p_num - p_ex).mean(axis=(2, 3)).numpy()
    im5 = axes[1, 2].pcolormesh(X, Y, p_err, shading='auto', cmap='RdBu_r')
    axes[1, 2].set_title(f'p error (L2 rel={err_p:.4e})')
    fig.colorbar(im5, ax=axes[1, 2])

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'artifacts', 'tgv_fields.png'), dpi=150)
    plt.close()
    print("Plots saved to artifacts/tgv_fields.png")
except Exception as e:
    print(f"Plot generation skipped: {e}")
