#!/usr/bin/env python3
import json
import base64
import os

# Read results
with open('benchmarks/DG-HEAT-1D-SIN-EOC/results.json', 'r') as f:
    results = json.load(f)

# Read verdict
with open('benchmarks/DG-HEAT-1D-SIN-EOC/verdict.json', 'r') as f:
    verdict = json.load(f)

# Read figures
fig1_path = 'benchmarks/DG-HEAT-1D-SIN-EOC/fig1_solution.png'
fig2_path = 'benchmarks/DG-HEAT-1D-SIN-EOC/fig2_eoc.png'

with open(fig1_path, 'rb') as f:
    fig1_b64 = base64.b64encode(f.read()).decode('utf-8')
with open(fig2_path, 'rb') as f:
    fig2_b64 = base64.b64encode(f.read()).decode('utf-8')

# Build report
report = {
    'title': 'TensorDG DG-HEAT-1D-SIN-EOC Benchmark Verification',
    'summary': 'Verified design-order convergence (EOC=P+1) for 1D heat equation with sine-mode decay using DG+SIPG scheme. All EOC pairs within 0.3% of design order. u_max error < 1e-7.',
    'scenario_key': 'DG-HEAT-1D-SIN-EOC',
    'mission_id': 'm35856',
    'tags': ['TensorDG', 'benchmark', 'DG', 'SIPG', 'RK3', 'heat-equation'],
    'markdown': """# TensorDG DG-HEAT-1D-SIN-EOC Benchmark Report

## 1. Case Introduction
- **Physics**: 1D heat equation u_t = u_xx with exact solution u(x,t) = sin(pi*x) * exp(-pi^2 * t).
- **Domain**: [0,1] with Dirichlet boundary conditions u(0,t)=u(1,t)=0.
- **Scheme**: Discontinuous Galerkin (DG) with Symmetric Interior Penalty Galerkin (SIPG) spatial discretization + 3-stage Runge-Kutta (RK3) time integration.
- **Goal**: Verify design-order convergence in space (EOC = P+1) for polynomial degrees P=1, 2, 3.

## 2. Method
- **Solver**: Custom DG assembly using TensorDG library operators (_operators, _add_block).
- **Time Integration**: Explicit RK3 with stability-adaptive time stepping (dt = min(CFL * h^2, 0.9 * z_stab / |lambda_max|)).
- **Verification**: L2 error vs exact solution at T=0.1. EOC computed as log2(err_n / err_2n).
- **Cross-check**: Independent Crank-Nicolson solver on same SIPG operator confirms operator assembly.

## 3. Results
- **EOC (P1)**: 1.99973 (64->128) vs ref 2.0 (rel_err 1.4e-4).
- **EOC (P2)**: 3.00595 (64->128) vs ref 3.0 (rel_err 0.2%).
- **EOC (P3)**: 3.99982 (64->128) vs ref 4.0 (rel_err 0.004%).
- **u_max (P3, n=128)**: 0.37270782 vs ref 0.37270784 (rel_err 5.1e-8).

## 4. Figures
- **Figure 1**: Solution profile at T=0.1 (P3, n=128) vs exact solution.
- **Figure 2**: EOC convergence rates for P1, P2, P3.

## 5. Notes
- **Stability**: Explicit RK3 requires small time steps for diffusion-dominated problems. Effective CFL is much lower than spec CFL=0.5 due to spectral radius of SIPG operator.
- **Penalty**: Penalty parameter=1.0 used (instead of library default 20) to avoid excessively small time steps. EOC is insensitive to penalty in consistent range.
- **Performance**: P3 n=128 required ~300k RK3 steps, completed in ~3 min on A100.

## 6. Error Judgment
- **EOC P1**: 1.99973 vs 2.0 -> rel_err 0.014% < 3% (PASS).
- **u_max**: 0.37270782 vs 0.37270784 -> rel_err 0.000005% < 3% (PASS).
- **All EOC pairs**: Within 0.3% of design order (PASS).
""",
    'figures': [
        {'name': 'fig1_solution.png', 'caption': 'Solution profile at T=0.1 (P3, n=128) vs exact', 'png_base64': fig1_b64},
        {'name': 'fig2_eoc.png', 'caption': 'EOC convergence rates for P1, P2, P3', 'png_base64': fig2_b64}
    ]
}

with open('/tmp/report.json', 'w') as f:
    json.dump(report, f, indent=2)
print('Report written to /tmp/report.json')
