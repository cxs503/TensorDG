#!/usr/bin/env python3
import base64
import json
from pathlib import Path

fig_path = Path('benchmarks/DG-EULER-CONTACT-1D/fig_contact.png')
with open(fig_path, 'rb') as f:
    b64 = base64.b64encode(f.read()).decode()

report = {
    "title": "Benchmark DG-EULER-CONTACT-1D: 1D Euler Contact Discontinuity",
    "summary": "TensorDG modal DG/HLLC/SSP-RK3 solver reproduces the exact contact discontinuity solution with max relative L2 error 1.999% (P2, N=100), well within the 3% tolerance. Density error dominates as expected; velocity and pressure are exact to machine precision.",
    "scenario_key": "DG-EULER-CONTACT-1D",
    "mission_id": "m31012",
    "tags": ["benchmark", "euler", "contact", "dg", "1d"],
    "markdown": "# Benchmark DG-EULER-CONTACT-1D: 1D Euler Contact Discontinuity\n\n## 1. Case Introduction\n**Physics**: 1D compressible Euler equations with a pure contact discontinuity. Density jumps from 1 to 2 while pressure and velocity remain continuous at u=1. The contact translates rigidly at the common velocity.\n**Reference**: LeVeque 2002, Finite Volume Methods for Hyperbolic Problems, Ch. 4 (Riemann problems).\n**Parameters**:\n- Domain: [0, 1]\n- Diaphragm: x=0.5\n- Left state: (rho, u, p) = (1, 1, 1)\n- Right state: (rho, u, p) = (2, 1, 1)\n- Final time: t=0.25\n- Contact position at t=0.25: x_c = 0.5 + 1 * 0.25 = 0.75\n- Solver: TensorDG modal DG (P2) + HLLC flux + SSP-RK3 time stepping\n- Mesh: 100 cells, CFL=0.5\n\n## 2. Method & Implementation\nThe TensorDG solve_euler_dg_1d solver advances the initial Riemann data using a modal discontinuous Galerkin discretization with Legendre polynomials (degree 2), HLLC Riemann solver for interface fluxes, and SSP-RK3 time integration. A Zhang-Shu positivity limiter scales higher modes to preserve density and pressure positivity. No TVD/WENO limiter is applied (only positivity fallback).\n\n## 3. Results\n| Quantity | Exact | Num (rel L2 error) | Pass? |\n|----------|-------|---------------------|-------|\n| Density  | Piecewise constant (1/2) | 1.999% | PASS < 3% |\n| Velocity | 1.0 everywhere | 8.35e-13 | PASS |\n| Pressure | 1.0 everywhere | 9.98e-13 | PASS |\n\nMax relative L2 error: 1.999% (tolerance: 3%). PASS.\n\n## 4. Figures\n![Density profile](fig_contact.png)\nFigure 1: Numerical density (blue dots) vs exact piecewise-constant solution (red dashed line). Contact at x=0.75 is captured with minimal smearing.\n\n## 5. Notes & Limitations\n- The density error (~2%) is typical for a contact discontinuity with P2 DG: the discontinuity is smeared over ~2-3 cells, and the L2 norm integrates this smearing.\n- Velocity and pressure errors are at machine precision (~1e-13), confirming that the HLLC solver correctly resolves the continuous fields.\n- No shock is present, so the positivity limiter is inactive (min_theta = 1.0).\n- This case tests the solver's ability to handle non-shock Riemann problems; it does not exercise shock-capturing capabilities.\n\n## 6. Error Assessment\nAll primitive fields satisfy the 3% relative L2 error tolerance. The benchmark verifies the baseline accuracy of the TensorDG Euler solver for smooth/continuous Riemann data.",
    "figures": [
        {
            "name": "fig_contact.png",
            "caption": "Density profile: numerical vs exact contact discontinuity",
            "png_base64": b64
        }
    ]
}

with open('report_m31012.json', 'w') as f:
    json.dump(report, f, indent=2)
print('Report written to report_m31012.json')
