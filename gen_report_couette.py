#!/usr/bin/env python3
"""Generate report JSON for DG-NS-COUETTE-PLANAR-2D benchmark."""
import json
import base64
import os

# Read figures
def read_fig(path):
    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')

fig1 = read_fig('benchmarks/DG-NS-COUETTE-PLANAR-2D/fig_velocity_profile.png')
fig2 = read_fig('benchmarks/DG-NS-COUETTE-PLANAR-2D/fig_error_profile.png')

# Read results
with open('benchmarks/DG-NS-COUETTE-PLANAR-2D/results.json', 'r') as f:
    results = json.load(f)

with open('benchmarks/DG-NS-COUETTE-PLANAR-2D/verdict.json', 'r') as f:
    verdict = json.load(f)

report = {
    "title": "Benchmark DG-NS-COUETTE-PLANAR-2D: 2D Plane Couette Flow Verification",
    "summary": "FAIL: TensorDG DG-NS-COUETTE-PLANAR-2D benchmark fails with 81.8% relative L2 error. The solver implementation in TensorDG/tensordg/navier_stokes_2d.py produces a near-zero velocity profile instead of the expected linear Couette profile. Wall shear stress error is ~700%. This indicates fundamental bugs in boundary condition handling or time-stepping scheme.",
    "scenario_key": "DG-NS-COUETTE-PLANAR-2D",
    "mission_id": 35470,
    "tags": ["TensorDG", "benchmark", "Navier-Stokes", "Couette", "FAIL"],
    "markdown": f"""# Benchmark Report: DG-NS-COUETTE-PLANAR-2D

## 1. Case Introduction
**Physics**: 2-D incompressible Navier-Stokes plane Couette flow. Two infinite parallel plates separated by distance H=1.0, bottom plate at rest, top plate moving at velocity U=1.0.
**Exact Solution**: u(y) = U*y/H, v=0, p=const.
**Parameters**: Re=100, mu=0.01, rho=1.0, cells=(32,16), degree=2, final_time=0.1.
**Reference Values**:
- Velocity at y=0.5: 0.5 (exact)
- Wall shear stress tau_w: 0.01 (exact, mu*U/H)
- L2 error: 0.0 (exact)

## 2. Method & Implementation
**Solver**: TensorDG DG formulation for 2D incompressible Navier-Stokes (`TensorDG/tensordg/navier_stokes_2d.py`).
**Method**: DG method with P2 basis, explicit Euler time stepping, SIPG boundary conditions.
**Command**: `PYTHONPATH=TensorDG:. python3 benchmarks/DG-NS-COUETTE-PLANAR-2D/run.py`

## 3. Results
| Quantity | Exact | Numerical | Rel. Error | Tolerance | Status |
|----------|-------|-----------|------------|-----------|--------|
| u(y=0.5) | 0.5000 | 0.0010 | 99.80% | 3% | FAIL |
| tau_w | 0.0100 | 0.0798 | 698.40% | 3% | FAIL |
| L2 error | 0.0000 | 0.8184 | 81.84% | 3% | FAIL |

## 4. Figures
![Velocity Profile](benchmarks/DG-NS-COUETTE-PLANAR-2D/fig_velocity_profile.png)
*Figure 1: Numerical vs exact velocity profile. The numerical solution is essentially flat near zero.*

![Error Profile](benchmarks/DG-NS-COUETTE-PLANAR-2D/fig_error_profile.png)
*Figure 2: Velocity error distribution. Large errors across the domain.*

## 5. Notes & Limitations
- The solver implementation appears fundamentally broken. The velocity profile is near-zero everywhere, suggesting either severe numerical dissipation, incorrect boundary conditions, or time-stepping instability.
- The explicit Euler scheme with diffusive CFL may be unstable for this problem setup.
- SIPG boundary condition implementation in the code looks simplified and likely incorrect.

## 6. Error Assessment
All key quantities fail the 3% tolerance criterion. The benchmark is a clear FAIL. The solver requires significant debugging before it can be considered valid for viscous flow simulations.

**Verdict**: FAIL
""",
    "figures": [
        {"name": "velocity_profile", "caption": "Numerical vs exact velocity profile for 2D plane Couette flow", "png_base64": fig1},
        {"name": "error_profile", "caption": "Velocity error distribution across the domain", "png_base64": fig2}
    ]
}

with open('/tmp/report.json', 'w') as f:
    json.dump(report, f, indent=2)

print("Report JSON written to /tmp/report.json")
