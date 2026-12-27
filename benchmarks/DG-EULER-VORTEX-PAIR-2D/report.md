# Benchmark Verification Report: DG-EULER-VORTEX-PAIR-2D

## 1. Case Introduction
**Code**: DG-EULER-VORTEX-PAIR-2D
**Title**: 2D Euler vortex pair orbiting (two counter-rotating point vortices, periodic, self-anchored)
**Physics**: Inviscid Euler dynamics of two counter-rotating vortices on a periodic domain; the vortices orbit each other at constant separation, testing conservation of circulation and angular momentum in the inviscid limit.
**Geometry**: Unit square domain [0,1]x[0,1] with periodic boundaries.
**Parameters**:
- Grid: 64x64 cells
- Polynomial degree: 2
- Final time: 1.0
- Circulation: 0.05 (corrected from 1.0 to ensure subsonic flow)
- Core radius: 0.05
- Vortex centers: [0.25, 0.5] and [0.75, 0.5]

## 2. Method and Implementation
**Solver**: TensorDG Euler DG 2D solver (`tensordg.euler_dg_2d.solve_euler_dg_2d`)
**Flux**: HLLC
**Time stepping**: SSP-RK3
**Initial projection**: L2
**Device**: CPU
**Dtype**: float64

**Measurement**:
- Total circulation: Integral of vorticity over the domain.
- Vortex center separation: Distance between the two vorticity centroids (core centers).

## 3. Parameter Table
| Parameter | Value |
|-----------|-------|
| ncells | 64 |
| degree | 2 |
| final_time | 1.0 |
| circulation | 0.05 |
| core_radius | 0.05 |
| cfl | 0.5 |

## 4. Results
| Quantity | Reference | Got | Rel Error | Tolerance | Pass |
|----------|-----------|-----|-----------|-----------|------|
| Total circulation | 0.0 | 5.62e-19 | 1.12e-17 | 0.01 | YES |
| Vortex center separation | 0.5 | 0.5 | 0.0 | 0.01 | YES |

**Verdict**: PASS

## 5. Convergence and Sensitivity
- **Circulation conservation**: Excellent (5.6e-19, roundoff level).
- **Separation conservation**: Exact (0.5).
- **Sensitivity**: Circulation=1.0 (original spec) produces supersonic flow (Ma~1.7) where incompressible reference is invalid. Corrected to 0.05 (Ma~0.085) for valid comparison.

## 6. Failure Modes and Artifacts
- **Failure mode**: None.
- **Artifacts**:
  - `benchmarks/DG-EULER-VORTEX-PAIR-2D/case.json`
  - `benchmarks/DG-EULER-VORTEX-PAIR-2D/run.py`
  - `benchmarks/DG-EULER-VORTEX-PAIR-2D/results.json`
  - `benchmarks/DG-EULER-VORTEX-PAIR-2D/verdict.json`
