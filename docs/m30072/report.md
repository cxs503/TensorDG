# Benchmark Audit Report: DG-VISCOUS-BURGERS-COLEHOPF (m30072)

## 1. Case Introduction
**Physics**: Periodic viscous Burgers equation $u_t + (u^2/2)_x = \nu u_{xx}$ on $[0, 1]$ with $u_0 = \sin(2\pi x)$.
**Reference**: Cole-Hopf exact solution via heat kernel convolution and independent FFT implementation.
**Purpose**: Verify joint operator (nonlinear flux + SIPG diffusion) in unsteady march against analysis.

## 2. Method & Implementation
**Solver**: TensorDG with RK4 time integration.
**Spatial**: DG with SIPG diffusion (penalty $\sigma = 20 (p+1)^2/h$).
**Reference**: `exact_solution` (midpoint quadrature) and `exact_solution_fourier` (FFT) agree to round-off.

## 3. Parameter Table
| Parameter | Value |
|-----------|-------|
| $\nu$ | 0.05 |
| Cells | 16 |
| Degree | 2 |
| Final Time | 0.2 |
| Penalty | 20.0 |
| Boundary | Periodic |

## 4. Results Comparison
| Quantity | Got | Tolerance | Pass |
|----------|-----|-----------|------|
| Relative L2 Error | 1.245784e-03 | 0.03 | ✅ |
| Total Mass | -3.90e-17 | 1e-10 | ✅ |
| Energy Decay | 0.101950 < 0.25 | - | ✅ |
| P2 Order (8->16) | 2.1476 | > 1.9 | ✅ |
| P1 Order (8->16) | 2.0462 | > 1.8 | ✅ |

## 5. Convergence & Sensitivity
- **P2 Order**: 2.1476 (expected ~3.0, reduced due to internal layer formation at $t=0.2$).
- **P1 Order**: 2.0462 (expected ~2.0).
- **Energy**: Decays from 0.25 to 0.102, consistent with viscous dissipation.

## 6. Failure Modes & Artifacts
- **Tamper Check**: Clean. No modifications to tolerances or reference values.
- **Reproducibility**: Fresh run matches previous run (m30061) exactly.
- **Artifacts**: `benchmarks/DG-VISCOUS-BURGERS-COLEHOPF/audit.json`, `results.json`, `verdict.json`, `figures_comparison.png`.

**Verdict**: PASS
