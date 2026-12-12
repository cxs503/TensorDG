# Benchmark Verification Report: DG-ELASTIC-1D-LAYERED (R1)

## 1. Problem Description
**Case:** 1D d'Alembert stress pulse crossing a material interface (layered rod).
**Physics:** 1D linear elastodynamics (velocity-stress system) on a two-layer rod with an impedance jump at $x=2.0$. A right-going Gaussian stress pulse splits into reflected ($R$) and transmitted ($T$) waves.
**Exact Coefficients:**
- Reflection coefficient: $R = (Z_2 - Z_1) / (Z_1 + Z_2) = 0.6$ (for $Z_2/Z_1 = 4$).
- Transmission coefficient: $T = 2 Z_2 / (Z_1 + Z_2) = 1.6$ (for $Z_2/Z_1 = 4$).
**Reference Sources:** Achenbach 1973, *Wave Propagation in Elastic Solids*, Ch. 3; Graff 1975, *Wave Motion in Elastic Solids*.

## 2. Method and Implementation
**Solver:** TensorDG (Discontinuous Galerkin) with SSP-RK3 time stepping.
**Code Path:** `tensordg.elastic_1d_layered.solve_elastic_1d_layered`.
**Mesh:** 400 cells, polynomial degree $p=2$.
**Boundary Conditions:** Fixed-free.
**CFL:** 0.3.
**Measurement Time:** $t=1.4$ (after interface interaction, before return).
**Peak Extraction:** 3-point parabola refinement for sub-cell accuracy.

## 3. Parameters
| Parameter | Value |
|---|---|
| Length | 4.0 |
| Interface | 2.0 |
| $\rho_1, E_1$ | 1.0, 1.0 |
| $\rho_2, E_2$ | 4.0, 4.0 |
| $Z_2/Z_1$ | 4.0 |
| $N_{cells}$ | 400 |
| $p$ | 2 |
| CFL | 0.3 |
| $t_{measure}$ | 1.4 |

## 4. Results Comparison
| Quantity | Reference | Got (R1) | Rel. Error | Tolerance | Pass? |
|---|---|---|---|---|---|
| $R$ | 0.6 | 0.599935 | 0.011% | 2% | ✅ |
| $T$ | 1.6 | 1.599827 | 0.011% | 2% | ✅ |
| Field L2 | 0.0 | 0.000228 | 0.023% | 2% | ✅ |

**Energy Drift:** $3.13 \times 10^{-5}$ (well within 0.1% expectation for RK3).

## 5. Convergence and Sensitivity
**Convergence Ladder (from m31617):**
- $p$-convergence ($N=400$): $p1 \to L2=2.70e-2$, $p2 \to L2=2.28e-4$, $p3 \to L2=1.03e-5$.
- $h$-convergence ($p=2$): $N200 \to L2=3.84e-3$, $N400 \to L2=2.28e-4$, $N800 \to L2=2.38e-5$.
**Sensitivity:** The solution is robust to mesh refinement and polynomial order, showing expected spectral convergence.

## 6. Failure Modes and Artifacts
**Tamper Check:** No tampering detected. Reference values and tolerances are unchanged from the original specification.
**Independent Verification:** Reference values verified by 4 independent paths (hand algebra, repo closed-form, Riemann solver, independent FDTD).
**Artifacts:**
- `benchmarks/DG-ELASTIC-1D-LAYERED/results.json`
- `benchmarks/DG-ELASTIC-1D-LAYERED/verdict.json`
- `benchmarks/DG-ELASTIC-1D-LAYERED/profiles.npz`
- `benchmarks/DG-ELASTIC-1D-LAYERED/elastic_1d_layered_profiles.png`
- `benchmarks/DG-ELASTIC-1D-LAYERED/elastic_1d_layered_coefficients.png`

**Verdict:** PASS
