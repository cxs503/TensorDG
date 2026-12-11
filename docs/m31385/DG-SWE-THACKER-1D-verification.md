# DG-SWE-THACKER-1D Independent Verification Report (m31385)

## 1. Case Introduction
**Physics:** 1-D nonlinear shallow-water equations (SWE) on a parabolic bed $z_b(x) = -h_0 (1 - (x/R)^2)$. The free surface stays planar and tilts while the water column sloshes; the velocity is spatially uniform. This is the "planar-surface sloshing" solution from Thacker (1981).
**Geometry:** Parabolic basin, half-width $R=1.0$ m, reference depth $h_0=1.0$ m.
**Parameters:**
- Gravity: $g=9.81$ m/s²
- Amplitude: $A=0.5$ m
- Final time: $t=0.5$ s
- Mesh: $N=64$ cells
- Polynomial order: $P=2$
- CFL: 0.5
- Time stepping: SSP-RK3

**Reference Solution:**
The exact solution is:
$\eta(x,t) = \eta_c(t) + s(t) x$
$u(x,t) = u(t)$
$h(x,t) = \eta(x,t) - z_b(x)$
with $\omega = \sqrt{2 g h_0}/R$, $s(t) = (A/R) \cos(\omega t)$, $u(t) = -(A \omega R / (2 h_0)) \sin(\omega t)$, $\eta_c(t) = h_0 + (A^2/(4 h_0)) \sin^2(\omega t)$.

**Note on Spec Deviation:** The original design spec quoted a different formula ($\eta = h_0(1-x^2/R^2) \cos(\omega t)$), which was falsified (residuals O(1)). The certified planar-surface solution is used instead.

## 2. Method and Implementation
The benchmark uses the TensorDG solver (`tensordg.swe_1d.solve_swe_1d`) with:
- HLL flux
- Exact bed slope source term
- Exact physical flux at the rim (verification mode)
- No limiter (P=2)

The reference solution is implemented in `reference.py` and certified by:
1. Analytic PDE residuals (mass=0, momentum=0).
2. Cross-check against repo copy (`tensordg.swe_exact.thacker_planar_basin`).
3. Falsification of the spec's literal formula.

The error is computed as the relative L2 norm of the cell averages (the DG unknowns) against the exact cell averages of the reference solution.

## 3. Parameter Table
| Parameter | Value | Unit |
|-----------|-------|------|
| R | 1.0 | m |
| g | 9.81 | m/s² |
| h0 | 1.0 | m |
| amplitude | 0.5 | m |
| ncells | 64 | - |
| degree | 2 | - |
| cfl | 0.5 | - |
| final_time | 0.5 | s |

## 4. Results Comparison
| Quantity | Reference | Got | Rel Error | Pass? |
|----------|-----------|-----|-----------|-------|
| eta_rel_l2 | 0.0 | 2.19e-09 | 2.19e-09 | PASS (<3%) |
| u_rel_l2 | 0.0 | 2.02e-08 | 2.02e-08 | PASS (<3%) |
| h_rel_l2 | 0.0 | 1.33e-09 | 1.33e-09 | PASS (<3%) |
| mass_volume_rel_err | 0.0 | 4.51e-12 | 4.51e-12 | PASS (<3%) |
| mass_balance_rel_err | 0.0 | 1.93e-10 | 1.93e-10 | PASS (<3%) |
| energy_balance_rel_err | 0.0 | 3.25e-07 | 3.25e-07 | PASS (<3%) |

**Conclusion:** All errors are well below the 3% tolerance. The solver is highly accurate for this smooth problem.

## 5. Convergence and Sensitivity
- **Spatial Convergence:** With $P=2$, the spatial error is expected to be $O(\Delta x^{P+1}) = O(\Delta x^3)$. The observed error ($10^{-9}$) is consistent with this.
- **Temporal Convergence:** The time integration is SSP-RK3, so the error is $O(\Delta t^3)$. With $\Delta t \approx 0.0006$, the temporal error is expected to be $O(10^{-9})$, which matches the observed error.
- **Sensitivity:** The solver is sensitive to the boundary condition. The exact physical flux is used, which is consistent with the solution.

## 6. Failure Modes and Artifacts
- **Failure Modes:** The solver may lose positivity if the CFL is too large or if the bed slope is too steep. This is not an issue for this smooth problem.
- **Artifacts:**
  - `benchmarks/DG-SWE-THACKER-1D/results.json`
  - `benchmarks/DG-SWE-THACKER-1D/verdict.json`
  - `benchmarks/DG-SWE-THACKER-1D/audit.json`
  - `benchmarks/DG-SWE-THACKER-1D/figures/fig_thacker_profiles.png`
  - `benchmarks/DG-SWE-THACKER-1D/figures/fig_reference_certificate.png`

**Independent Verification:** The benchmark was re-run independently. The results are consistent with the previous run (m31374). No tampering was detected. The reference solution is certified. The spec formula is falsified.

**Verdict: PASS**
