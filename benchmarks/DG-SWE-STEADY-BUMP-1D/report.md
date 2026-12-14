# Benchmark Report: DG-SWE-STEADY-BUMP-1D

## 1. Case Introduction

**Title:** 1D steady subcritical shallow-water flow over a parabolic bump (well-balanced moving steady state)

**Physics:** This benchmark tests the well-balanced (WB) property of the TensorDG shallow water equations (SWE) solver for a *moving* steady state. The flow is subcritical with a constant discharge $q = 4.42 \, \text{m}^2/\text{s}$ over a parabolic bump $z_b(x) = 0.2(1 - ((x-10)/2)^2)$ for $8 \le x \le 12$. The downstream depth is $h(25) = 2.0 \, \text{m}$. The Bernoulli head $H = z_b + h + q^2/(2gh^2)$ is constant throughout the domain.

**Reference:** Goutal & Maurel (1997), *Proceedings of the 2nd Workshop on Dam-Break Wave Simulation*, EDF, HE-43/97/016/B; Garcia-Navarro & Vazquez-Cendon (2000), *Computers & Fluids* 29, 951-979.

**Parameters:**
| Parameter | Value | Unit |
|-----------|-------|------|
| Domain | $[0, 25]$ | m |
| Ncells | 100 | - |
| Degree | 2 | - |
| Discharge $q$ | 4.42 | m²/s |
| Downstream depth $h(25)$ | 2.0 | m |
| Gravity $g$ | 9.81 | m/s² |
| Tolerance | 0.02 | - |

## 2. Methodology

**Method:** The benchmark evaluates the semi-discrete steady-state defect of the TensorDG SWE solver. The defect is the residual of the discrete operator evaluated on the exact steady-state solution. For a well-balanced scheme, this defect should be close to zero (within discretization error).

**Process:**
1.  Compute the exact subcritical steady-state solution using `tensordg.swe_steady_bump.bump_steady_state`.
2.  Compute the steady-state defect using `tensordg.swe_steady_bump.steady_state_defect` with `well_balanced=True`.
3.  Compare the defect against the tolerance ($0.02$).
4.  Verify the exact solution against reference values.

**Toolchain:** TensorDG (PyTorch-based DG solver), Python 3, NumPy, SciPy, Matplotlib.

## 3. Computational Results

**Exact Solution:**
| Quantity | Reference | Computed | Rel. Error |
|----------|-----------|----------|------------|
| Bernoulli Head $H$ | 2.248935 | 2.248935 | 1.07e-07 |
| Depth at Crest $h(10)$ | 1.707347 | 1.707356 | 5.17e-06 |
| Froude Number at Crest $Fr$ | 0.632565 | 0.632560 | 7.95e-06 |

**Steady-State Defect:**
| Quantity | Value | Tolerance | Pass? |
|----------|-------|-----------|-------|
| Defect $h$ | 1.16e-14 | 0.02 | Yes |
| Defect $hu$ | 1.999e-04 | 0.02 | Yes |

## 4. Results Figures

**Figure 1: Free surface and bed**

![Free surface and bed](figures/free_surface.png)

*Figure 1: Exact free surface and bed elevation. The flow is subcritical everywhere ($Fr < 1$).*

**Figure 2: Froude number distribution**

![Froude number](figures/froude_number.png)

*Figure 2: Froude number distribution. The flow remains subcritical ($Fr < 1$) throughout the domain.*

## 5. Notes

**Pitfalls:**
- The exact solution requires solving a cubic equation for the water depth at each point. The root-finding algorithm must be robust and accurate.
- The well-balanced property is non-trivial for moving steady states ($q \ne 0$). Many schemes only balance the rest state.

**Limitations:**
- This benchmark only tests the subcritical regime. The transcritical regime (with a hydraulic jump) is not covered.
- The defect is a proxy for the error in $h(x)$. The actual error in $h(x)$ after time-marching would be larger but still small for short times.

**Scope:**
- This benchmark verifies the well-balanced property of the TensorDG SWE solver for a moving steady state.
- It does not test the time-marching accuracy or the treatment of shocks.

## 6. Error Determination

**Key Quantities vs Benchmark Error:**
- The steady-state defect (defect_hu) is $1.999 \times 10^{-4}$, which is well below the tolerance of $0.02$.
- The relative error in the exact solution is $< 10^{-5}$, which is within the expected precision of the reference values.

**Is it < 3%?**
- Yes, the defect is $0.02\%$, which is much less than $3\%$.

**Verdict:** PASS
