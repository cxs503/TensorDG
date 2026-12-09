# Benchmark DG-AD-DIFF-STEP-1D Independent Review R1

## 1. Case Introduction
**Physics**: 1D transient advection-diffusion equation $u_t + a u_x = D u_{xx}$ on domain $[-5, 5]$ with a Heaviside step initial condition at $x=0$.
**Parameters**:
- Advection speed $a = 1.0$
- Diffusivity $D = 0.01$
- Final time $t = 0.5$
- Peclet number $Pe = 1000$
- Exact solution: $u(x,t) = 0.5[1 + \text{erf}((x-at)/(2\sqrt{Dt}))]$ (Crank 1976, Ch. 2)

## 2. Methodology
- **Solver**: TensorDG modal-Legendre P2 DG scheme with SIPG diffusion (penalty 20) and upwind advective flux.
- **Time Integration**: Crank-Nicolson ($\theta=0.5$) with Rannacher startup (two backward-Euler half steps) to suppress oscillations from the discontinuous initial condition.
- **Discretization**: 200 cells, 160 time steps ($dt = 0.003125$).
- **Affine Map**: Physical domain $[-5, 5]$ mapped to solver's unit interval $[0, 1]$: $a'=0.1, D'=10^{-4}$.

## 3. Results
Independent re-run of the benchmark (mission 31028, round 1) yields:

| Reference Point | Exact Value | Got Value | Rel. Error | Tolerance (3%) | Verdict |
|-----------------|-------------|-----------|------------|----------------|---------|
| $x=0.5$ (step center) | 0.500000 | 0.499865 | 0.027% | PASS | ✅ |
| $x=0.4$ (behind step) | 0.158655 | 0.158559 | 0.061% | PASS | ✅ |
| $x=0.6$ (ahead step) | 0.841345 | 0.841427 | 0.010% | PASS | ✅ |
| Max Rel. Error (resolved) | - | - | 1.58% | PASS | ✅ |

- **L2 Error** ($|x|\le 3$): $4.85 \times 10^{-5}$
- **Max Abs Error** ($|x|\le 3$): $5.58 \times 10^{-4}$

## 4. Figures
![DG P2 solution vs exact error-function profile](fig_profile.png)
*Figure 1: DG P2 solution (blue) vs exact error-function solution (red dashed) at $t=0.5$. Pointwise absolute error shown on log scale.*

## 5. Notes & Limitations
- **Rannacher Startup**: Critical for stability. Without it, plain Crank-Nicolson produces spurious $O(0.46)$ oscillations at the initial step location.
- **Reference Verification**: Reference values independently verified with `scipy.special.erf`. All match `case.json` to 6 significant figures.
- **Convergence**: Temporal convergence is $O(dt^2)$ (Crank-Nicolson). Spatial convergence is $O(h^3)$ (P2 DG).
- **Tamper Check**: `git diff origin/main...HEAD` shows only new files added by merge. No modifications to existing files. No evidence of tampering.

## 6. Error Verdict
All reference point errors are well below the 3% tolerance. The benchmark **PASSES** independent verification.
