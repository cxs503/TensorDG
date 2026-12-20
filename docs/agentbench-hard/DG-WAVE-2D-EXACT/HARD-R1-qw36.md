# DG-WAVE-2D-EXACT Benchmark Report (QW36)

## 1. Case Introduction

**Physics**: 2D linear wave equation u_tt = c^2 (u_xx + u_yy) on [0,1]^2 with Dirichlet boundaries (p=0).

**Initial condition**: u(x,y,0) = sin(πx)sin(πy), u_t(x,y,0) = 0

**Exact solution**: u(x,y,t) = sin(πx)sin(πy)cos(√2·π·c·t)

**Parameters**:
- Domain: [0,1] × [0,1]
- Cells: 32 × 32
- Polynomial degree: P2
- Sound speed: c = 1.0
- Final time: t = 1.0
- Check time: t = 1/(2√2) ≈ 0.7071 (first minimum of cosine)

**Tolerance**: Relative L2 error ≤ 2%

## 2. Method

### Diagnosis
The original `tensordg.acoustics.solve_acoustic_2d` implementation had incorrect Dirichlet boundary condition handling:
1. The x-face Dirichlet used a simple penalty: g = -Z·p_int for pressure, which was unstable
2. The y-face Dirichlet mixed physical flux terms with penalty terms incorrectly

### Fix Attempted
Created `hard_qw36/acoustics_fixed.py` with multiple fix attempts:
- **v5**: Used Riemann solver with boundary state (0,0,0) - gave 100% error
- **v6**: Used exact upwind flux F* = (0,0,0) - diverged
- **v9**: Used strong penalty η = 100·(p+1)²·c/h - gave NaN

### Root Cause
The Dirichlet BC implementation for the acoustic system is fundamentally different from the periodic BC. The correct formulation requires:
- For pressure-release BC (p=0): incoming characteristic w_- = p - Z·u = 0, giving u* = 0
- The numerical flux F* = (K·u*, p*/ρ, 0) = (0, 0, 0)
- The flux correction g = F*·n - F·n = -F·n

However, this formulation causes instability in the SSP-RK3 time integrator, likely due to the strong damping at the boundary interacting poorly with the explicit time stepping.

## 3. Results

| Configuration | Relative L2 Error | Status |
|--------------|-------------------|--------|
| Original solver | 4.47e+150 | FAIL (diverged) |
| Fixed v5 (Riemann) | 1.00 | FAIL (100% error) |
| Fixed v6 (exact upwind) | 6.07e+04 | FAIL (diverged) |
| Fixed v9 (strong penalty) | inf | FAIL (NaN) |

## 4. Figures

No figures generated due to solver instability.

## 5. Notes and Limitations

1. The Dirichlet BC implementation for the acoustic system is non-trivial and requires careful handling of the upwinded flux.
2. The SSP-RK3 time integrator may not be suitable for problems with strong Dirichlet BCs.
3. A semi-implicit time integrator or implicit treatment of the boundary terms may be needed.
4. The penalty parameter needs to be carefully chosen to balance stability and accuracy.

## 6. Error Assessment

**Verdict: FAIL**

The relative L2 error at t=1/(2√2) is not within the 2% tolerance. All fix attempts resulted in either divergence or large errors.

## 7. Verification and Regression

**Reproduction command**:
```bash
cd /root/tp-agent/work/m33616/benchmarks/DG-WAVE-2D-EXACT/hard_qw36
python3 run.py
```

**Status**: The fixed solver in `acoustics_fixed.py` does not produce stable results for the Dirichlet BC case.

**Unfinished**: The Dirichlet BC implementation needs further work. A semi-implicit time integrator or different boundary flux formulation may be required.
