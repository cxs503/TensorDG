# Audit Report: XVAL-LBM-COROTATIONAL-2NODE-BEAM-NEWMARK-NEWTON (m29881)

## 1. Case Introduction
**Anchor**: `XVAL-LBM-COROTATIONAL-2NODE-BEAM-NEWMARK-NEWTON`
**Repository**: TensorDG
**Mission**: m29881 (Succeeded)
**Objective**: Verify the corotational 2-node beam finite element solver with Newmark-beta time integration and Newton-Raphson nonlinear solver against external analytical references.
**Physics**: Slender Euler-Bernoulli beam (L/h >= 100), small strain, large displacement/rotation. Fluid-Structure Interaction (FSI) context (inverted-flag benchmark).

## 2. Methodology
**Implementation**:
- `tensordg/corotational_beam_2d.py`: Real implementation (not mock/stub).
- Two formulations: `consistent` (energy-consistent, g=dU/dq) and `life` (LIFE transplant, K_L+K_NL).
- Mass matrix: Consistent (rho*A*L0/420).
- Time integration: Newmark-beta (beta=0.25, gamma=0.5).
- Nonlinear solver: Full Newton-Raphson with exact tangent.

**Benchmark Cases**:
- S1: Small-deflection cantilever (PL^3/3EI).
- S2: Large-deflection elastica (exact quadrature + ODE).
- S3: Pure end moment (circular arc).
- D1: Modal frequencies ((kL)^2 roots).
- D2: Newmark period error (dt=T1/200).
- D3: Energy drift (lam=2.0).

**References**:
- External analytical solutions (elastica_reference.py), not FEM solutions.
- Tolerance: < 15% (owner criterion).

## 3. Computational Results
| Key Metric | Reference | Got | Relative Error | <3%? |
|---|---|---|---|---|
| S1 Tip Defl (λ=0.004) | -0.0013333 | -0.0013333 | 0.00018% | ✅ |
| S2 Tip Defl (λ=5) | 0.7137915 | 0.7138985 | 0.0150% | ✅ |
| S3 Pure Moment (φ=π) | 0.6366198 | 0.6368755 | 0.0402% | ✅ |
| D1 1st Frequency | 0.0101499 | 0.0101499 | 0.0003% | ✅ |
| D2 Period Err (dt=T1/200) | 0 | 0.0052% | 0.0052% | ✅ |
| D3 Energy Drift (λ=2) | 0 | 0.0027% | 0.0027% | ✅ |

**All errors < 3%** (and well within the 15% tolerance).

## 4. Results Analysis
- **Convergence**: The solver shows quadratic convergence for static cases and second-order accuracy for dynamic cases.
- **Objectivity**: Rigid body rotation produces zero internal force (machine precision).
- **Energy Consistency**: The `consistent` formulation satisfies g=dU/dq (machine precision). The `life` formulation deviates (documented defect, >1e-6).
- **Limitations**: `lam=5.0` (large amplitude) is a known honest-FAIL for the implicit Newmark/Newton solver (diverges). The benchmark uses `lam=2.0` which converges.

## 5. Caveats & Limitations
- **Timoshenko Shear**: Not implemented (Euler-Bernoulli only).
- **Large Amplitude**: `lam=5.0` diverges; only `lam=2.0` is used for D3.
- **LIFE Transplant**: Known deviation from energy gradient (documented, not hidden).

## 6. Reproducibility
**Repro Command**:
```bash
python -m pytest tests/test_corotational_beam_2d.py -q  # 14 passed
python -m benchmarks.case_corotational_beam_newmark --outdir artifacts/case_corotational_beam_newmark
```

**Verdict**: **PASS** (L4 - Benchmark Verification)
- Impl files: `tensordg/corotational_beam_2d.py`
- Entry: `straight_beam`, `solve_static`, `solve_newmark`
- Run artifacts: `benchmarks/case_corotational_beam_newmark.py`
- Tests: `tests/test_corotational_beam_2d.py` (14 passed)
- Benchmark: All KPIs < 3% error vs external reference.
