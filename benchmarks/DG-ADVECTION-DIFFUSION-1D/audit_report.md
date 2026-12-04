# Independent Re-verification Audit — DG-ADVECTION-DIFFUSION-1D (m29979)

**Reviewed mission**: m29971 (verdict: PASS)
**Reviewer**: independent review officer (m29979), does not trust the m29971 report
**Anchor**: BENCH-DG-ADVECTION-DIFFUSION-1D
**Date**: 2026-12-04

## Headline

**PASS** — the m29971 verdict is confirmed by independent re-verification.
All three reference quantities (relative L2 error, EOC vs design order p+1,
face-flux consistency) are reproduced within the 3% gate, the reference values
are verified from first principles, and no tampering is found.

## 1. Problem and reference provenance

Steady 1-D advection–diffusion `a u' - D u'' = 0` on `[0,1]`, `u(0)=0`, `u(1)=1`,
`a=1`, `D=a/Pe`, with the exact exponential boundary layer

```
u(x) = (e^{Pe x} - 1)/(e^{Pe} - 1),   J = a u - D u' = -a/(e^{Pe}-1)  (constant)
```

**Reference derivation (independent, from scratch)**:
- ODE `u'' = Pe u'` → general solution `u = C1 + C2 e^{Pe x}`;
- BCs give `C2 = 1/(e^{Pe}-1)`, `C1 = -1/(e^{Pe}-1)` → `u(x) = (e^{Pe x}-1)/(e^{Pe}-1)`;
- `J = u - (1/Pe)u' = (e^{Pe x}-1)/(e^{Pe}-1) - e^{Pe x}/(e^{Pe}-1) = -1/(e^{Pe}-1)`, constant in x.
- EOC = p+1: standard DG design order (Cockburn & Shu 1989); confirmed by the
  pre-existing m6415 verification metrics (`docs/benchmarks/results/advection_diffusion/metrics.json`,
  lsq_order ≈ p+1 for well-resolved cases) and by `benchmarks/verify_advection_diffusion_1d.py`
  (pre-existing in main, **not touched** by m29971).

**Independent sources checked**:
1. `benchmarks/verify_advection_diffusion_1d.py` (pre-existing in main) — its
   `pe10_p2_eoc_tail = 2.9980137850628625` matches the m29971 verdict exactly.
2. `docs/advection_diffusion_verification.md` (m6415, 2026-11-08) — documents the
   same exact layer `u=(e^{Pe x}-1)/(e^{Pe}-1)` and the p+1 design-order gate.
3. `docs/benchmarks/results/advection_diffusion/metrics.json` (m6415) — records
   `Pe=100, P2` finest-grid L2 error `0.0026317238463096633`, **identical** to the
   m29971 headline `l2_error` (independent cross-mission reproducibility).

## 2. Method and implementation

- **Rerun** (config unchanged): `PYTHONPATH=. python3 benchmarks/DG-ADVECTION-DIFFUSION-1D/run.py`
  — reproduces the m29971 verdict numbers **exactly** (bit-for-bit, float64).
- **Independent recomputation** (`audit_independent.py`, this worktree):
  - reference re-derived from scratch (no use of the module's `exact_*` helpers);
  - L2 error recomputed with a **dense 40-point Gauss–Legendre quadrature per cell**
    (vs the module's ~9-point quadrature) — agrees to 2.5e-15;
  - EOC recomputed from the independent absolute-L2 errors — agrees to 1.8e-10;
  - face-flux deviation recomputed against the independently derived `J = -a/(e^{Pe}-1)`
    — agrees exactly.
- **Consistency checks**: Dirichlet BCs satisfied to ~1e-8 (u_left=1.0e-12, u_right=0.99999998);
  the exact reference satisfies the ODE and both BCs to machine precision; the
  strong-form ODE residual of the degree-2 DG solution is O(0.37) at Pe=10 (DG
  enforces the PDE weakly — not a gate, reported as an observation).

## 3. Parameter table

| Parameter | Values |
|---|---|
| cells | 8, 16, 32, 64, 128 |
| degree | 1, 2, 3 |
| Peclet | 1, 10, 100 |
| speed / penalty | 1.0 / 20.0 |
| Dirichlet data | u(0)=0, u(1)=1 |
| dtype | float64 |

## 4. Reference vs got (independent re-verification)

| Quantity | ref | got (m29971) | got (independent) | rel. error | ≤3%? |
|---|---|---|---|---|---|
| relative L2 error (Pe=100, p=2, n=128) | 0 (exact) | 2.632e-3 | 2.632e-3 | 2.632e-3 | ✅ |
| EOC (Pe=10, p=2, n=64→128) | 3.0 | 2.9980 | 2.9980 | 6.62e-4 | ✅ |
| max face-flux deviation (Pe=10, p=2, n=128) | 0 (exact J) | 4.901e-4 | 4.901e-4 | 4.901e-4 | ✅ |

All three quantities pass the 3% gate. The independent dense-quadrature L2 error
differs from the module's by 2.5e-15 (rounding-level), confirming the reported
numbers are genuine solver outputs, not hardcoded.

## 5. Convergence / sensitivity (≥2 points)

1. **EOC → p+1 across the sweep** (well-resolved regime): pe1_p1→1.999, pe1_p2→2.999,
   pe1_p3→3.999; pe10_p2→2.998, pe10_p3→3.998. The headline EOC 2.9980 is within
   0.07% of the design order 3.
2. **Flux deviation → 0 with h**: n8=7.43e-2, n32=7.00e-3, n128=4.90e-4 (roughly h²
   for p=2, consistent with a derivative-quantity error).
3. **Finest-grid L2**: 8/9 (Pe,p) combos within 3%. The single exception
   `pe100_p1` (4.18%) is first-order DG on a ~1.3-cell-thick layer — an expected
   under-resolution limit, honestly documented in the m29971 verdict (not a defect).

## 6. Failure modes and artifacts

- **Tamper check**: the m29971 commit (`0d65acb9`) **only added** files under
  `benchmarks/DG-ADVECTION-DIFFUSION-1D/`; it did **not** modify the solver
  (`tensordg/advection_diffusion_1d.py`), any test, any reference value, or any
  tolerance. `run.py` computes all numbers from the solver (no hardcoded `got`).
- **Documentation discrepancy (non-blocking)**: the m6415 doc
  (`docs/advection_diffusion_verification.md` §1) states `J = a·(g_R-g_L)/(1-exp(-Pe))`,
  which differs from the verified `J = -a/(e^{Pe}-1)` used by the module and by
  this benchmark. The m6415 benchmark itself used the module's (correct) `exact_flux`;
  the doc formula is a sign/convention typo and does not affect the verdict.
- **Artifacts**: `case.json`, `run.py`, `results.json`, `verdict.json`,
  `audit.json`, `audit_independent.py`, `gen_audit_fig.py`,
  `fig_audit_convergence.png`, `fig_audit_profiles.png`, `fig_audit_flux.png`.

## Disposition

**APPROVE** the m29971 PASS verdict. The benchmark is genuine, the reference
values are correct, the solver achieves design-order convergence, and the
results are reproducible across missions (m6415 ↔ m29971 ↔ m29979).
