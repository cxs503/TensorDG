# DG-NS-2D-SHEAR-WAVE

2-D compressible Navier–Stokes **decaying shear wave** on the fully periodic unit
box — the design-order verification benchmark for the BR1/SIPG viscous operator
of `tensordg.ns_dg_2d`.

    u = A sin(k y) exp(-nu k^2 t),   v = 0,   rho = const,   p = const

Exact solution of the compressible Navier–Stokes equations up to O(A^2) viscous
heating (negligible for A = 0.01).  Analytic source: Stokes shear-wave decay
(Schlichting, *Boundary-Layer Theory*, 1979); same state as
`tensordg.ns_dg_2d.shear_wave_exact`.

## Files

| file | role |
|---|---|
| `case.json` | machine-readable case spec: params, run matrix, reference values, tolerance |
| `run.py` | one-click runner: solves all runs, measures, compares, writes `results.json` + `verdict.json` |
| `make_figures.py` | report figures (field heatmap + profile, convergence, decay envelope) |
| `make_report.py` | builds and posts the mission report (numbers injected from JSON) |
| `results.json` | raw measurements (written by `run.py`) |
| `verdict.json` | PASS/FAIL bookkeeping (written by `run.py`) |
| `figures/` | PNG figures |

## Reproduce

    python benchmarks/DG-NS-2D-SHEAR-WAVE/run.py --runs 2x8xP1 2x12xP1 2x8xP2 --final-time 0.1

~1 min CPU.  The runner inserts the repository root into `sys.path`, so it always
exercises the worktree's `tensordg`.

## Reference values and acceptance

References were verified before the first run (mission 33424, step 0):

- `exp(-0.05 * (2*pi)^2 * 0.1) = 0.8208687174155399` — recomputed independently,
  machine-precision match; peak amplitude `0.0082086871741554` = A x decay.
- Self-anchored error locators match the repository's own verification record
  `validation/ns_dg_2d/summary.json` (P1 (2,8) 2.252181e-2, P1 (2,12) 9.867212e-3,
  observed order 2.035) and the P2 (2,8) locator 2.1500e-3 is consistent with the
  recorded (2,6) P2 4.97e-3 under design-order-3 scaling.

Acceptance (predeclared in `case.json`): every quantity within `rel_tol = 0.03`
of its reference; references with value 0 are self-anchored error quantities —
the measured relative L2 error itself must be <= 3%.  Decay/amplitude are gated
on the worst of the three runs.

## Round 1 outcome (mission 33424)

**PASS** — decay factor 0.820332 vs 0.820869 (0.81%), peak amplitude 0.008143 vs
0.008209 (0.81%), rel L2 (2,8) P1 2.2522e-2 <= 3%, (2,8) P2 2.1500e-3 <= 3%,
P1 viscous order 2.035 vs design 2 (1.8%).  The run reproduces the design
single's smoke-run locators to <= 2e-5 relative deviation (deterministic).
