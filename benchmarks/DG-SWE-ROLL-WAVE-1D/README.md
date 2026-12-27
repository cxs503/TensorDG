# DG-SWE-ROLL-WAVE-1D — 1-D roll wave on an inclined plane (SWE + gravity source)

**Verdict (round 1, m35471): FAIL — honest.** The case premise is physically
inconsistent: a smooth periodic travelling wave (roll wave) is **not** a
solution of the 1-D shallow-water equations with a constant gravity source
term. See `verdict.json` for the full proof and next steps.

## One-click reproduction

```
PYTHONPATH=. python3 benchmarks/DG-SWE-ROLL-WAVE-1D/run.py
```

Writes `results.json`, `verdict.json`, and `figures/fig_roll_wave.png`.
Runtime ~15 s CPU (64 cells, P2, SSP-RK3, HLL, cfl=0.5, t=2.0 s).

## What the case asked for

A roll wave on a bed `z_b(x) = -S0*x` (S0 = 0.01), g = 9.81, base state
h0 = 1.0 m, u0 = 3.0 m/s (Fr ≈ 0.96), periodic BC, 64 cells P2, t = 2.0 s.
Reference values: wave speed `c_roll = 3.031088913245567 m/s` (Whitham 1958
Ch. 19; Benney 1966), mass conservation error = 0, well-balanced error = 0
(tolerance 5 %).

## Why it FAILs (summary)

Substituting a travelling wave `h = H(ξ), u = U(ξ), ξ = x - c t` into the SWE
gives two first integrals, `H·U = c·H - Q` and `E(H) = K` with
`E(H) = g·H²/2 - g·S0·H + Q²/H`. `E` is convex with a single minimum, so
`E(H) = K` has **at most two positive roots**: `H(ξ)` can take at most two
values and no smooth periodic orbit exists (verified numerically for several
`Q`). The classical roll wave is a solution of the SWE **with bottom
friction** or of a long-wave (Benney) equation — not of the frictionless SWE
with a pure slope source. The reference `c_roll` is therefore not the speed
of any exact SWE solution and cannot be certified; it is retained as the
design value (no reference tampering).

Measured (sinusoidal IC, a = 0.05 m, 2 waves):

| quantity | ref | got | rel err | tol | pass |
|---|---|---|---|---|---|
| wave speed c_roll [m/s] | 3.031088913245567 | 2.1211 (ill-posed: flat correlation peak) | 30.0 % | 5 % | ✗ |
| mass conservation (rel) | 0 | 4.9e-14 | 4.9e-14 | 5 % | ✓ |
| well-balanced L2 (rel) | 0 | 0.1135 | 11.4 % | 5 % | ✗ |

## Next steps (for a future round)

1. Redesign as a **SWE + Manning friction** roll wave — the solver already
   supports `manning_n` and a normal-depth discrete fixed point
   (`docs/swe_manning_friction.md`).
2. Or implement a **Benney-equation** roll wave in a dedicated module.
3. If the intent is to certify the well-balanced property, use the existing
   lake-at-rest-on-curved-bed case (`benchmarks/swe_well_balanced_exact.py`),
   which is a true discrete fixed point.

## Files

- `case.json` — machine-readable case description (design spec).
- `run.py` — one-click reproduction + metrics + verdict.
- `results.json` — full numeric results (zero hand-copy).
- `verdict.json` — PASS/FAIL verdict with proof and next steps.
- `figures/fig_roll_wave.png` — free surface and depth, exact vs DG.
