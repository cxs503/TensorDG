# DG-ACOUSTIC-2D-PLANE-WAVE

2-D linear acoustics, periodic plane sine wave: dispersion / dissipation over
one period and design-order convergence (P1-P3). Verified on the committed
TensorDG modal-DG acoustic solver (`tensordg.acoustics.solve_acoustic_2d`).

## Case

Right-going plane wave `p = sin(2 pi (x - c t))`, `u = p/(rho c)`, `v = 0` in
the periodic box `[0,1]^2` with `c = rho = 1`, `k = 2 pi`. After one period
`T = 1` the wave has travelled exactly one wavelength, so the exact final
state equals the initial state (self-anchored reference).

## Files

| file | role |
|---|---|
| `case.json` | machine-readable case spec (params, ref, tolerance) |
| `run.py` | one-click runner; writes `results.json`, exit 0 iff all gates pass |
| `results.json` | zero-hand-copy source of every reported number |
| `reference_check.py` / `reference_check.json` | solver-independent reference verification (PDE residual, conservation, self-anchoring) |
| `verdict.json` | PASS/FAIL verdict with ref / got / rel_error / gates |
| `make_figures.py` | regenerates `figs/` |
| `build_report.py` | builds and posts the mission report (numbers injected from JSON) |

## Reproduce

```
python benchmarks/DG-ACOUSTIC-2D-PLANE-WAVE/run.py --nx 8 16 --degree 1 2 3 --final-time 1.0
```

(~25 s CPU, 6 runs, deterministic float64.)

## Gates (predeclared in `run.py`)

* G1: rel L2 error of pressure at t=T (nx=16, P2) <= 0.001 (spec tolerance block; ref=0 -> absolute).
* G2: phase speed within 0.001 of 1.0.
* G3: max|p| at t=T (nx=16, P2) within 0.001 of 1.0.
* G4: rel L2 error (nx=16, P3) <= 0.001.
* G5/G6: single-step (nx 8->16) convergence order within 5% of the design order p+1 (3 for P2, 4 for P3). The design order is asymptotic; a single refinement step is a pre-asymptotic estimator, so the 0.001 band of the spec tolerance block (scoped to the L2-error quantity) is not applied to the order.

## Result (m33426 R1)

**PASS** -- all six gates. Phase-speed error 8.6e-8; physical (Fourier)
amplitude retention 0.9999910 (dissipation ~9e-6); the spec's max|p| =
0.9990834 is 0.0917% below 1 purely from quadrature-grid peak undersampling
(48 points/wavelength). Orders: P2 3.0196 (design 3), P3 3.9804 (design 4),
P1 2.4077 (design 2, pre-asymptotic, informational only). Numbers reproduce
the m33417 design-mission smoke run to all reported digits.
