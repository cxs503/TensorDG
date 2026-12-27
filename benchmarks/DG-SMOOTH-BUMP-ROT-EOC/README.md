# DG-SMOOTH-BUMP-ROT-EOC Benchmark Report (m35585, round 3, honest FAIL)

## 1. Case introduction

**Physics**: 2D rigid-body rotation of a compact bump on the periodic unit square.
u_t + div(a u) = 0 with a = omega (-(y-1/2), x-1/2), omega = 2*pi, so T = 1 is one full
revolution and u(T) = u0 exactly. The declared initial condition is the C1 compact bump

    u0(x,y) = (1 - (r/R)^2)^2  for r <= R else 0,   r = |x - (0.5, 0.35)|, R = 0.15, peak = 1.0.

The disk-relative L1 error over D = {|x-(0.5,0.5)| <= 0.28} is measured on the 3x3 ladder
(P1/P2/P3) x (16/32/64 cells) and the observed EOC is compared with the DG design order p+1.

**Reference**: Cockburn & Shu 1998, J. Comput. Phys. 141, 199-224 (RKDG design order;
requires u in H^{p+1}); LeVeque 2002 Ch. 19. Values 2.0 / 3.0 / 4.0, tolerance rel_tol 0.1.

| Parameter | Value |
|---|---|
| solver | tensordg.advection_2d_var.DGAdvection2D (modal DG, upwind flux, periodic) |
| cfl | 0.5 |
| omega | 6.283185307179586 |
| final_time | 1.0 |
| profile | smooth_bump (C1 compact): u=(1-(r/R)^2)^2 for r<=R else 0, peak=1.0 |
| bump center / radius | (0.5, 0.35) / 0.15 |
| disk center / radius | (0.5, 0.5) / 0.28 |
| degrees / ncells | [1, 2, 3] / [16, 32, 64] |
| time stepping | classical RK4 |

## 2. Method and implementation

The case reuses the existing TensorDG capability `tensordg.advection_2d_var.DGAdvection2D`
(modal tensor-product Legendre DG, upwind flux, periodic, classical RK4, dt from the sampled
maximum component speeds with CFL 0.5). No solver code was changed this round: the reproduction
is identical to R2 to 15 digits. Round 3 adds three **diagnostics** plus a regression test:

- `diag_regularity_control.py` — identical solver, rotation and disk norm on three profiles of
  increasing regularity: declared C1 bump (pwr=2), C3 bump `(1-(r/R)^2)^4`, C-infinity Gaussian
  (sigma=0.075). Also splits the disk L1 error into a fixed annulus |r_bump - R| < 0.02 around the
  support boundary and the remainder, and records the t=0 projection error.
- `diag_1d_regularity.py` — 1-D counterpart of the same bump on n = 32..512 (same CFL, same DG
  family) to read off the asymptotic exponents the 2-D ladder cannot reach in 64 cells.
- Query checks of the case implementation: projection quadrature order, L1/L2 norm quadrature
  order (12/24/40 points), and dt refinement (cfl 0.5 vs 0.25).
- `tests/test_case_dg_smooth_bump_eoc.py` — pins (i) the u'' jump of the declared profile,
  (ii) design-order convergence of the solver on smooth periodic data, (iii) the C1 EOC ceiling.

## 3. Results

### 3.1 Official 3x3 ladder (declared C1 profile)

| P | n | steps | dt | disk-rel L1 | mass drift (rel) | peak retention (nodal) | wall (s) |
|---|---|---|---|---|---|---|---|
| P1 | 16 | 579 | 1.727e-03 | 3.4663e-01 | 0.00e+00 | 0.8558 | 5.1 |
| P1 | 32 | 1157 | 8.643e-04 | 9.5405e-02 | 1.47e-16 | 0.9974 | 15.5 |
| P1 | 64 | 2313 | 4.323e-04 | 2.2560e-02 | 2.94e-16 | 1.0019 | 67.8 |
| P2 | 16 | 964 | 1.037e-03 | 5.4988e-02 | 7.36e-16 | 1.0106 | 9.3 |
| P2 | 32 | 1927 | 5.189e-04 | 1.0253e-02 | 0.00e+00 | 1.0003 | 32.7 |
| P2 | 64 | 3854 | 2.595e-04 | 1.9094e-03 | 2.94e-16 | 1.0000 | 156.6 |
| P3 | 16 | 1349 | 7.413e-04 | 1.5789e-02 | 5.89e-16 | 1.0015 | 14.8 |
| P3 | 32 | 2698 | 3.706e-04 | 2.8453e-03 | 1.47e-16 | 1.0000 | 56.4 |
| P3 | 64 | 5396 | 1.853e-04 | 4.8349e-04 | 0.00e+00 | 1.0000 | 267.3 |

### 3.2 Gate: observed EOC vs design order

| P | design p+1 (ref) | EOC (16->64) | EOC 16->32 | EOC 32->64 | rel_error | <10%? | <3%? |
|---|---|---|---|---|---|---|---|
| P1 | 2 | 1.971 | 1.861 | 2.080 | 0.0146 | yes | yes |
| P2 | 3 | 2.424 | 2.423 | 2.425 | 0.1920 | NO | NO |
| P3 | 4 | 2.515 | 2.472 | 2.557 | 0.3713 | NO | NO |

**Verdict: FAIL** — P1 inside 3 %, P2 / P3 miss the design order by
19.2 % and 37.1 % (tolerance 10 %; also outside the
±0.25 absolute reading: |2.424-3| = 0.576,
|2.515-4| = 1.485).

### 3.3 Regularity control ladder (same solver, rotation, norm)

| profile | P | EOC (16->64) | EOC 16->32 | EOC 32->64 |
|---|---|---|---|---|
| c1 | P1 | 1.971 | 1.861 | 2.080 |
| c1 | P2 | 2.424 | 2.423 | 2.425 |
| c1 | P3 | 2.515 | 2.472 | 2.557 |
| c3 | P1 | 2.126 | 1.796 | 2.455 |
| c3 | P2 | 3.551 | 3.545 | 3.558 |
| c3 | P3 | 4.086 | 4.036 | 4.136 |
| gauss | P1 | 2.514 | 2.417 | 2.611 |
| gauss | P2 | 3.378 | 3.610 | 3.147 |
| gauss | P3 | 4.154 | 4.112 | 4.197 |

### 3.4 1-D asymptotic probe (n = 32..512, CFL 0.5)

| profile (1-D) | P | EOC L1 (256->512) | EOC L2 (256->512) | design p+1 |
|---|---|---|---|---|
| C1 bump (pwr=2) | P1 | 2.18 | 1.88 | 2 |
| C1 bump (pwr=2) | P2 | 2.49 | 2.07 | 3 |
| C1 bump (pwr=2) | P3 | 2.60 | 2.17 | 4 |
| C3 bump (pwr=4) | P1 | 2.43 | 2.36 | 2 |
| C3 bump (pwr=4) | P2 | 3.11 | 3.07 | 3 |
| C3 bump (pwr=4) | P3 | 4.15 | 3.92 | 4 |

### 3.5 Error localisation (declared C1 profile, annulus |r_bump - R| < 0.02)

| P | n=16 | n=32 | n=64 |
|---|---|---|---|
| P1 | 0.279 | 0.314 | 0.447 |
| P2 | 0.321 | 0.541 | 0.676 |
| P3 | 0.439 | 0.575 | 0.814 |

(share of the disk-restricted absolute L1 error; the annulus area is 0.037 = 15 % of the disk.
The fixed annulus already holds 81.4 % of the L1 error at P3 n=64, and the
projection error alone at t=0 is 3.45e-05 vs a final relative error of
4.83e-04.)

## 4. Root cause and evidence

1. **Statement of the cause.** The declared profile is only C1: u0''(R^-) = 8/R^2 = 355.6,
   u0''(R^+) = 0, hence u0 in H^{2.5-eps} and not in H^{p+1} for p >= 2. The design-order
   theorem (Cockburn & Shu 1998) requires H^{p+1} regularity. Elements cut by the circle
   carry an O(h^2) elementwise truncation error, so the global observed order saturates at the
   regularity-limited exponent: 1-D asymptotics give L1 EOC 2.49 (P2) and
   2.60 (P3), matching the 2-D saturation (P2 2.42, P3 2.51).
2. **Not a solver defect.** With the identical code path, rotation and norm:
   C3 bump gives EOC 3.55 (P2) and 4.09 (P3);
   C-infinity Gaussian gives 3.38 (P2) and 4.15 (P3);
   1-D C3 bump gives 3.11/4.15 (P2/P3) and 1-D sine data gives exactly 2.00 / 3.00 / 4.00.
   The regression test `tests/test_case_dg_smooth_bump_eoc.py` asserts design order on smooth data.
3. **Not an implementation artefact.** Gauss order for the projection (default vs 24) and for the
   L1/L2 norms (12 vs 40 points) agree to <0.1 %; dt refinement (cfl 0.5 vs 0.25) leaves the L1
   error unchanged to all printed digits; mass drift <= 5.9e-16 on all 9 legs; disk coverage
   0.9985 (recorded in results.json).
4. **Pre-asymptotic caveat (also affects the C-infinity control).** On the 16/32/64 ladder the
   Gaussian control gives P1 2.51 and P2 3.38, i.e. it also misses the strict ±10 % gate
   (pre-asymptotic: sigma = 0.075 is only ~1.2 cells wide at n=16). The ladder itself is too
   coarse to certify design order at P1/P2 for this steep bump, independently of the regularity cap.

## 5. Failure mode and next steps

**fail_stage**: `eoc_gate` (P2 and P3 legs). **failure_reason**: reference expectation
(design order p+1) is incompatible with the declared C1 profile (regularity) and, for P1/P2,
the lattice 16/32/64 is pre-asymptotic for a compact bump of radius 0.15.

**Requirements to turn this case green (owner-side spec change required):**
- Raise the profile regularity: C3 bump gives 3.55/4.09, C-infinity Gaussian 3.38/4.15 (P2/P3) on this ladder.
- Restore asymptotic resolution at the coarsest mesh: e.g. a better-resolved bump (larger
  radius or wider support) or a ladder 32/64/128, so that P1/P2 also sit near p+1.
- The C1 profile, the reference EOC values (2/3/4) and the tolerance (0.1) were NOT changed in
  this round.

## 6. Artifacts

- `results.json` — official 3x3 ladder (rows, EOC, per-interval slopes).
- `verdict.json` — gate verdict (FAIL) with the round-3 attribution.
- `artifacts/diag_regularity.json` — regularity control ladder + kink-annulus decomposition.
- `artifacts/diag_1d.json` — 1-D regularity probe.
- `artifacts/snapshot_p2_n32.pt` — modal states of the P2 n=32 leg.
- `figures/convergence.png`, `figures/regularity_control.png`, `figures/fields.png`,
  `figures/radial_error.png`, `figures/1d_regularity.png`.

**Repro commands**
```bash
PYTHONPATH=. python3 benchmarks/DG-SMOOTH-BUMP-ROT-EOC/run.py --json benchmarks/DG-SMOOTH-BUMP-ROT-EOC/results.json
PYTHONPATH=. python3 benchmarks/DG-SMOOTH-BUMP-ROT-EOC/diag_regularity_control.py
PYTHONPATH=. python3 benchmarks/DG-SMOOTH-BUMP-ROT-EOC/diag_1d_regularity.py --pwrs 2 --ns 32,64,128,256,512
PYTHONPATH=. python3 benchmarks/DG-SMOOTH-BUMP-ROT-EOC/diag_1d_regularity.py --pwrs 4 --ns 32,64,128,256,512
PYTHONPATH=. python3 benchmarks/DG-SMOOTH-BUMP-ROT-EOC/gen_report.py
python3 -m pytest tests/test_case_dg_smooth_bump_eoc.py -q
```
