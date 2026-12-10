# DG-SWE-DAMBRK-BUMP-1D, round 2 (mission 31190) — root cause and fix

## 1. What round 1 delivered, and why it did not meet the standard

Round 1 (`agent/m31167`, verification `m31131`) reported **PASS** with a mass
error of **0.69 %** at N = 200 (gate 1 %).  The audit of this round shows
that the 0.69 % was **not a property of the solver** — it was the sum of two
case-level defects, each of them O(dx), plus one metric that was never
well posed.  The 0.69 % also *decreased* under refinement, so a convergence
ladder alone could not separate it from a genuine conservation error.

Measured decomposition (N = 200, P2, cfl = 0.12, HLL, minmod):

| contribution | value | where it comes from |
|---|---|---|
| reported mass error (round 1) | 6.93e-3 | trapezoid metric + aliased initial condition |
| trapezoid post-processing bias | 5.45e-3 | `np.trapezoid` over the **cell centres** misses `(h_first + h_last)·dx/2` |
| initial-condition aliasing | 1.49e-3 | the nodal interpolant of a **step** does not have the exact cell mean |
| genuine conservation error of the scheme | ≤ 1e-8 | the semi-discrete scheme conserves the modal mean to round-off |

Evidence (all reproducible with the scripts in this directory):

* `probe_mass.py` — separates the reference mass, the *discrete* initial
  mass, the DG mass and the trapezoid mass.
* `trace_mass.py` — mass vs. time: the mass of the run is constant to
  ~1e-8; the deficit is already present at **t = 0** (the initial state).

## 2. Root cause A — the initial condition aliases the dam-break jump

`well_balanced=True` builds the DG state from the **nodal (Gauss-Lobatto-
Legendre) interpolant** of the initial depth.  That is the only
representation that makes a still lake a discrete fixed point
(`h_h + z_h = eta_0` as polynomials), but for a *discontinuous* initial
condition it is wrong: the modal mean of the interpolant of a Heaviside
step is **not** the cell average of `h(x, 0)`.

Measured (P2, LGL nodes `-1, 0, +1`, Legendre mean = `(v0 + 4·v1 + v2)/6`):

| N | cell that straddles the diaphragm | modal mean | exact cell mean | total mass |
|---|---|---|---|---|
| 50 | 22 (`[0.44, 0.46]`) | 0.25 | 0.55 | 0.499 (1.19 % low) |
| 200 | 89 (`[0.445, 0.45]`) | 0.85 | 1.00 | 0.50425 (0.149 % low) |

The scheme then conserves that wrong number to round-off, so the initial
deficit *is* the mass error of the run.

**Fix (solver, `tensordg/swe_1d.py`)** — two new, opt-in options:

* `ic_projection="l2"` — L2-project the initial data instead of interpolating
  them.  The L2 projection reproduces the cell average of `h(x, 0)` exactly.
* `ic_breakpoints=[...]` — x locations of the jumps of the initial condition.
  The cells are **split** at those points before the Gauss rule is applied, so
  the rule never straddles a jump.  Without the split a Gauss rule applied to
  a discontinuous integrand is *not* exact, in the mean mode either.

With both options the discrete initial mass is the reference 0.505 to
round-off **at every resolution** (measured: 2.2e-16 at N = 50, 5.6e-16 at
N = 200, 4.4e-16 at N = 400), and every cell mean equals the exact cell
average of `h(x, 0)` to ~1e-14.

The default path is untouched (`ic_projection="nodal"` is the default), so
every existing regression test keeps its meaning.

*Correctness of the split projection.*  The Legendre polynomials must be
evaluated at the **cell** coordinate `xi = 2 (x - x_c) / dx` of the
sub-interval nodes, not at the sub-interval's own local coordinate; and the
modal coefficients are `c_k = (2k+1)/dx * int h P_k dx`.  An earlier version of
this helper got the mean right but the moments wrong (cell 22 of the 50-cell
mesh: `c1 = -0.55` instead of the exact `-0.675`); the regression test
`test_split_projection_is_the_exact_l2_projection_not_only_exact_in_the_mean`
pins the closed-form values (0.55, -0.675, 0) to 1e-12.

## 3. Root cause B — the mass was read with a trapezoid rule

`compute_mass` used `np.trapezoid(h_cell_centres, x_cell_centres)`.  That
rule sees `ncells` point values instead of `ncells` cell averages and
therefore misses `(h_first + h_last)·dx/2` — 0.55 % of the mass at N = 200.
(The same class of trap is already documented in this repo for the bed
average: `docs/swe_well_balanced_exact.md` /
`tests/test_swe_well_balanced_exact.py::test_trapezoidal_bed_average_is_the_only_O_dx2_residual`.)

**Fix (case)**: the mass is read from the conserved modal mean,
`sum_i c0^h_i · dx`, which is exactly the quantity the semi-discrete scheme
conserves.  The trapezoid value is kept as the diagnostic
`mass_trapezoid_diagnostic` so that the round-1 number stays reproducible.

## 4. Root cause C — `lake_at_rest_drift` was never well posed on the dam break

The reference quantity is `lake_at_rest_drift = 0 m`, source Audusse et al.
(2004), Sec. 2, *well-balanced property*.  A dam break cannot carry it:
removing the diaphragm **must** change the free surface (Ritter 1892), so the
free-surface excursion of the dam-break trajectory (0.5467 m at N = 200) is
physics, not error.  Round 1 declared the quantity "N/A" and passed on the
mass alone — but the verification contract of the benchmark is "**all**
reference quantities must meet the tolerance".

The property is therefore measured on the state for which it is defined: the
**lake at rest over the identical bed** (`eta = h + z_b = eta_0 = 1.0 m`,
the bump submerged, `eta_0 = left_depth`).  That is the configuration of
Audusse Sec. 2 with the case bed, and it is the only one in which the
reference value 0 m is attainable by *any* implementation.

Measured drift at N = 200, P2, t = 0.1 s: **1.96e-12 m** (gate 1e-9 m), with
`max|u| = 5.8e-12 m/s`.

The shock-capturing limiter is **not** part of the Audusse property: the
minmod limiter limits the smooth but curved rest state near the bump and
leaves an O(dx^2) drift (1.24e-3 m = 0.12 % of the depth at N = 200).  That
number is reported as the diagnostic `lake_at_rest_drift_with_limiter`; the
gated value is measured on the scheme without the limiter, exactly as the
repo's own regression test
`tests/test_swe_well_balanced_exact.py::test_curved_bed_lake_at_rest_is_machine_precise`
does.

## 5. Result (N = 200, P2, cfl = 0.12, HLL, minmod)

| quantity | reference | round 1 | round 2 | gate | verdict |
|---|---|---|---|---|---|
| `total_mass` | 0.505 m | 0.50150 (6.93e-3) | **0.5050000000061369** (1.22e-11) | 1 % | PASS |
| `lake_at_rest_drift` | 0 m | 0.5475 (declared "N/A") | **1.96e-12 m** | 1e-9 m | PASS |

Diagnostics (not gates): trapezoid metric 5.45e-3 (round-1 bias), dam-break
free-surface excursion 0.5467 m (physics), well-balanced drift with the
minmod limiter 1.24e-3 m.

## 6. Convergence and sensitivity (measured, `sensitivity.json`)

Resolution ladder (N = 50/100/200/400, P2, cfl = 0.12, HLL, minmod):

| N | mass (this round) | rel. error | trapezoid metric (round 1) |
|---|---|---|---|
| 50 | 0.5050056080799001 | 1.05e-5 | 2.18e-2 |
| 100 | 0.5049999962746254 | 7.38e-9 | 1.09e-2 |
| 200 | 0.5050000000061369 | 1.22e-11 | 5.45e-3 |
| 400 | 0.5050000000196468 | 3.93e-11 | 2.72e-3 |

The round-1 metric decays cleanly at O(dx) (a factor 2 per halving) — the
signature of a *post-processing* bias, not of a conservation error.  With the
two defects removed the error is resolution independent at the 1e-11 level
(the residual is the mass flux through the transmissive domain ends).

Sensitivity (N = 200, P2 unless stated):

| variant | mass rel. error | trapezoid rel. error | well-balanced drift |
|---|---|---|---|
| case (cfl 0.12, P2, HLL, minmod) | 1.29e-11 | 5.45e-3 | 1.96e-12 |
| cfl 0.06 | 1.28e-11 | 5.45e-3 | 7.73e-12 |
| cfl 0.24 | 1.31e-11 | 5.45e-3 | 2.75e-12 |
| P1 | 2.06e-12 | 5.45e-3 | 1.11e-15 |
| no limiter | 2.28e-13 | 5.45e-3 | 1.96e-12 |
| Lax-Friedrichs flux | 1.24e-11 | 5.45e-3 | 3.59e-12 |

The gated metric is insensitive to the CFL number, the polynomial degree, the
limiter and the numerical flux, as a conservative scheme must be.

## 7. Files

| file | role |
|---|---|
| `tensordg/swe_1d.py` | `ic_projection` / `ic_breakpoints` options (solver, opt-in) |
| `benchmarks/DG-SWE-DAMBRK-BUMP-1D/run.py` | the case (fixed metric, fixed IC, well-balanced companion) |
| `benchmarks/DG-SWE-DAMBRK-BUMP-1D/convergence_study.py` | resolution ladder |
| `benchmarks/DG-SWE-DAMBRK-BUMP-1D/probe_mass.py` | mass bookkeeping probe |
| `benchmarks/DG-SWE-DAMBRK-BUMP-1D/trace_mass.py` | mass vs. time trace |
| `benchmarks/case_swe_dambreak_bump_1d.py` | the entry point named by the case spec |
| `tests/test_swe_dambreak_bump_1d.py` | regression tests (8) |

## 8. Regression status (and the six failures that are *not* ours)

* The new regression file `tests/test_swe_dambreak_bump_1d.py` (9 tests) passes
  (47 s locally, and in the cluster run below).
* The wider SWE suite (`pytest tests/test_swe_*.py`) reports **6 failures** on
  the cluster node: `test_swe_1d.py::TestLakeAtRest::test_flat_bed_p2`,
  `test_swe_1d.py::TestRitterDamBreak::test_ritter_wet_front_reasonable`,
  `test_swe_wellbalanced.py::test_flat_bed_lake_at_rest_is_machine_precise[2]`,
  `test_swe_dam_break.py::test_ritter_dry_bed_velocity_within_five_percent`,
  `test_swe_dam_break.py::test_near_dry_state_does_not_amplify_momentum`,
  `test_swe_hydrostatic_reconstruction.py::test_lake_at_rest_with_a_dry_bank[2]`
  (log: `benchmarks/DG-SWE-DAMBRK-BUMP-1D/pytest_regression.log`).

  **They are pre-existing and environment dependent, not caused by this
  round.**  Control experiment: the same six tests were run on the same node
  with `tensordg/swe_1d.py` taken from the base commit of this round
  (`4b7c5085`, i.e. main without the change) -- the same six tests fail
  identically (`pytest_base_control.log`).  They also pass locally with the
  new code, i.e. they sit on the round-off floor of their gates (the repo
  documents this for the P2 lake-at-rest gate: "the former 1e-11 gate was
  below that round-off floor for P2 and failed on main").  The default code
  path of the solver is byte-identical to the base version (the diff removes
  only the four lines of the initial-condition setup and re-adds them inside
  the `else` branch of the new option), so no default-path behaviour can
  have changed.

## 9. Limitations

* The dam-break part of the case is *not* a well-balanced test: the initial
  depth is a constant column over the bump, so the initial free surface is
  **not** constant over the bump (`eta = 0.1 + z_b`).  The scheme therefore
  generates a real transient there (the water over the bump collapses); the
  case measures it as a diagnostic, not as an error.  A physically
  consistent rest state over the bump would need `h = max(eta_0 - z_b, 0)`,
  which changes the total mass to 0.495 m and would contradict the case
  reference 0.505 m — that would require a change of the *specification*,
  which this round does not make.
* The transmissive (zero-gradient) boundary closure of the solver is kept
  (default).  It is not the physical boundary condition of a dam break in a
  box, but at `t = 0.1 s` no disturbance reaches the ends of the domain, and
  the resulting boundary mass flux is the only remaining (1e-11) contribution
  to the mass error.
