# DG-SWE-THACKER-1D — 1-D Thacker (1981) parabolic-basin sloshing

**Round 2 (mission 31374)** · repo `TensorDG` · branch `agent/m31374`
(replaces the round-1 artefacts of `agent/m31360`, which are kept in the history)

```
PYTHONPATH=. python3 benchmarks/DG-SWE-THACKER-1D/run.py            # main case + verdict
PYTHONPATH=. python3 benchmarks/DG-SWE-THACKER-1D/sweep.py          # mesh / CFL / g / BC sweep
PYTHONPATH=. python3 benchmarks/DG-SWE-THACKER-1D/reference.py      # reference certificate only
PYTHONPATH=. python -m pytest tests/test_thacker_1d_benchmark.py -q # 16 regression tests
```

## 1. The case

1-D nonlinear shallow-water equations on a **parabolic bed**

```
z_b(x) = -h0 (1 - (x/R)^2)          x in [-R, R],  z_b(+-R) = 0   (rim at the still level)
```

The certified exact solution is Thacker's **planar-surface sloshing**: the free
surface stays *planar* and tilts, the velocity is *spatially uniform*, and both
oscillate with `omega = sqrt(2 g h0)/R`:

```
s(t)     = (A/R) cos(omega t)                      surface slope
u(t)     = -(A omega R / (2 h0)) sin(omega t)      uniform velocity
eta_c(t) = h0 + (A^2/(4 h0)) sin^2(omega t)        surface offset
eta(x,t) = eta_c(t) + s(t) x ,   h = eta - z_b
```

Three scalar identities make it an exact solution of the *nonlinear* SWE:

```
(I1) s_t = 2 h0 u / R^2        (I2) eta_c,t = -u s        (I3) u_t = -g s
```

## 2. What round 2 changed relative to round 1

| item | round 1 (m31360) | round 2 (m31374) |
|---|---|---|
| reference | taken from `tensordg.swe_exact` | **independently re-implemented and certified** (analytic PDE residuals = 0, bitwise agreement with the repo copy) |
| design-spec formula | rejected in prose only | **falsified with numbers** (analytic residuals 11.5 / 39.2) + the spec's "still water" state certified to be an equilibrium |
| free-surface error metric | `h_avg + (zb_L+zb_R)/2` vs exact at cell centres | **exact bed cell average** vs **exact cell averages** of the certified solution (the DG unknowns) |
| reported η error | 0.012188 % | **2.19e-7 %** — the round-1 number was *entirely* a post-processing artefact (§4) |
| mass | "conservation drift" | **mass balance** `d/dt int h dx = (hu)(-R) - (hu)(+R)` (the basin has a through-flow, so the volume is *not* constant) |
| energy | spec formula `int[0.5 h u^2 + 0.5 g (eta^2-h^2)]` | **energy balance** `d/dt E = F_E(-R) - F_E(+R)`; the spec formula is not an invariant (the exact solution's own drift is 47 % over the run) |
| verdict file | ad-hoc schema | required schema (`mission_id`, `round`, `ref`, `got`, `rel_error`, `tolerance`, `repro_cmd`, `artifacts`, `notes`) |
| mesh / CFL / rim-closure study | none | `sweep.py` (cluster job `cj10202`): the CFL study recovers the SSP-RK3 third order, i.e. the residual error is purely temporal |

## 3. Files

| file | role |
|---|---|
| `case.json` | machine-readable case description (params, reference, tolerance, deviations) |
| `reference.py` | independent reference implementation + certification (residuals, repo cross-check, spec falsification) |
| `run.py` | one-click reproduction: certificate → DG run → errors/balances → `results.json` + `verdict.json` + figures |
| `sweep.py` | mesh / CFL / gravity / boundary-closure sweep → `results_sweep.json` |
| `results.json`, `results_sweep.json`, `verdict.json` | machine artefacts (numbers quoted in the report come from here) |
| `figures/` | `fig_thacker_profiles.png`, `fig_reference_certificate.png`, `fig_thacker_convergence.png` |

## 4. The round-1 artefact (important for anyone reusing the published table)

Round 1 (and the m6377 / bed-slope-fix tables in `docs/`) built the free surface
as `h_avg + (zb_L + zb_R)/2`. For a **curved** bed the trapezoidal mean of the
two face values is *not* the cell average of the quadratic bed:

```
(zb_L + zb_R)/2 - <zb>_cell = (2/3) h0 d^2 / R^2 ,   d = dx/2
```

At `N = 64` that is `1.63e-4 m`, i.e. `0.0121 %` of the surface elevation —
exactly the number round 1 reported (0.012188 %), and exactly the `O(dx^2)`
scaling behind the published "EOC 2.01". The solver's own free-surface error
is at round-off level. This is a *measurement* defect, not a solver defect, and
it is locked down by `tests/test_thacker_1d_benchmark.py::TestRound1PostprocessingArtifact`.

## 5. Honest limitations

* The certified solution is a **polynomial of degree ≤ 2 in `x`** (`eta` linear,
  `u` constant, `h` quadratic) and the DG space contains it exactly, and the
  HLL flux of identical traces is the exact flux. The semi-discrete residual
  therefore vanishes identically and the case **cannot discriminate orders of
  accuracy** — it is a *consistency / correctness* test, not a convergence
  study. The residual error is dominated by the SSP-RK3 time error and
  round-off.
* The design spec's own case (still water + parabolic surface + free-slip
  walls) is **not a well-posed verification case**: the quoted exact solution
  is not a solution of the SWE, its initial state is an equilibrium, and the
  free-slip wall is incompatible with the certified solution (which has a
  uniform, non-zero rim velocity). The deviations are listed in `case.json`
  → `notes` and in `verdict.json` → `notes`.
* The rim carries the **exact physical flux** (verification mode). The default
  transmissive closure also passes on this smooth case (see
  `results_sweep.json`), but it is not what the balance checks are built on.
* **The solver's gravity is not a parameter.** `solve_swe_1d` uses the module
  constant `tensordg.swe_1d.GRAVITY = 9.81 m/s^2`, so the design spec's
  dimensionless `g = 1` cannot be exercised without changing the solver (out of
  scope here). `run.py` raises a clear error instead of silently comparing a
  9.81 m/s^2 run against a 1 m/s^2 reference -- a mistake that produced a
  spurious "Nonphysical SWE state" failure in an earlier sweep.
* **An independent finite-volume cross-check was attempted and abandoned.**
  A 1st-/2nd-order Rusanov FV solver (numpy, no TensorDG code) loses positivity
  after ~3 steps (`t ~ 0.003`) for every rim treatment tried, because
  Rusanov's artificial viscosity `a ~ 2c` is as large as the physical flux
  variation of this strongly sheared basin and the two rim cells then carry an
  O(1) spurious momentum source. A working independent FV would need a
  hydrostatic-reconstruction FV; the *analytic* residual certificate of
  `reference.py` carries the independence argument instead.

## 6. References

* Thacker, W. C. (1981). *Some exact solutions of the nonlinear shallow-water
  equations.* J. Fluid Mech. **107**, 499–508.
* Toro, E. F. (2009). *Riemann Solvers and Numerical Methods for Fluid
  Dynamics*, 3rd ed., Springer (Sec. 13.5.2).
* Repo: `tensordg/swe_exact.py` (`thacker_planar_basin`,
  `thacker_planar_basin_boundary_flux`), `docs/thacker_validation_gap_corrected.md`
  (m6377: reference re-derivation), `docs/tensordg-swe-bed-slope-source-fix.md`
  (analytic bed-slope source term).
