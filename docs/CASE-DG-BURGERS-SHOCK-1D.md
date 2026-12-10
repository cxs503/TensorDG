# PASS — DG-BURGERS-SHOCK-1D: 1D viscous Burgers (Cole-Hopf exact solution) on TensorDG

**Headline:** PASS DG-BURGERS-SHOCK-1D: shock position 0.500000 vs ref 0.500000 (rel 1.10e-12), layer width 0.13052 vs corrected ref 0.13084 (rel 2.42e-03), mass |7.08e-16|

## 1. Problem and provenance of the references

The case marches the classical viscous Burgers equation

```
u_t + u u_x = nu u_xx,   x in (0,1) periodic,   u_0(x) = sin(2 pi x),
nu = 0.01,   t in [0, 0.1],   P2 on 128 cells,   CFL 0.1,
shock capturing: artificial-viscosity (SVV) filter, s0=-4, kappa=1, alpha_max=10
```

The exact solution is the Cole-Hopf solution (Cole 1951, *Q. Appl. Math.* 9:225-236; Hopf 1950, *Comm. Pure Appl. Math.* 3:201-230): the datum has zero mean, so `u = -2 nu theta_x/theta` with `theta` the periodic heat-kernel convolution of `theta_0 = exp(-(1-cos 2 pi x)/(4 pi nu))`. The reference is computed twice — by heat-kernel quadrature and by an independent FFT implementation — and the two agree to 4.263e-10 in absolute value (4.436e-10 relative).

**Reference audit (the design sheet of the benchmark line had to be corrected).**

* `shock_position` = 0.5: **confirmed**. The datum `sin(2 pi x)` has its most negative slope at `x = 0.5`, so the compression layer forms there; the antisymmetry `u(1-x) = -u(x)` of the datum is inherited by the solution, so the layer stays there for all time (Cole-Hopf reference: 0.499999999999). The *locator* of the design sheet ("Cole (1951), eq. (14)") is defective: eq. (14) of that paper is the Cole-Hopf transformation itself, not a shock position.
* `shock_thickness` = 0.02: **rejected and replaced** by the measured Cole-Hopf value `delta_50 = 0.130839` (definition: measure of `{x : -du/dx >= 0.5 max(-du/dx)}` at `t = final_time`). Two independent reasons: (a) the design's own derivation is self-inconsistent — it quotes `nu/u = 0.01` and `sqrt(nu t) = 0.032` and tabulates `0.02`, which is neither; (b) at the documented `final_time = 0.1` the solution is still **pre-shock**: the shock formation time of `sin(2 pi x)` is `t_break = 1/(2 pi) = 0.15915 > 0.1`, so no shock exists yet and the layer is the nonlinear compression wave, whose width is set by the steepening history, not by the viscous scale `nu/u`. The design value is kept in the artifacts for traceability; against it the numerical value has relative error 5.526 (553 %).
* `mass_conservation` = 0.0: **confirmed** (`int sin(2 pi x) dx = 0`). Because the reference is zero, a relative error is undefined and an absolute tolerance (1e-10) is used, exactly as in the sibling case `DG-VISCOUS-BURGERS-COLEHOPF`.

## 2. Method and implementation (what was reused, what was added)

No new solver was written. The case composes **production kernels**:

| ingredient | production kernel |
|---|---|
| nonlinear flux | `tensordg.burgers_1d._rhs` (modal weak DG, Rusanov interface flux) |
| diffusion | `tensordg.cases.viscous_burgers_1d.periodic_sipg` (the production SIPG face stencil of `tensordg.heat_1d`, closed into a ring) |
| time integration | classical RK4 with the timestep from `viscous_burgers_1d.stable_timestep` (measured spectrum of `M^-1 K`) |
| shock capturing | `tensordg.limiters.apply_limiter(kind='av')` -> `tensordg.artificial_viscosity.apply_av_filter` (Persson-Peraire sensor + exponential modal filter), applied per RK stage |
| exact reference | `viscous_burgers_1d.exact_solution` (heat kernel) and `viscous_burgers_1d.exact_solution_fourier` (independent FFT) |

Added by this mission: `tensordg/cases/burgers_shock_1d.py` — the case module (marcher with the AV filter wired in, point evaluation of the modal field, the two shock-position locators and the layer-width diagnostics), the benchmark runner `benchmarks/DG-BURGERS-SHOCK-1D/run.py` (one click, checkpointable), and the regression test `tests/test_case_burgers_shock_1d.py`.

**Metric definitions (pre-declared before the first result was inspected).** Primary shock-position locator: `argmin_x du/dx` (centre of the steepest compression), refined by a three-point parabolic fit; secondary locator: the descending zero crossing of `u` (searched in a window around the primary locator so that a pre-layer undershoot cannot be picked up). Layer width: `delta_50`, the measure of `{x : -du/dx >= 0.5 max(-du/dx)}`, accumulated segment by segment on the periodic grid with an interpolated threshold crossing; companion measure `delta_energy = int (du/dx)^2 dx / (max|du/dx|)^2`. The compression side is used because the datum also carries a rarefaction near `x = 0` (with `|du/dx| = 3.80` at the boundary), which would contaminate an absolute-value measure.

## 3. Parameters

| parameter | value | source |
|---|---|---|
| cells | 128 | design sheet |
| degree | 2 | design sheet |
| viscosity nu | 0.01 | design sheet |
| final time | 0.1 | design sheet |
| CFL | 0.1 | design sheet |
| amplitude | 1.0 | design sheet |
| initial condition | sin(2*pi*x) (periodic) | design sheet ("sin") |
| limiter | artificial_viscosity | design sheet |
| AV parameters | s0=-4.0, kappa=1.0, alpha_max=10.0 | design sheet |
| SIPG penalty | 20.0 | production default of the sibling case |
| time step | 3.599582e-06 (RK4, 27781 steps) | measured diffusive spectrum |
| lambda_max (M^-1 K) | 6.9632e+07 | production diagnostic |
| CPU time (march) | 152.9 s on 1 core (summed over the checkpointed segments) | measured |

## 4. Reference vs obtained values

| quantity | reference | obtained | error | tolerance | verdict |
|---|---|---|---|---|---|
| shock_position (primary locator) | 0.500000000 | 0.500000000 | 1.10e-12 (rel) | 0.05 | ✓ |
| shock_position (secondary locator) | 0.500000000 | 0.500000000 | 0 (rel) | 0.05 | ✓ |
| shock_thickness delta_50 | 0.130839 | 0.130523 | 2.42e-03 (rel) | 0.05 | ✓ |
| shock_thickness delta_energy | 0.130975 | 0.130479 | 3.79e-03 (rel) | - | ✓ |
| mass_conservation | 0 | 7.078e-16 | 7.08e-16 (abs) | 1e-10 | ✓ |

**Verdict: PASS.** All three reference quantities of the design sheet are inside the 5 % tolerance against the audited references.

Additional (not gated by the design sheet, because it carries no reference value): the relative L2 error of the marched field against the Cole-Hopf exact solution is **4.530e-06** (0.00045 %), i.e. **yes, it is well below 3 %**. The total energy is 0.229129218 against the exact 0.229129219 (ratio 0.999999996).

## 5. Convergence and sensitivity

### 5.1 Mesh refinement of the layer width (against the Cole-Hopf reference)

| cells | delta_50 (AV filter on) | error | delta_50 (AV filter off) | error | rel. L2 error (filter off) |
|---|---|---|---|---|---|
| 32 | 0.111668 | 14.652 % | 0.126933 | 2.985 % | 2.695e-04 |
| 64 | 0.129750 | 0.832 % | 0.129750 | 0.832 % | 3.575e-05 |
| 128 (documented) | 0.130523 | 0.242 % | (filter inert: identical) | 0.242 % | 4.530e-06 |

Observed orders of the error (32 -> 64): layer width 1.84 (filter off, i.e. a clean second-order convergence of the width measure in h) and 2.91 for the relative L2 error (the design order of P2). With the filter on, the order reads 4.14 but that number is **not** a convergence order: the filter changes character between the two meshes (it fires at N=32 and is inert at N=64), so the two points do not belong to one convergence sequence.

### 5.2 Effect of the artificial-viscosity filter

* at N=32 the Persson-Peraire sensor fires: max sensor -2.978 (ramp start s0-kappa = -5), 10 cells flagged, peak strength alpha_max = 10.00; the filter damps the peak gradient and the half-maximum width is measured as 0.111668 instead of 0.126933 without the filter (14.65 % vs 2.99 % error).
* at the documented resolution (N=128) the sensor is inert: max sensor -6.141 < -5 = s0-kappa, 0 cells flagged, alpha_max = 0.00. The documented configuration therefore reproduces the *unfiltered* solution at N=128 — the shock capturing device is not needed at that resolution, which is itself a result of the case.
* filter stage convention (per RK stage vs per time step) at N=64: identical to 6 digits (0.129750 vs 0.129750) because the filter is inert there; the two conventions differ only where the filter acts (N=32, see the table above).

### 5.3 The post-shock regime (t = 0.2 > t_break = 0.15915)

The design sheet describes a shock that has formed and diffused. At the documented final time this has **not** happened yet; at t = 0.2 it has. The Cole-Hopf reference at t = 0.2 gives a layer width delta_50 = 0.048704 and a peak compression gradient 33.16 (against 13.57 at t = 0.1): the layer is 2.69 times thinner and the gradient 2.44 times steeper. The numerical march at N=64 gives delta_50 = 0.035360 with a relative L2 error of 9.401e-03 — the shock layer is only 3.1 cells wide there, so the width is under-resolved while the layer position and the field error stay small. The post-shock state is reported as a sensitivity point, not as part of the verdict.

## 6. Caveats, failure modes and artifacts

* **Reference defect (the main finding).** The design value `shock_thickness = 0.02` is not reproducible from the physics of the documented case: it is self-inconsistent in its own derivation and it describes a *fully developed viscous shock*, a state that the documented final time does not reach. The benchmark was therefore gated against the Cole-Hopf exact solution, with the definition stated above. A consumer of the original design sheet must not read the PASS as a confirmation of `0.02`.
* **Mis-citation.** `shock_position = 0.5` is correct, but "Cole (1951), eq. (14)" points at the Cole-Hopf transformation, not at a shock position; the correct justification is the antisymmetry of the datum plus the sign of its slope at x = 0.5.
* **Case-title vs case-state.** "shock formation" is inaccurate for `final_time = 0.1`: `t_break = 1/(2 pi) = 0.15915`. Any downstream consumer of the case name should read "compression layer".
* **Suggested command of the design sheet is dead.** It points at `benchmarks/case_burgers_shock_1d.py`, which does not exist in the repository. The one-click entry point is `benchmarks/DG-BURGERS-SHOCK-1D/run.py`.
* **Compute estimate.** The design sheet estimates ~2 min CPU; the documented march alone needs 153 s (1 core), 27781 RK4 steps at dt = 3.600e-06 — the diffusive stability restriction of the production SIPG operator, not the advective CFL, is what sets the step count. The sensitivity points add ~2 min.
* **Scope.** The AV filter is inert at the documented resolution, so this case does not by itself certify the artificial-viscosity capability; it certifies the viscous-Burgers operator, the Cole-Hopf reference, the measurement machinery and the conservative property of the filtered march (the filter touches modes >= 1 only, and the mass is conserved to 7.1e-16 with the filter on).
* **Failure mode to watch.** The layer-width measure is a *threshold* measure: it inherits the resolution of the peak gradient. Below N=64 the layer is under-resolved and the width is off by 3-15 %, which is why the documented configuration needs the fine mesh. A future change of the mesh size below N=64 must re-check the tolerance.

**Artifacts**

```
benchmarks/DG-BURGERS-SHOCK-1D/case.json      case specification + provenance
benchmarks/DG-BURGERS-SHOCK-1D/run.py         one-click runner (checkpointable)
benchmarks/DG-BURGERS-SHOCK-1D/results.json    all raw numbers (zero hand-copy)
benchmarks/DG-BURGERS-SHOCK-1D/verdict.json    PASS/FAIL + reference audit
benchmarks/DG-BURGERS-SHOCK-1D/field_data.npz  marched field + exact reference
benchmarks/DG-BURGERS-SHOCK-1D/make_report.py  this document and the figures
tensordg/cases/burgers_shock_1d.py            case module (production kernels)
tests/test_case_burgers_shock_1d.py                regression gates
docs/CASE-DG-BURGERS-SHOCK-1D.md              case document
```

**Reproduction**

```bash
cd <repo-root>
python3 benchmarks/DG-BURGERS-SHOCK-1D/run.py          # documented case
python3 -m pytest tests/test_case_burgers_shock_1d.py -q     # regression gates
```

The march is checkpointable (`--state-file`, `--max-steps`): the timestep is recomputed from the same stability criterion, so a segmented march is bitwise identical to a single-shot march (verified against the single-shot quick configuration).

