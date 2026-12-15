# Goal-oriented ADER-DG on a smooth periodic line

This opt-in TensorDG study combines automatic differentiation of a local high-order predictor with reverse differentiation of a terminal observation. It extends the C11 numerical core. The original Burgers step delegates to the same conservative corrector with its original flux and default backend. There is no platform API change.

## Scope

The initial field is 0.2 + 0.8 sin(2πx) on [0,1] with periodic transport. The flux is u^m/m for m in {1,2,3}. A terminal observation integrates u or u²/2 against a Gaussian density over the unit interval. The density is restricted to that interval without renormalization. There are no shocks, limiters, wall effects or trained models here. The implementation assumes the stated smooth data and a unit speed bound. It enforces a pre-shock horizon and a conservative step ceiling of 0.25 min(h)/7.

```python
from tensordg.goal_ader import Goal, adapt

result = adapt(Goal(.53, .055), 1e-7, final=.06, power=2, initial_order=2)
print(result["status"], result["value"])
for r in result["history"]:
    print(r["cells"], r["steps"], r["indicator"], r.get("marked_cells"))
```

A finite value after a cap is diagnostic. Only ESTIMATED meets the internal criterion. A separate reference test is required to claim a physical accuracy result.

## How the two derivatives interact

With normalized Taylor coefficients a(i,j) for time and space, initialize row zero with the value and three spatial derivatives divided by factorials. Cauchy products evaluate the polynomial flux in a truncated bivariate algebra. The conservation law advances one row at a time by

    a(i+1,j) = -(j+1)/(i+1) * coefficient(i,j+1, flux).

The resulting predictor uses the value through the third time derivative for order four. The low-order alternative keeps only the first time derivative. The manual flux speed and the order-two shortcut are explicit. Pure Taylor-mode AD is used for the high-order jets. The original nested PyTorch JVP is an additional Burgers control. All variants integrate the same volume and shared Rusanov interface flux. On a nonuniform mesh, the weights in the global conserved quantity are cell widths.

On each retry, form a coarse trajectory U and an enriched one V with bisected cells, half steps and order four. P exactly restricts a cubic to its children. F denotes two enriched steps over one coarse time interval and H denotes two fourth-order half steps on the parent grid. Split the defect at slab k into

    space = F(P U_k) - P H(U_k)
    time  = P H(U_k) - P U_(k+1).

Use reverse AD on V to obtain derivatives of the final observation with respect to every slab endpoint. Pair each defect with the derivative at its right endpoint. Include the initial projection mismatch and terminal quadrature transfer. The result predicts the difference between the two discrete targets. Its unexplained part is retained as a nonlinear remainder. This is exact up to roundoff on linear transport with a linear observation. The linearization follows the active Rusanov branch. Refinement choices are outside the derivative.

The goal policy marks 75% of the accumulated absolute weighted spatial contributions, extended to adjacent cells. The temporal policy marks 90% of absolute slab contributions. It promotes order two to four or splits an order-four step. Space refinement respects the common CFL limit. Each mesh restarts from the prescribed data. The residual ablation uses unweighted modal defect norms for cell selection and retains the same temporal control and adjoint audit. The uniform policy bisects everything.

For both dual policies the stopping indicator is twice the larger of the absolute two-grid difference and the sum of absolute net spatial, temporal and remainder terms. This limits cancellation between channels. The cheaper uniform control uses twice the absolute two-grid difference. These are empirical indicators and provide no rigorous bound. Compare routes by independent reference error at a common budget. All retries, adjoints, mesh transfers and error computations are timed. The count of forward cell steps includes replay and enrichment but excludes reverse costs. Only wall time is used to compare total cost.

## Reproduction

Use a fresh output path with the source tree on the Python path. The numerical core uses torch and NumPy. Install SciPy for independent reference quadrature and the study scripts. Use pytest for testing.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_goal_ader.py tests/test_ader_burgers.py
out=$(mktemp -d)
python -m benchmarks.goal_checks "$out/checks.json"
python -m benchmarks.goal_ader_study "$out/paths"
python -m benchmarks.goal_reuse "$out/paths" "$out/phase.jsonl"
python -m benchmarks.goal_control "$out/control.jsonl"
```

The checks include convergence on three fluxes, locality with a moved sensor and a deliberately capped cancellation case. The study retains a warmup and five randomized blocks. Each timing row binds the complete trajectory metadata by SHA-256. Identical payloads share one JSON line. Independent material and Eulerian characteristic quadratures score the nominal problems. The reuse experiment changes input phase while freezing the calibrated schedule. No live accuracy guarantee is implied.

The separate minimum-norm control study uses 50 cells and 50 time steps. A source impulse is added after each step. Groups of the 10,000 space-time modal coefficients share normalized parameters. The requested single terminal change is 0.0001. Its one-row sensitivity g defines the minimum-norm solution g times the change divided by the squared norm of g. This problem is rank one at every dimension. It cannot identify an arbitrary source. An independently integrated linear ADER operator provides a hand-transposed recurrence, AD through that recurrence and serial centered differences. Native AD uses the full TensorDG step. All timers include construction of any linear blocks, the baseline, gradient, update and verification, with a common native replay outside timing. Fixed grid construction is shared. The FD comparison uses two evaluations per coordinate. No comparison to a batched FD implementation is implied.

## First CPU checks

The targeted C11 and goal tests passed on CPU FP64 with Python 3.12.16, PyTorch 2.15.0+cpu, NumPy 2.3.5 and SciPy 1.17.0. Uniform refinement of 12, 24 and 48 cells produced L2 orders from 3.85 to 4.05. Moving the sensor from 0.23 to 0.78 moved the selected cells from [2,3,4] to [11,12] before adding neighbors. The small CPU problems demonstrate localization and also show substantial estimator overhead. See the corresponding ADNUM R15 evidence for full samples and limitations.
