# Split error control and local ADER updates

Research modules for ADNUM R16 through R19. Pure DG on periodic domains, CPU FP64. Other TensorDG defaults and public interfaces are unchanged. See [the R15 method](goal-ader.md) for fluxes and the characteristic solution. Use the separate R16–R19 archive in TensorPapers for raw costs and failures.

## A single call

```python
from tensordg.goal_budget import Goal, control, guarded
from tensordg.ader_stripes import Strips, mark_strips

trial = control(Goal(.495, .04), 2, .06, 1e-7, policy="joint4")
for row in trial["history"]:
    print(row["steps"], row["indicator"], row.get("action"))
print(trial["status"], trial["value"])

choice = mark_strips(16, .08)
grid = Strips(16, choice["strips"])
u, info = grid.run(.08, local=True)
print(info, grid.error(u, .08))
```

The two experiments have different scopes. The first adjusts a 1D plan using a tolerance. The second tests the transfer of spatial attribution to 2D with a fixed strip count and conservative two-rate updates. It does not optimize all four variables in 2D.

## R16. Keep acceptance independent of the marking method

For each plan compute a scalar observation of four trajectories.

| Name | Mesh | Space | Time |
| --- | --- | --- | --- |
| U | current | current | current |
| H | current | current | twice the steps, q4 |
| P | current | all P3 | twice the steps, q4 |
| V | bisected | all P3 | twice the steps, q4 |

Write T = H − U, D = P − H, X = V − P in observation space. Stop on twice the sum of absolute contributions. If the mesh is already P3, reuse H for P. Neither cancellation within a channel nor a common bias is excluded. ESTIMATED means the internal criterion passed. Only an external reference can assign an empirical pass. Caps keep their last numerical value for diagnosis.

## R17. Differentiate the tail only on rejection

The estimator runs without a tape and keeps paired ring buffers. For parent trajectory H restricted to fine cells by B and fine trajectory V, let e_j = V_j − B H_j. For a fine step F, form d_j = F(B H_j) − B H_{j+1}. Replay the final k fine steps on the AD tape starting at the stored cut. Pair the cut mismatch with the cut adjoint and pair each defect with its right endpoint adjoint. Include terminal quadrature transfer. Sum absolute contributions by parent cell for marking. A short window assigns earlier errors to their location at the cut, so temporal truncation can change spatial ranking even for a linear goal with exact net attribution. Nonlinear remainder and the cost of replay are recorded.

The hand and uniform routes bisect all cells. Hand uses explicit jets. Full and local use Taylor jets with full and four-step windows, respectively. Raw uses terminal modal discrepancies without goal weights. Base cost is 7 or 9 times the trial cell-step count. Replay adds 4 k times the number of parent cells plus a reverse pass over 2 k times that count of cells. These work measures exclude setup and memory traffic. Compare elapsed time under a common external budget.

## R18. Candidate plans

Joint starts from P2/q2, joint4 from P3/q4. Joint_raw uses the P2/q2 start with unweighted marking. Modal P2 cells keep a zero fourth slot, so storage is padded. The mask is applied at initialization and after every step. Fluxes are shared and only nonconstant modes are removed. Mark the smallest prefix accumulating 75 percent of the weight, extend by one neighbor and enumerate feasible changes.

- Raise marked P2 cells to P3, or all remaining P2 cells if none are marked.
- Bisect the marked cells, doubling the global step count if CFL requires it.
- Double the global step count without changing the mesh.
- Raise q2 to q4.

Rank by predicted removal of absolute indicator per unit of next-trial work. The forecast discounts a q2 base step to 0.65 units, predicts 90 percent removal for q promotion and 1 − 2^(−q) for time bisection. Space bisection predicts removal of 7/8 and 15/16 of the marked shares of degree and mesh defects. Degree promotion credits its share of the degree defect. These are explicit heuristic priors. Each action is checked by recomputation. The forecast is neither a measured cost nor a global minimizer. The separate guarded route restarts a capped joint4 solve once with uniform explicit jets and charges all attempts. All limits apply per attempt.

## R19. Unsplit 2D local stepping

Strips run through the y direction. A selected parent column is split into two columns of half width. For positive constant a,b, apply the local Legendre directional derivative −a D_x − b D_y repeatedly, scaling by dt/j for coefficient j. The truncated Taylor polynomial includes mixed derivatives through degree three. The linear predictor uses this recurrence directly. Reverse AD is applied to the strip indicator and to the sensitivity check. There is no AD claim for the explicit 2D flux formula itself.

A coarse predictor is integrated separately over each half of a macro step. Fine cells build a new predictor after their first half step. Store incoming fine-face integrals in a register. The coarse update consumes the exact same time integrals that left the upwind cells. Telescoping holds at synchronization times. The two homogeneous limits reduce to one or two common steps. A moving mesh, arbitrary refinement ratios, shocks, general velocities and local y refinement are outside scope.

## Run from the TensorDG checkout

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_goal_budget.py tests/test_ader_stripes.py tests/test_goal_ader.py tests/test_ader_burgers.py
out=$(mktemp -d)
python -m benchmarks.goal_stopping_audit > "$out/stress.json"
python -m benchmarks.goal_holdout "$out/holdout.jsonl"
python -m benchmarks.goal_cost "$out/cpu"
python -m benchmarks.goal_strips "$out/strips.jsonl"
python -m benchmarks.goal_confirmation "$out/confirmation.jsonl"
```

The stress replay intentionally checks the pinned R15 dependency bytes. The holdout is a single-decision diagnostic. R17 and R18 share a complete cost campaign with warmups. R19 includes both a convergence study and a secondary common-calibration check. The secondary design was fixed after looking at the first study. All field references are withheld from control.
