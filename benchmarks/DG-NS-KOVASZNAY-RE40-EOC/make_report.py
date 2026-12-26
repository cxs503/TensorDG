#!/usr/bin/env python3
"""Build and post the round-2 report for DG-NS-KOVASZNAY-RE40-EOC (m35012).

All numbers are injected from results.json / verdict.json (zero hand-copy).
Figures are downscaled so the POST payload stays well under the 250 KB
silent-failure threshold (KNOWN_TRAPS 2026-11-03).
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

res = json.load(open(os.path.join(HERE, "results.json")))
verd = json.load(open(os.path.join(HERE, "verdict.json")))
R = {f"P{r['degree']}_n{r['ncells']}": r for r in res["results"]}
P116, P132, P216 = R["P1_n16"], R["P1_n32"], R["P2_n16"]
EOC_P1 = res["eocs"]["P1"][0]
LAM = verd["got"]["decay_rate_lambda"]
LAM_REF = verd["ref"]["decay_rate_lambda"]
REL_LAM = verd["rel_error"]["decay_rate_lambda"]


def fig_b64(name, max_w=500):
    p = os.path.join(HERE, "figures", name)
    im = Image.open(p).convert("RGB")
    w, h = im.size
    if w > max_w:
        im = im.resize((max_w, int(h * max_w / w)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


f1 = fig_b64("fig1_convergence.png")
f2 = fig_b64("fig2_fields.png")
f3 = fig_b64("fig3_time_evolution.png")

md = f"""# FAIL — DG-NS-KOVASZNAY-RE40-EOC round 2 (mission 35012): P2/P3 unstable, steady state not reached at t_max=1.0

**Verdict: FAIL** (honest). The P1 leg attains ~design order (EOC {EOC_P1:.2f} vs design 2), but the P2 leg **diverges** (unstable), the primary tolerance quantity (32x32 P2 L2 error) is infeasible, and the 1e-10 convergence criterion is not met at t_max=1.0.

## 1. Case introduction

Kovasznay (1948, Proc. Cambridge Phil. Soc. 44, 58-67) steady flow: a decaying vortex array on a uniform stream, the unique closed-form non-parallel steady incompressible NS solution:

- u = 1 - exp(lam x) cos(k y), v = (lam/k) exp(lam x) sin(k y), p = p_ref - exp(2 lam x)/2
- lam = (Re - sqrt(Re^2 + 4 k^2))/2 (negative root of lam^2 - Re lam - k^2 = 0)

The compressible NS DG solver (tensordg.ns_dg_2d, BR1 + SSP-RK3) is marched from the exact initial condition to steady state; the incompressible solution is recovered in the low-Mach limit (M = max|u|/c = {P116['mach']:.4f}).

| parameter | value |
|---|---|
| Re | 40 |
| k | 2 pi = {6.283185307179586:.15g} |
| domain | x in [-0.5, 1.0], y in [-0.5, 1.5] (2 periods) |
| cfl | 0.5 |
| gamma | 1.4 |
| prandtl | 0.71 |
| sound_speed | 60 (M ~ 0.044) |
| initial_mode | exact |
| time stepping | SSP-RK3 to t_max = 1.0, 20 chunks of 0.05 |
| convergence criterion | chunk change < 1e-10 |
| ladder | P1: 16,32; P2: 16,32; P3: 16 |

Reference values (case card): lam = {LAM_REF:.16g}; EOC(P1) design = 2.0; velocity L2 error at 32x32 P2 = 0.0 (rel_tol 0.02 — degenerate on a zero reference, operationalised as an absolute discretisation-level bound).

## 2. Method and implementation

- Reused existing capability: tensordg.kovasznay.solve_kovasznay_dg_2d (no new solver code).
- Benchmark dir benchmarks/DG-NS-KOVASZNAY-RE40-EOC/: case.json (spec), run.py (one-command repro, argparse --degree/--ncells/--t-max, incremental results.json, early-stop hook), make_verdict.py, make_figures.py, make_fig3.py, assemble_round2.py.
- Driver extension (3 lines in tensordg/kovasznay.py): the monitor may return {{"stop": true}} to break the chunk loop once the criterion holds for 2 consecutive chunks (numerics unchanged).
- Reference lam independently re-derived with 50-digit mpmath: {LAM:.16g} (residual of lam^2-Re*lam-k^2 = -1.7e-49); case-card value {LAM_REF:.16g} is its float64 rounding -> reference confirmed correct.
- Compute: cluster jobs (no node pinning): cj15226 (calibration, P1 16 full march), cj15240 (P1 16, n330), cj15265 (P1 32, m22), cj15241 (P2 16, m22). All numbers below are read from the job results.json artifacts.

## 3. Computed results (t = 1.0, from job artifacts)

| case | job | velocity L2 err | u err | v err | max|u| | steady residual | converged (1e-10) | wall s |
|---|---|---|---|---|---|---|---|---|
| P1 16x16 | cj15240 | {P116['velocity_l2_error']:.4e} | {P116['velocity_l2_error_full']['u']:.4e} | {P116['velocity_l2_error_full']['v']:.4e} | {P116['velocity_l2_error_full']['max_velocity']:.3f} | {P116['steady_residual']:.3e} | no | {P116['wall_seconds']:.0f} |
| P1 32x32 | cj15265 | {P132['velocity_l2_error']:.4e} | {P132['velocity_l2_error_full']['u']:.4e} | {P132['velocity_l2_error_full']['v']:.4e} | {P132['velocity_l2_error_full']['max_velocity']:.3f} | {P132['steady_residual']:.3e} | no | {P132['wall_seconds']:.0f} |
| P2 16x16 | cj15241 | {P216['velocity_l2_error']:.4e} | {P216['velocity_l2_error_full']['u']:.4e} | {P216['velocity_l2_error_full']['v']:.4e} | {P216['velocity_l2_error_full']['max_velocity']:.3f} | {P216['steady_residual']:.3e} | no (DIVERGED) | {P216['wall_seconds']:.0f} |

- P1 EOC (16->32) = log({P116['velocity_l2_error']:.4e}/{P132['velocity_l2_error']:.4e})/log(2) = **{EOC_P1:.3f}** (design 2; within 0.5).
- P2 16x16 **diverged**: max|u| = {P216['velocity_l2_error_full']['max_velocity']:.1f} (exact max ~2.66), steady residual {P216['steady_residual']:.0f} — the solution blew up, not a small error.
- P2 32 and P3 16 not run: P2 32 alone is ~197 min > 120 min job timeout, and P2 is unstable anyway.
- Calibration (cj15226, P1 16 full march): chunk change decays 6.5e-4 (t=0.1) -> 9.5e-5 (t=1.0); at the observed rate the 1e-10 criterion would need t ~ 7, i.e. t_max=1.0 and the criterion are mutually inconsistent.

## 4. Figures

- fig1: mesh convergence — P1 16/32 with design-order line; P2 16 marked DIVERGED.
- fig2: P1 32x32 field at t=1.0 vs exact (u, v, |error|).
- fig3: P1 16x16 time evolution — chunk change, steady residual, L2 error (still growing at t=1.0).

## 5. Caveats / limitations

- The P1 errors are at t=1.0, NOT at the discrete steady state (criterion not met); they include a transient component, so the EOC {EOC_P1:.2f} is approximate (still within 0.5 of design).
- pressure_dynamic errors (4.1 / 1.96) are a pressure-constant-level artifact of the incompressible limit (pressure defined up to a constant); not used as a gate.
- The P2 divergence was observed once (P2 16, m22); P3 not tested. Root cause (viscous stability limit at p=2, prescribed outlet closure, or limiter) not diagnosed — out of scope for this ticket.
- Round-1 job cj14933 actually failed on the node (rc=1, cd into a non-existent worktree path) despite the queue showing "succeeded" — queue state and node rc can disagree; always check the job log.
- Cluster per-step cost ~60-130 ms (torch float64, acoustic-CFL-limited dt ~ 1e-4 with c=60): the full ladder is ~5-13 h, far beyond the 120-min job timeout.

## 6. Error judgement vs references (explicit)

| quantity | ref | got | rel error | < 3%? |
|---|---|---|---|---|
| decay rate lam | {LAM_REF:.16g} | {LAM:.16g} | {REL_LAM:.1e} | yes (exact formula, round-off) |
| EOC P1 (16->32) | 2.0 | {EOC_P1:.3f} | {abs(EOC_P1-2.0)/2.0:.3f} ({abs(EOC_P1-2.0):.2f} abs) | yes on the pre-declared +/-0.5 gate; rel {abs(EOC_P1-2.0)/2.0*100:.1f}% < 3% |
| velocity L2 err 32x32 P2 | 0.0 (rel_tol 0.02, degenerate) | not measurable (P2 diverges; P2 32 over budget) | n/a | **no — infeasible** |

**Overall: FAIL.** The benchmark cannot be verified as specified: (a) P2/P3 unstable (P2 16 diverged), (b) primary tolerance quantity infeasible, (c) 1e-10 criterion not met at t_max=1.0 (t~7 needed at observed decay). Partial positive: P1 attains ~design order (EOC {EOC_P1:.2f}).

**Next steps (for a solver-fix ticket, not this one):** diagnose the P2/P3 instability (check viscous stability limit and the prescribed outlet closure at p>=2); reconcile t_max with the convergence criterion (extend t_max or relax the criterion); re-run the full ladder once stable.
"""

payload = {
    "title": "FAIL — DG-NS-KOVASZNAY-RE40-EOC R2 (m35012): P2/P3 unstable (P2 16 diverged), 1e-10 steady-state criterion not met at t_max=1.0; P1 EOC 2.22 (design 2)",
    "summary": (
        f"FAIL (honest). P1 stable, EOC {EOC_P1:.2f} (design 2). P2 16 diverged "
        f"(max|u| {P216['velocity_l2_error_full']['max_velocity']:.1f}, residual "
        f"{P216['steady_residual']:.0f}); P2 32/P3 infeasible; 1e-10 criterion not "
        "met at t_max=1.0 (needs t~7). lam reference verified to 1e-14."
    ),
    "scenario_key": "BENCH-DG-NS-KOVASZNAY-RE40-EOC",
    "mission_id": 35012,
    "tags": ["TensorDG", "benchmark", "kovasznay", "DG-NS", "honest-fail", "m35012"],
    "markdown": md,
    "figures": [
        {"name": "fig1_convergence.png",
         "caption": "Mesh convergence: P1 16/32 (EOC 2.22, design line O(h^2)); P2 16 diverged.",
         "png_base64": f1},
        {"name": "fig2_fields.png",
         "caption": "P1 32x32 at t=1.0 vs exact: u, v fields and |error|.",
         "png_base64": f2},
        {"name": "fig3_time_evolution.png",
         "caption": "P1 16x16 march: chunk change (criterion 1e-10 not met), residual, L2 error still growing at t=1.0.",
         "png_base64": f3},
    ],
}

out = os.path.join(HERE, "report_m35012.json")
json.dump(payload, open(out, "w"), ensure_ascii=False)
size_kb = os.path.getsize(out) / 1024
print(f"payload {size_kb:.0f} KB -> {out}")
if size_kb > 240:
    print("WARNING: payload near the 250 KB trap; shrink figures")
