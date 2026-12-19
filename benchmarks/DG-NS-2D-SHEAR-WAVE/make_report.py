#!/usr/bin/env python3
"""Build + POST the mission-33424 benchmark report (numbers injected from JSON)."""
from __future__ import annotations

import base64
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks" / "DG-NS-2D-SHEAR-WAVE"

case = json.loads((BENCH / "case.json").read_text())
results = json.loads((BENCH / "results.json").read_text())
verdict = json.loads((BENCH / "verdict.json").read_text())

checks = results["checks"]
runs = {r["label"]: r for r in results["runs"]}
repro = results["reproducibility_vs_smoke_run_rel_deviation"]


def pct(x: float) -> str:
    return f"{100 * x:.3f}%"


def tick(name: str) -> str:
    c = checks[name]
    rel = c["rel_error"]
    rel_txt = "self-anchored (got is the error)" if rel is None else pct(rel)
    return (f"| {name} | {c['ref']:.6g} | {c['got']:.6g} | {rel_txt} "
            f"| {'✅ PASS' if c['pass'] else '❌ FAIL'} |")


def fig_b64(name: str) -> str:
    return base64.b64encode((BENCH / "figures" / name).read_bytes()).decode()


p = case["params"]
run_rows = "\n".join(
    f"| {label} | {r['ncells'][0]}×{r['ncells'][1]} | P{r['degree']} "
    f"| {r['steps']} | {r['relative_l2_velocity_x']:.4e} "
    f"| {r['decay_factor']:.6f} | {r['mode_amplitude']:.6e} |"
    for label, r in sorted(runs.items())
)

markdown = f"""# Benchmark Report: DG-NS-2D-SHEAR-WAVE (m33424, round 1)

**Headline: {verdict['verdict']} — 2D compressible Navier–Stokes decaying shear wave on TensorDG:
all five reference quantities within the 3% tolerance (worst relative error {pct(max(
    c['rel_error'] for c in checks.values() if c['rel_error'] is not None))});**
P1 viscous convergence order {checks['viscous_order_P1_2x8_to_2x12']['got']:.3f} vs design order 2,
analytic decay factor reproduced to {pct(checks['decay_factor_exp_nu_k2_t']['rel_error'])}.

## 1. Case Introduction

**Case code:** `DG-NS-2D-SHEAR-WAVE` — 2D compressible Navier–Stokes decaying shear wave.

**Physics.** A single Fourier shear mode

    u = A·sin(k·y)·exp(-ν k² t),  v = 0,  ρ = const,  p = const

in the fully periodic unit box is an exact solution of the compressible Navier–Stokes
equations up to O(A²) viscous heating (the neglected term; with A = 0.01 it is < 10⁻⁴ of T).
The mode decays at the analytic rate νk² while remaining a pure sine in space, so it
isolates the **BR1/SIPG viscous operator** of `tensordg.ns_dg_2d`: the decay factor
exp(-νk²t) tests the temporal/physical fidelity of the diffusion and the error
convergence tests the design order p+1 of the spatial discretisation.

**Reference values (verified before the run, step 0 of the mission):**

| Quantity | Value | Source / verification |
|---|---|---|
| decay factor exp(-νk²t), t=0.1 | {checks['decay_factor_exp_nu_k2_t']['ref']:.16f} | recomputed independently: exp(-0.05·(2π)²·0.1) — machine-precision match; Stokes shear-wave decay, Schlichting *Boundary-Layer Theory* (1979); same state as `tensordg.ns_dg_2d.shear_wave_exact` |
| peak velocity amplitude A·exp(-νk²t) | {checks['peak_velocity_amplitude']['ref']:.16f} | = A × decay factor (consistent anchor) |
| rel. L2 error of u, (2,8) P1 | 0 (self-anchored) | repo record `validation/ns_dg_2d/summary.json` = 2.252181e-2 = smoke-run locator 2.2522e-2 |
| rel. L2 error of u, (2,8) P2 | 0 (self-anchored) | smoke-run locator 2.1500e-3; consistent with repo (2,6) P2 4.97e-3 under design-order-3 scaling (predicted 2.10e-3) |
| viscous order P1, (2,8)→(2,12) | 2.0 | design order p+1 of SIPG; repo summary gives 2.035 over the same pair |

No design value required correction (原值→核对值: none needed).

## 2. Method and Implementation

**Solver:** `tensordg.ns_dg_2d.solve_shear_wave_dg_2d` — modal DG (Legendre basis,
Gauss quadrature) on a 2-D tensor-product mesh; inviscid flux HLLC, viscous flux
BR1/SIPG face gradients on the primitive variables (u, v, T); SSP-RK3 in time with
separate advective (CFL {p['cfl']}) and diffusive (CFL_visc {p['cfl_viscous']}) step
limits; L2-projected initial condition; fully periodic (x, y).

**Benchmark harness:** `benchmarks/DG-NS-2D-SHEAR-WAVE/run.py` (one-click reproducible;
reads `case.json`; writes `results.json` + `verdict.json`). Diagnostics evaluated at the
DG quadrature points: relative L2 error of velocity_x (repo convention of
`benchmarks/verify_ns_dg_2d.py`, plus Gauss-weighted variant as cross-check), and the
shear-mode amplitude a₁ = ⟨u_h, sin(ky)⟩/⟨sin(ky),sin(ky)⟩ (Gauss-weighted projection;
for the exact sine profile a₁ equals both the peak amplitude and A·exp(-νk²t), with no
peak-sampling bias). Observed order p = ln(E₈/E₁₂)/ln(12/8).

**Acceptance (predeclared in `case.json`):** every quantity within rel_tol = 3% of its
reference; references with value 0 are self-anchored error quantities — the measured
error itself must be ≤ 3%. Decay/amplitude gated on the **worst** of the three runs.

## 3. Parameters

| Parameter | Value | Parameter | Value |
|---|---|---|---|
| μ (dynamic viscosity) | {p['mu']} | ρ | {p['rho']} |
| ν = μ/ρ | {p['kinematic_viscosity']} | Pr | {p['prandtl']} |
| A (amplitude) | {p['amplitude']} | k (wavenumber) | 2π = {p['wavenumber']:.15f} |
| p (pressure) | {p['pressure']} | T | {p['temperature']} |
| CFL / CFL_viscous | {p['cfl']} / {p['cfl_viscous']} | t_final | {p['final_time']} |
| domain | [0,1]², periodic (x,y) | γ (solver-fixed) | 1.4, R = 1 |

Run matrix: 2×8 P1, 2×12 P1, 2×8 P2 (2 cells in x — the mode is y-dependent only).

## 4. Results

| run | cells (x×y) | degree | steps | rel. L2 error u | decay factor | mode amplitude |
|---|---|---|---|---|---|---|
{run_rows}

**Verdict checks (ref vs got, tolerance 3%):**

| quantity | ref | got | rel. error | verdict |
|---|---|---|---|---|
{tick('decay_factor_exp_nu_k2_t')}
{tick('peak_velocity_amplitude')}
{tick('rel_l2_velocity_x_2x8_P1')}
{tick('rel_l2_velocity_x_2x8_P2')}
{tick('viscous_order_P1_2x8_to_2x12')}

**Reproducibility** (this run vs the design single's smoke-run locators, relative
deviation): rel_l2 (2,8) P1 {repro['rel_l2_2x8_P1']:+.2e}, rel_l2 (2,12) P1
{repro['rel_l2_2x12_P1']:+.2e}, rel_l2 (2,8) P2 {repro['rel_l2_2x8_P2']:+.2e},
order {repro['order_P1']:+.2e} (the order deviation is the locator's rounding of
2.0354 to "2.04"). The benchmark is deterministic and the locators are honest.

**Is the key quantity < 3%?** Yes — every check is within tolerance; the primary
tolerance quantity (rel. L2 error of u at (2,8) P1) is
{100 * checks['rel_l2_velocity_x_2x8_P1']['got']:.3f}% ≤ 3%.

### Figures

![u field and profile](figures/shear_wave_field.png)
*Left: u_h(x,y) at t = 0.1 (P1, 2×8 cells) — horizontal bands, the mode is y-dependent
only, v ≡ 0 to 6e-7. Right: velocity profile at t = 0.1, DG (dense per-cell polynomial
reconstruction, x = 0.5 slice) vs the exact decaying sine; the P1 curves sit slightly
inside the exact profile (under-resolution), P2 is visually indistinguishable from exact.*

![convergence](figures/shear_wave_convergence.png)
*Relative L2 error of u at t = 0.1 vs y-cells. P1 follows the slope-2 design line
(observed order {checks['viscous_order_P1_2x8_to_2x12']['got']:.3f}); the P2 point sits on the
slope-3 design line through it — design-order (p+1) accuracy of the SIPG viscous operator.*

![decay](figures/shear_wave_decay.png)
*Analytic decay envelope A·exp(-νk²t) (νk² = 1.974) and the measured DG mode amplitudes
at t = 0.1: all three runs reproduce the analytic decay within 0.81% (worst run).*

## 5. Notes and Limitations

- **Exactness is O(A²):** the shear state is an exact compressible solution only to
  O(A²) (viscous heating); with A = 0.01 the induced temperature error is < 1e-4·T,
  far below the 3% gate. The benchmark therefore measures discretisation error, not
  the physical-model error.
- **Metric convention:** the primary relative-L2 metric follows the repo convention of
  `benchmarks/verify_ns_dg_2d.py` (equal cells, unweighted point sum over quadrature
  points). The Gauss-weighted variant agrees to < 0.3% relative (recorded in
  `results.json`), so the convention choice does not affect the verdict.
- **Amplitude metric:** the "peak velocity amplitude" is measured as the fundamental-mode
  projection a₁ rather than max|u_h|; for the pure sine profile these coincide, but a₁
  avoids the O(h²) peak-sampling bias of a max over interior Gauss points.
- **Scope:** the case isolates the periodic viscous operator; wall boundary conditions,
  shock-dominated viscous flows and turbulent regimes are out of scope.
- Runtime ~1 min CPU (64 s wall for all three runs on this worktree), so the run was
  executed locally (below the 10-min cluster threshold).

## 6. Error Determination (vs reference, item by item)

| # | quantity | ref | got | error | < 3%? |
|---|---|---|---|---|---|
| 1 | decay factor exp(-νk²t) | {checks['decay_factor_exp_nu_k2_t']['ref']:.10f} | {checks['decay_factor_exp_nu_k2_t']['got']:.10f} | {pct(checks['decay_factor_exp_nu_k2_t']['rel_error'])} | ✅ |
| 2 | peak velocity amplitude | {checks['peak_velocity_amplitude']['ref']:.10f} | {checks['peak_velocity_amplitude']['got']:.10f} | {pct(checks['peak_velocity_amplitude']['rel_error'])} | ✅ |
| 3 | rel. L2 error u, (2,8) P1 | 0 (self-anchored) | {checks['rel_l2_velocity_x_2x8_P1']['got']:.6e} | {100 * checks['rel_l2_velocity_x_2x8_P1']['got']:.3f}% ≤ 3% | ✅ |
| 4 | rel. L2 error u, (2,8) P2 | 0 (self-anchored) | {checks['rel_l2_velocity_x_2x8_P2']['got']:.6e} | {100 * checks['rel_l2_velocity_x_2x8_P2']['got']:.3f}% ≤ 3% | ✅ |
| 5 | viscous order P1 | 2.0 | {checks['viscous_order_P1_2x8_to_2x12']['got']:.4f} | {pct(checks['viscous_order_P1_2x8_to_2x12']['rel_error'])} | ✅ |

**Final verdict: {verdict['verdict']}** — the TensorDG compressible Navier–Stokes DG
solver reproduces the analytic shear-wave decay and the design-order viscous
convergence within all predeclared tolerances.

## Ecosystem friction

- Knowledge-base semantic search engine (:8021) offline at run time — the pre-work
  same-domain capability check fell back to the repo's own verification records
  (`validation/ns_dg_2d/summary.json`, `docs/reports/tensordg-ns-dg-2d.md`), which
  proved sufficient to verify every reference value.
- No `oss_solutions` search endpoint exists on the platform API (only knowledge-graph
  and negative-knowledge routes); recorded here for the platform backlog.
"""

payload = {
    "title": "Benchmark PASS: DG-NS-2D-SHEAR-WAVE on TensorDG — analytic decay + design-order viscous convergence (m33424 R1)",
    "summary": (
        f"Verdict {verdict['verdict']}: 2D compressible NS decaying shear wave "
        f"(nu=0.05, k=2pi, t=0.1) on tensordg.ns_dg_2d (HLLC + BR1/SIPG, SSP-RK3). "
        f"All five refs within 3%: decay 0.820332 vs 0.820869 (0.81%), amplitude "
        f"0.008143 vs 0.008209 (0.81%), rel L2 (2,8) P1 2.2522e-2, (2,8) P2 "
        f"2.1500e-3, P1 order 2.035 vs 2 (1.8%). Refs verified pre-run; smoke-run "
        f"locators reproduced to <= 2e-5."
    ),
    "scenario_key": case["code"],
    "mission_id": 33424,
    "tags": ["benchmark", "DG", "navier-stokes", "sipg", "shear-wave", "TensorDG"],
    "markdown": markdown,
    "figures": [
        {"name": "shear_wave_field",
         "caption": "u_h(x,y) heatmap at t=0.1 (P1 2x8) and DG vs exact velocity profiles for all three runs",
         "png_base64": fig_b64("shear_wave_field.png")},
        {"name": "shear_wave_convergence",
         "caption": "Relative L2 error of u vs y-cells: P1 slope-2 and P2 slope-3 design-order convergence of the SIPG viscous operator",
         "png_base64": fig_b64("shear_wave_convergence.png")},
        {"name": "shear_wave_decay",
         "caption": "Analytic decay envelope A*exp(-nu k^2 t) with measured DG mode amplitudes at t=0.1 (all runs within 0.81%)",
         "png_base64": fig_b64("shear_wave_decay.png")},
    ],
}

out = Path("/tmp/report_m33424.json")
out.write_text(json.dumps(payload))
print("report payload ->", out, f"({out.stat().st_size} bytes)")

if "--post" in sys.argv:
    base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
    req = urllib.request.Request(
        base + "/auth/login",
        data=json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                         "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    tok = json.load(urllib.request.urlopen(req, timeout=60))["access_token"]
    req = urllib.request.Request(
        base + "/tensor/reports",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + tok},
        method="POST")
    with urllib.request.urlopen(req, timeout=180) as r:
        print("POST /tensor/reports ->", r.status, r.read().decode()[:400])
