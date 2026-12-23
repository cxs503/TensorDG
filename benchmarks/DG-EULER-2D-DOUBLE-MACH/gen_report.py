#!/usr/bin/env python3
"""Generate the m34859 report figures + /tmp/report.json (zero hand-copy).

Reads only:
  benchmarks/DG-EULER-2D-DOUBLE-MACH/{results.json,verdict.json,case.json}
  validation/dmr/triple_point/p1_256x64_t020/{summary.json,density npz}
  validation/dmr/triple_point/ladder_t020/summary.json
and writes:
  /tmp/dmr_r2_fig1.png  density field + measured/theory triple points
  /tmp/dmr_r2_fig2.png  convergence: distance_cells vs grid + tolerance
  /tmp/report.json      report payload for POST /tensor/reports
"""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/root/tp-agent/work/m34859")
BENCH = ROOT / "benchmarks" / "DG-EULER-2D-DOUBLE-MACH"
TGT = ROOT / "validation" / "dmr" / "triple_point" / "p1_256x64_t020"
LAD = ROOT / "validation" / "dmr" / "triple_point" / "ladder_t020"

res = json.loads((BENCH / "results.json").read_text())
ver = json.loads((BENCH / "verdict.json").read_text())
case = json.loads((BENCH / "case.json").read_text())
tgt_sum = json.loads((TGT / "summary.json").read_text())
tc = tgt_sum["cases"][0]
tp = tc["triple_point"]
theory = res["theory"]
tol_cells = res["tolerance"]["tolerance_cells"]

# ---------------- figure 1: density field + triple points ----------------
z = np.load(TGT / "density_p1_256x64_t0.200.npz")
rho, xc, yc = z["density"], np.asarray(z["x"], float).ravel(), np.asarray(z["y"], float).ravel()
fig, ax = plt.subplots(figsize=(9.5, 3.6))
ax.pcolormesh(xc, yc, rho.T, cmap="viridis", shading="auto")
ax.plot([tp["x"]], [tp["y"]], "r*", ms=14,
        label=f"measured T=({tp['x']:.3f},{tp['y']:.3f})")
ax.plot([theory["x_T"]], [theory["y_T"]], "o", mfc="none", mec="w", ms=10,
        mew=1.6, label=f"theory b1=({theory['x_T']:.3f},{theory['y_T']:.3f})")
# incident front line at t=0.2: x = 1/6 + 8.660*t + y/sqrt(3)
yy = np.linspace(0, 1, 50)
ax.plot(1 / 6 + 10 * math.sin(math.radians(60)) * 0.2 + yy / math.sqrt(3), yy,
        "w--", lw=0.8, alpha=0.7, label="incident front (analytic)")
ax.set_xlim(0.5, 4.0); ax.set_ylim(0, 1)
ax.set_xlabel("x"); ax.set_ylabel("y")
ax.set_title("dMR M=10, 60 deg, P1 256x64, t=0.2 (TVB M=100, wall BC)")
ax.legend(fontsize=7, loc="lower left")
fig.tight_layout()
fig.savefig("/tmp/dmr_r2_fig1.png", dpi=150)
plt.close(fig)

# ---------------- figure 2: convergence ----------------
lad = json.loads((LAD / "summary.json").read_text()) if (LAD / "summary.json").exists() else None
rows = []
for r in res["convergence_ladder"]:
    if "distance_cells" in r:
        rows.append(r)
rows.sort(key=lambda r: r["grid"][0])
fig, ax = plt.subplots(figsize=(6.4, 4.2))
xs = [r["grid"][0] for r in rows]
ys = [r["distance_cells"] for r in rows]
ax.plot(xs, ys, "o-", color="tab:blue", label="triple-point error [cells]")
ax.axhline(tol_cells, ls="--", color="tab:red",
           label=f"tolerance = {tol_cells:.2f} cells (5% of trajectory)")
for r in rows:
    ax.annotate(f"{r['grid'][0]}x{r['grid'][1]}\n{r['distance_cells']:.2f}",
                (r["grid"][0], r["distance_cells"]),
                textcoords="offset points", xytext=(0, 9),
                ha="center", fontsize=7)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("grid nx (ny = nx/4)"); ax.set_ylabel("distance to theory [cells]")
ax.set_title("triple-point position error vs resolution (t=0.2)")
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig("/tmp/dmr_r2_fig2.png", dpi=150)
plt.close(fig)

# ---------------- report payload ----------------
def b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode()

got = res["got"]
re = res["rel_error"]
v = ver["verdict"]
dist_cells = re["position_cells"]
chi_err = re["chi_deg"]
rho2_err = re["rho2"]

pos_ok = "PASS" if dist_cells is not None and dist_cells <= tol_cells else "FAIL"
chi_ok = "PASS" if chi_err is not None and chi_err <= 0.5 else "FAIL"
rho2_ok = "PASS" if rho2_err is not None and rho2_err <= 0.03 else "FAIL"

ladder_tbl = "\n".join(
    f"| {r['grid'][0]}x{r['grid'][1]} | {r.get('steps','—')} | "
    f"{r.get('x_T','—'):.4f} | {r.get('y_T','—'):.4f} | "
    f"{r['distance_cells']:.3f} |"
    if "distance_cells" in r else
    f"| {r['grid'][0]}x{r['grid'][1]} | {r.get('steps','—')} | — | — | not resolved |"
    for r in sorted(res["convergence_ladder"], key=lambda r: r["grid"][0]))

md = f"""# DG-EULER-2D-DOUBLE-MACH round 2 — triple point vs three-shock theory

**Verdict: {v}** — target grid 256x64 P1, t=0.2: triple-point position error
{dist_cells if dist_cells is not None else 'N/A'} cells vs tolerance {tol_cells:.2f} cells ({pos_ok}).

## 1. Case

2D compressible Euler (gamma=1.4), Woodward-Colella / CKS1998 double Mach
reflection: a Mach-10 planar shock at 60 deg to the wall reflects off the wall
at the hinge (x=1/6, y=0), forming a triple point, Mach stem and slip line.
The triple-point trajectory is compared against the pseudo-steady three-shock
(von Neumann 1943) theory (Ben-Dor, *Shock Wave Reflection Phenomena*).

| param | value |
|---|---|
| domain | [0,4]x[0,1] |
| grid | 256x64 (target), P1 |
| CFL | 0.2 |
| limiter | TVB (M=100) |
| final time | 0.2 |
| steps | {tc.get('steps')} |
| wall time | {tc.get('wall_seconds',0):.0f} s (cluster) |
| BC | slip wall at y=0 (m33733 fix), outflow elsewhere |

## 2. Method

- Solver: `tensordg.euler_dg_2d` (matrix-free DG, HLLC, TVB limiter), wall BC
  via slip-wall ghost state (fix relayed from m33733).
- Reference: `benchmarks/dmr_three_shock.py` — 2x2 Newton solve of the
  pseudo-steady three-shock system; cross-checked by an independent Galilean
  formulation (chi agreement {theory['galilean_chi_agreement_deg']:.1e} deg) and
  Rankine-Hugoniot flux residuals (worst {theory['rh_worst']:.1e}).
- Measurement: density-level front tracing + kink detection
  (`TS.measure_triple_point`); rho2 plateau = median density in the state-2 box
  [0.5,1.5]x[0.5,0.9].
- Tolerance (spec): position error <= 5% of the trajectory length, in cells:
  {tol_cells:.2f} cells at 256x64.

## 3. Results (all numbers from results.json, zero hand-copy)

| quantity | ref (theory b1) | got (256x64) | rel error | tol | check |
|---|---|---|---|---|---|
| chi [deg] | {theory['chi_deg']:.6f} | {got.get('chi_deg','N/A')} | {chi_err if chi_err is not None else 'N/A'} | 0.5 deg | {chi_ok} |
| x_T | {theory['x_T']:.7f} | {got.get('x_T','N/A')} | — | — | — |
| y_T | {theory['y_T']:.7f} | {got.get('y_T','N/A')} | — | — | — |
| position error [cells] | 0 | {dist_cells if dist_cells is not None else 'N/A'} | — | {tol_cells:.2f} | {pos_ok} |
| rho2 plateau | 8.0 | {got.get('rho2_plateau','N/A')} | {rho2_err if rho2_err is not None else 'N/A'} | 3% | {rho2_ok} |

Convergence ladder (t=0.2):

| grid | steps | x_T | y_T | error [cells] |
|---|---|---|---|---|
{ladder_tbl}

## 4. Figures

1. Density field at t=0.2 with measured (red star) vs theory (white circle)
   triple point and the analytic incident front.
2. Triple-point position error vs resolution; dashed line = 5% tolerance.

## 5. Caveats

- Pseudo-steady theory assumes a straight trajectory; the true trajectory
  curves slightly (transient after the hinge), so part of the residual is
  theory error, not solver error.
- P1 + TVB: the triple point is a point feature; detection quantisation is
  ~1 cell.
- Round-1 verdict (m33691) claimed PASS with all-N/A measurements; this round
  replaces it with measured numbers (honest re-verification).

## 6. Error judgement (explicit)

- position error {dist_cells if dist_cells is not None else 'N/A'} cells vs
  tolerance {tol_cells:.2f} cells -> **{pos_ok}** (spec tolerance 5%; the
  <3% question: {'yes, <3% of trajectory length' if dist_cells is not None and dist_cells <= 0.03*res['tolerance']['trajectory_length_x_units']/math.hypot(4/256,1/64) else 'no, exceeds 3% of trajectory length'}).
- chi error {chi_err if chi_err is not None else 'N/A'} deg -> **{chi_ok}** (<0.5 deg).
- rho2 plateau rel error {rho2_err if rho2_err is not None else 'N/A'} -> **{rho2_ok}** (<3%).
"""

payload = {
    "title": f"DG-EULER-2D-DOUBLE-MACH r2: triple point vs three-shock theory — {v}",
    "summary": (f"{v}: 256x64 P1 t=0.2 triple-point position error "
                f"{dist_cells if dist_cells is not None else 'N/A'} cells vs "
                f"tolerance {tol_cells:.2f} cells; chi error "
                f"{chi_err if chi_err is not None else 'N/A'} deg; rho2 plateau "
                f"rel error {rho2_err if rho2_err is not None else 'N/A'}."),
    "scenario_key": "BENCH-DG-EULER-2D-DOUBLE-MACH",
    "mission_id": 34859,
    "tags": ["TensorDG", "benchmark", "double-mach-reflection", "three-shock-theory", "round2"],
    "markdown": md,
    "figures": [
        {"name": "dmr_r2_density_t020",
         "caption": "Density at t=0.2 (256x64 P1): measured triple point (red star) vs three-shock theory (white circle); dashed = analytic incident front.",
         "png_base64": b64(Path("/tmp/dmr_r2_fig1.png"))},
        {"name": "dmr_r2_convergence",
         "caption": "Triple-point position error vs resolution; dashed = 5% trajectory-length tolerance.",
         "png_base64": b64(Path("/tmp/dmr_r2_fig2.png"))},
    ],
}
Path("/tmp/report.json").write_text(json.dumps(payload))
print("report payload written:", len(json.dumps(payload)), "bytes")
print("verdict:", v, "| dist_cells:", dist_cells, "| tol_cells:", round(tol_cells, 3))
