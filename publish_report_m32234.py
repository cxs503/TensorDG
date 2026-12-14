#!/usr/bin/env python3
"""Publish the m32234 independent-review report to the TensorPlatform report API."""
import json, os, base64, urllib.request, urllib.error

BASE = os.environ["TENSOR_API_BASE"].rstrip("/")   # e.g. http://127.0.0.1:8010/api/v1
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]

# ---- login --------------------------------------------------------------- #
login = json.dumps({"username": USER, "password": PASS}).encode()
req = urllib.request.Request(f"{BASE}/auth/login", data=login,
                             headers={"Content-Type": "application/json"},
                             method="POST")
with urllib.request.urlopen(req, timeout=30) as r:
    body = json.loads(r.read().decode())
    token = body.get("access_token") or body.get("token")
print("login ok, token len", len(token or ""))

# ---- figures (embed existing benchmark PNGs) ----------------------------- #
def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

figs = [
    {"name": "field_comparison.png",
     "caption": "DG P2 numerical vs exact solution vs |u_h - u_exact| at t=0.25 "
                "(16x16, nu=0.02, a=(1.0,0.5)); max abs error 4.0e-4",
     "png_base64": b64("benchmarks/DG-AD-DIFF-2D-FOURIER/field_comparison.png")},
    {"name": "decay_convergence.png",
     "caption": "Decay-rate relative error vs mesh (h-convergence, P2): "
                "8x8 -> 3.6e-3, 16x16 -> 7.5e-4, both below 2e-2 tolerance",
     "png_base64": b64("benchmarks/DG-AD-DIFF-2D-FOURIER/decay_convergence.png")},
]

# ---- markdown report (six elements) -------------------------------------- #
md = """# Independent Review R1 — DG-AD-DIFF-2D-FOURIER (m32234)

**Headline: PASS** — the m32227 PASS report is confirmed by independent re-run
(bit-identical), independent reference re-derivation, and tamper audit.

## 1. Case & reference provenance
2D periodic advection–diffusion of a single Fourier mode
`u_t + a·grad(u) = ν lap(u)`, `u0 = sin(2πx) sin(2πy)`, `a=(1.0,0.5)`, `ν=0.02`,
`[0,1]^2` periodic, SIPG penalty `σ=P(p+1)^2=18`, RK4, 16×16 P2, t=0.25, cfl=0.4.
Exact solution `u = exp(-ν(kx²+ky²)t) sin(kx(x-a_x t)) sin(ky(y-a_y t))` with
`kx=ky=2π`. Reference (analytical, closed-form):
- decay rate `ν(kx²+ky²) = 0.02·8π² = 1.5791367041742974` (case.json entered 1.579137, diff 3.0e-7)
- amplitude `exp(-decay·0.25) = 0.6738254512314336` (case.json entered 0.673825, diff 4.5e-7)
Independent in-repo corroboration: `tests/test_advection_diffusion_2d.py` uses the
identical formula (`decay = ν·2·(2π)²`, `expected = 0.5·exp(-decay·t)`);
`docs/advection_diffusion_2d_verification.md` documents the Fourier-decay case.

## 2. Method
Independent reviewer m32234: (1) merged `agent/m32227` (fast-forward, shared
object store); (2) re-ran the repro — main case via
`run_advection_diffusion_decay(16,2,0.02,(1.0,0.5),0.25,0.4)` + `--quick`
sensitivity; (3) independently computed the L2 norm by quadrature
(`||u_h||_L2 = sqrt(0.25·hx·hy·Σ w²·u²)`) and the measured decay rate
`-ln(||u_h||_L2/0.5)/t` — the same diagnostic as the in-repo test; (4) re-derived
the analytical refs in closed form (no library); (5) audited
`git diff origin/main..HEAD` for tampering; (6) ran the test suite.

## 3. Results (numbers, zero hand-copy)
| quantity | ref (analytical) | got (independent re-run) | rel err | ≤2e-2 |
|---|---|---|---|---|
| decay rate (1/s) | 1.5791367041742974 | 1.5803172151467026 | 7.48e-4 | ✅ |
| amplitude @t=0.25 | 0.6738254512314336 | 0.6736266159891088 | 2.95e-4 | ✅ |
| relative L2 | — | 5.05e-4 | — | ✅ |
| dt / steps | — | 3.02e-4 / 829 | — | — |
Independent re-run is **bit-identical** to m32227's reported `got` (only
`elapsed_s` wall-clock differs). Sensitivity (matches original): h-convergence
8×8→3.6e-3, 16×16→7.5e-4 (monotone); p-convergence P1→1.05e-2, P2→7.5e-4,
P3→2.7e-6 (monotone).

## 4. Figures
`field_comparison.png`: DG P2 numerical vs exact vs |u_h−u_exact| (max 4.0e-4).
`decay_convergence.png`: decay-rate error vs mesh, both points below 2e-2.

## 5. Caveats / limitations
- `mass_drift` metric = 4.82 is an **artifact** of the zero-mean field
  (denominator `max(|mass0|,1e-30)=1e-30`); absolute drift = 9.5e-18
  (machine-precision conservation) — not a failure.
- The driver's `amplitude_numerical` field is the mass total (~0 by symmetry),
  not the L2-norm amplitude; the benchmark correctly uses the L2-norm
  diagnostic (same as the in-repo test).
- 32×32 mesh point not re-run locally (exceeds 120 s budget); not needed for
  the verdict — 8/16 h-convergence + P1/P2/P3 p-convergence already establish
  monotone convergence.

## 6. Error judgement
Key quantities vs reference, explicitly: **decay-rate rel err 7.48e-4 < 3%** ✅;
**amplitude rel err 2.95e-4 < 3%** ✅; both also < the 2e-2 benchmark tolerance.
No reference was modified, no tolerance relaxed, no test adjusted to pass.
"""

report = {
    "title": "Independent Review R1: DG-AD-DIFF-2D-FOURIER — PASS confirmed (m32234)",
    "summary": "Independent re-run of m32227's DG-AD-DIFF-2D-FOURIER benchmark: "
               "bit-identical got (decay 1.5803172 vs 1.5791367, rel 7.48e-4; "
               "amp 0.6736266 vs 0.6738255, rel 2.95e-4), refs re-derived "
               "closed-form + in-repo test/docs, tamper audit clean, "
               "tests 15/15 pass. Verdict PASS.",
    "scenario_key": "benchmark-independent-review",
    "mission_id": 32234,
    "tags": ["TensorDG", "DG-AD-DIFF-2D-FOURIER", "independent-review", "PASS", "benchmark"],
    "markdown": md,
    "figures": figs,
}

with open("/tmp/report_m32234.json", "w") as f:
    json.dump(report, f)
print("report payload written, size", len(json.dumps(report)))

# ---- post ---------------------------------------------------------------- #
req = urllib.request.Request(
    f"{BASE}/tensor/reports",
    data=json.dumps(report).encode(),
    headers={"Content-Type": "application/json",
             "Authorization": f"Bearer {token}"},
    method="POST",
)
try:
    with urllib.request.urlopen(req, timeout=120) as r:
        print("POST status", r.status)
        print("response", r.read().decode()[:300])
except urllib.error.HTTPError as e:
    print("HTTPError", e.code, e.read().decode()[:500])
