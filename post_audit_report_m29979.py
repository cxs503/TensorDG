#!/usr/bin/env python3
"""Post the m29979 audit report to the TensorPlatform report API."""
import base64
import json
import os
import sys
from pathlib import Path

import requests

api_base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
user = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
passwd = os.environ.get("TENSOR_AGENT_PASS", "EcoTest!2026pass")

# login
resp = requests.post(f"{api_base}/auth/login", json={"username": user, "password": passwd})
print("login status:", resp.status_code)
if resp.status_code != 200:
    print("login body:", resp.text[:300])
    sys.exit(1)
token = resp.json().get("access_token") or resp.json().get("token")
print("token ok:", bool(token))

HERE = Path("benchmarks/DG-ADVECTION-DIFFUSION-1D")
markdown = (HERE / "audit_report.md").read_text()

figures = []
for name, caption in (
    ("fig_audit_convergence", "Independent re-verification: h-convergence of the L2 error vs the exact exponential layer (all Pe, all p); dashed = design-order slope p+1"),
    ("fig_audit_profiles", "DG P2 solution vs the exact exponential layer at Pe=10 and Pe=100 (layer resolution)"),
    ("fig_audit_flux", "Face-flux consistency: max |a u - D u' - J| converges to 0 with h (Pe=10, p=2)"),
):
    p = HERE / f"{name}.png"
    if p.exists():
        figures.append({
            "name": name,
            "caption": caption,
            "png_base64": base64.b64encode(p.read_bytes()).decode(),
        })

report = {
    "title": "Independent re-verification of DG-ADVECTION-DIFFUSION-1D (m29971): verdict PASS confirmed",
    "summary": (
        "Independent re-verification (m29979) of the m29971 PASS verdict for the steady 1-D "
        "advection-diffusion exponential layer (TensorDG): rerun bit-for-bit, references "
        "re-derived from first principles, L2/EOC/flux recomputed independently (2.5e-15 "
        "agreement), no tampering. All three pass the 3% gate (L2 2.632e-3, EOC 2.9980, "
        "flux 4.901e-4). Verdict: PASS."
    ),
    "scenario_key": "benchmark_independent_review",
    "mission_id": "29979",
    "tags": ["TensorDG", "advection-diffusion", "benchmark", "independent-review", "DG-ADVECTION-DIFFUSION-1D"],
    "markdown": markdown,
    "figures": figures,
}

r = requests.post(
    f"{api_base}/tensor/reports",
    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    json=report,
)
print("report status:", r.status_code)
print("report body:", r.text[:400])
