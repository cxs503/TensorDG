#!/usr/bin/env python3
"""Publish the m30506 DG-NS-MMS-2D-EOC benchmark report."""
import json
import os
from pathlib import Path

import requests

api_base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
user = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
passwd = os.environ.get("TENSOR_AGENT_PASS", "EcoTest!2026pass")

resp = requests.post(f"{api_base}/auth/login", json={"username": user, "password": passwd})
resp.raise_for_status()
token = resp.json()["access_token"]

REPO = Path(__file__).resolve().parent
report = json.loads((REPO / "report_m30506.json").read_text())

r = requests.post(
    f"{api_base}/tensor/reports",
    headers={"Authorization": f"Bearer {token}"},
    json=report,
)
print(f"status: {r.status_code}")
print(r.text[:500])
