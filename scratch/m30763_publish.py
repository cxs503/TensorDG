#!/usr/bin/env python3
"""Login and publish the m30763 report."""
import json
import os
import urllib.request

API = os.environ["TENSOR_API_BASE"]
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]

# Login
req = urllib.request.Request(
    f"{API}/auth/login",
    data=json.dumps({"username": USER, "password": PASS}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req) as resp:
    token = json.load(resp).get("access_token", "")
print(f"token_len={len(token)}")

# Publish report
report = json.load(open("/tmp/report_m30763.json"))
req = urllib.request.Request(
    f"{API}/tensor/reports",
    data=json.dumps(report).encode(),
    headers={
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    },
    method="POST",
)
with urllib.request.urlopen(req) as resp:
    d = json.load(resp)
print("report_id:", d.get("id", d.get("report_id", "unknown")))
print("status:", d.get("status", d.get("message", "ok")))
