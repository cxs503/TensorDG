#!/usr/bin/env python3
"""Login + POST report for mission 31356. Usage: python3 post_report_m31356.py /tmp/report_m31356.json"""
import json
import os
import sys
import urllib.request

base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
user = os.environ.get("TENSOR_AGENT_USER", "")
pwd = os.environ.get("TENSOR_AGENT_PASS", "")

req = urllib.request.Request(
    base + "/auth/login",
    data=json.dumps({"username": user, "password": pwd}).encode(),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=60) as r:
    tok = json.load(r)["access_token"]

payload = json.load(open(sys.argv[1]))
req = urllib.request.Request(
    base + "/tensor/reports",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json",
             "Authorization": "Bearer " + tok},
    method="POST",
)
with urllib.request.urlopen(req, timeout=180) as r:
    print(r.status, r.read().decode()[:600])
