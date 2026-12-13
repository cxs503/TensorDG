#!/usr/bin/env python3
"""Login + POST the m31939 report (payload built by publish_report.py)."""
import json
import os
import urllib.request

base = os.environ["TENSOR_API_BASE"].rstrip("/")
cred = json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                   "password": os.environ["TENSOR_AGENT_PASS"]})
req = urllib.request.Request(base + "/auth/login", data=cred.encode(),
                             headers={"Content-Type": "application/json"})
token = json.load(urllib.request.urlopen(req, timeout=30))["access_token"]
payload = open("/tmp/report_m31939.json", "rb").read()
req = urllib.request.Request(
    base + "/tensor/reports", data=payload,
    headers={"Authorization": "Bearer " + token,
             "Content-Type": "application/json"})
resp = urllib.request.urlopen(req, timeout=60)
print("HTTP", resp.status)
print(resp.read()[:400].decode())
