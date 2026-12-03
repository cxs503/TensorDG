#!/usr/bin/env python3
import json
import os
import subprocess

api_base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8000")
user = os.environ.get("TENSOR_AGENT_USER", "agent")
passwd = os.environ.get("TENSOR_AGENT_PASS", "agent")

# Login
login_data = json.dumps({"username": user, "password": passwd})
res = subprocess.run(["curl", "-s", "-X", "POST", f"{api_base}/tensor/login", "-H", "Content-Type: application/json", "-d", login_data], capture_output=True, text=True)
token = json.loads(res.stdout)["token"]

# Submit report
with open("report.json") as f:
    report = json.load(f)
report["mission_id"] = 29942

res = subprocess.run(["curl", "-s", "-X", "POST", f"{api_base}/tensor/reports", "-H", f"Authorization: Bearer {token}", "-H", "Content-Type: application/json", "-d", json.dumps(report)], capture_output=True, text=True)
print(res.stdout)
