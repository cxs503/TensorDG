#!/usr/bin/env python3
"""Post the m34859 report to the platform API (token from env creds)."""
import json
import os
import urllib.request

base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
req = urllib.request.Request(
    base + "/auth/login",
    data=json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                     "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
    headers={"Content-Type": "application/json"}, method="POST")
token = json.load(urllib.request.urlopen(req))["access_token"]
payload = open("/tmp/report.json", "rb").read()
req = urllib.request.Request(
    base + "/tensor/reports", data=payload,
    headers={"Authorization": "Bearer " + token,
             "Content-Type": "application/json"}, method="POST")
resp = urllib.request.urlopen(req)
print("HTTP", resp.status, resp.read()[:300].decode())
