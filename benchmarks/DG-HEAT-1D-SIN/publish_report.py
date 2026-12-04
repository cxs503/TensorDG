#!/usr/bin/env python3
"""Publish the m29961 audit report to the platform."""
import json
import os
import urllib.request

API = os.environ["TENSOR_API_BASE"]
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]


def post(path, payload, token=None):
    req = urllib.request.Request(API + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    if token:
        req.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


# login
status, body = post("/auth/login", {"username": USER, "password": PASS})
print("login:", status)
tok = json.loads(body).get("access_token", "") if status == 200 else ""
print("token_len:", len(tok))

with open("/tmp/report.json") as f:
    report = json.load(f)

status, body = post("/tensor/reports", report, tok)
print("reportPOST:", status)
print("resp:", body[:400])
