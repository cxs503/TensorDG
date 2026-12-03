"""Log in and publish the m29669 report to the Tensor platform API."""
from __future__ import annotations

import json
import os
import urllib.request

BASE = os.environ["TENSOR_API_BASE"]
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]


def api(method, path, payload=None, token=None):
    req = urllib.request.Request(BASE + path, method=method)
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", "Bearer " + token)
    data = json.dumps(payload).encode() if payload is not None else None
    with urllib.request.urlopen(req, data=data, timeout=120) as r:
        return r.status, json.loads(r.read() or b"{}")


def main() -> None:
    c, d = api("POST", "/auth/login", {"username": USER, "password": PASS})
    if c != 200:
        raise SystemExit(f"login failed: {c} {d}")
    tok = d["access_token"]
    payload = json.load(open("/tmp/report_m29669.json"))
    c2, d2 = api("POST", "/tensor/reports", payload, tok)
    print("publish status:", c2)
    print("report id:", d2.get("id") or d2.get("data", {}).get("id"))
    print(json.dumps(d2, ensure_ascii=False)[:400])


if __name__ == "__main__":
    main()
