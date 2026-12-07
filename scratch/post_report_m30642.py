import json, os, urllib.request

base = os.environ["TENSOR_API_BASE"]
body = json.dumps({
    "username": os.environ["TENSOR_AGENT_USER"],
    "password": os.environ["TENSOR_AGENT_PASS"],
}).encode()
req = urllib.request.Request(base + "/auth/login", data=body,
                             headers={"Content-Type": "application/json"})
tok = json.load(urllib.request.urlopen(req))["access_token"]
print("token_len", len(tok))

rep = open("/tmp/report_m30642.json", "rb").read()
req2 = urllib.request.Request(base + "/tensor/reports", data=rep,
                              headers={"Authorization": "Bearer " + tok,
                                       "Content-Type": "application/json"})
resp = urllib.request.urlopen(req2)
print("status", resp.status)
print(resp.read()[:400].decode())
