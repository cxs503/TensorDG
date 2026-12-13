import json, os, urllib.request

base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
token = open("/tmp/token.txt").read().strip()

def get(path):
    rq = urllib.request.Request(base + path, headers={"Authorization": "Bearer " + token})
    try:
        with urllib.request.urlopen(rq, timeout=20) as r:
            return r.status, r.read().decode()
    except Exception as e:
        return "ERR", str(e)[:200]

# probe candidate route names
cands = [
    "/tensor/knowledge-base?keywords=TensorDG",
    "/tensor/knowledge_base/search?keywords=TensorDG",
    "/tensor/knowledge?keywords=TensorDG",
    "/tensor/negative-knowledge-ledger?keywords=TensorDG",
    "/tensor/negative_ledger?keywords=TensorDG",
    "/tensor/oss-solutions?keywords=TensorDG",
    "/tensor/oss/solutions?keywords=TensorDG",
    "/tensor/ledger?keywords=TensorDG",
    "/tensor/ledgers?keywords=TensorDG",
    "/tensor/feature_ledger?keywords=TensorDG",
]
for ep in cands:
    status, body = get(ep)
    print(ep, "->", status, body[:120].replace("\n", " "))
