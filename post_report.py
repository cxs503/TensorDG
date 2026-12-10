import os
import requests
import json

api_base = os.environ.get('TENSOR_API_BASE', 'http://127.0.0.1:8010/api/v1')
user = os.environ.get('TENSOR_AGENT_USER')
passw = os.environ.get('TENSOR_AGENT_PASS')

# Login
url = f"{api_base}/auth/login"
resp = requests.post(url, json={"username": user, "password": passw})
if resp.status_code != 200:
    print(f"Login failed: {resp.status_code} {resp.text}")
    exit(1)

token = resp.json()['access_token']

# Post report
with open("report.json", "r") as f:
    report = json.load(f)

url = f"{api_base}/tensor/reports"
headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
resp = requests.post(url, json=report, headers=headers)
print(f"Post report: {resp.status_code} {resp.text[:200]}")
