import os
import requests
import json

api_base = os.environ.get('TENSOR_API_BASE', 'http://127.0.0.1:8010/api/v1')
user = os.environ.get('TENSOR_AGENT_USER')
passw = os.environ.get('TENSOR_AGENT_PASS')

url = f"{api_base}/auth/login"
resp = requests.post(url, json={"username": user, "password": passw})
if resp.status_code == 200:
    token = resp.json()['access_token']
    print(token)
else:
    print(f"Error: {resp.status_code} {resp.text}")
