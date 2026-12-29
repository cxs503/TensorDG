#!/usr/bin/env python3
"""Post report to Tensor API."""
import json
import sys
import urllib.request
import urllib.error

# Get token
sys.path.insert(0, '.')
from get_token import main as get_token_main
token = get_token_main()

# Read report
with open('/tmp/report.json', 'r') as f:
    report = json.load(f)

# Post report
url = 'http://127.0.0.1:8001/tensor/reports'
data = json.dumps(report).encode('utf-8')
req = urllib.request.Request(
    url,
    data=data,
    headers={'Authorization': f'Bearer {token}', 'Content-Type': 'application/json'},
    method='POST'
)

try:
    with urllib.request.urlopen(req, timeout=30) as resp:
        print(f'Status: {resp.status}')
        print(f'Response: {resp.read().decode()[:500]}')
except urllib.error.HTTPError as e:
    print(f'HTTP Error: {e.code}')
    print(f'Response: {e.read().decode()[:500]}')
except Exception as e:
    print(f'Error: {e}')
