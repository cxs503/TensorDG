import json
import urllib.request
import urllib.error

# Get token
login_data = json.dumps({
    "username": "eco_admin",
    "password": "EcoTest!2026pass"
}).encode('utf-8')

req = urllib.request.Request(
    'http://127.0.0.1:8010/api/v1/auth/login',
    data=login_data,
    headers={'Content-Type': 'application/json'}
)

try:
    with urllib.request.urlopen(req) as response:
        login_result = json.loads(response.read().decode('utf-8'))
        print(f"Login result: {login_result}")
        token = login_result.get('token')
        print(f"Token: {token}")
except Exception as e:
    print(f"Error: {e}")
