import json

with open('/root/tp-agent/work/m32971/report_m32971.json', 'r') as f:
    report = json.load(f)

with open('/tmp/convergence_b64.txt', 'r') as f:
    b64 = f.read().strip()

report['figures'][0]['png_base64'] = b64

with open('/root/tp-agent/work/m32971/report_m32971.json', 'w') as f:
    json.dump(report, f, indent=2)

print("Report updated")
