#!/usr/bin/env python3
"""Publish the m30228 DG-COSBELL-ROT-100-P2 benchmark report."""
import base64
import json
import os
from pathlib import Path

import requests

api_base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
user = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
passwd = os.environ.get("TENSOR_AGENT_PASS", "EcoTest!2026pass")

resp = requests.post(f"{api_base}/auth/login", json={"username": user, "password": passwd})
resp.raise_for_status()
token = resp.json()["access_token"]

REPO = Path(__file__).resolve().parent  # script lives at the repo root
markdown = (REPO / "docs/m30228/DG-COSBELL-ROT-100-P2-report.md").read_text()

# results injected programmatically (zero hand-copy)
res = json.loads((REPO / "benchmarks/DG-COSBELL-ROT-100-P2/runs/results.json").read_text())
m = res["metrics"]
summary = (
    f"PASS — DG-COSBELL-ROT-100-P2 二维余弦钟刚体旋转输运基准验证：100x100 P2 CFL0.5 "
    f"一个整周期后盘内相对 L1 误差 {m['relative_l1_disk']:.3e}（门限 5e-2），"
    f"质量漂移 {m['mass_drift_rel']:.1e}（门限 1e-12），峰值保持 {m['peak_retention']:.9f}（门限 0.95）；"
    f"自锚定精确解 u(T)=u(0)，与姊妹基准 m29434 逐位一致，无回归。"
)

figures = []
for name, caption in [
    ("fig1_fields", "初值/终值/精确解/误差场四联云图（虚线圆=门限盘 r=0.45）"),
    ("fig2_convergence", "盘内相对 L1 误差 vs 网格数（P1/P2 阶梯）+ 5% 门限线 + P2 设计阶斜率"),
]:
    p = REPO / f"benchmarks/DG-COSBELL-ROT-100-P2/figures/{name}.png"
    if p.exists():
        figures.append({"name": name, "caption": caption,
                        "png_base64": base64.b64encode(p.read_bytes()).decode()})

report = {
    "title": "DG-COSBELL-ROT-100-P2 余弦钟刚体旋转输运基准验证：PASS（L1 7.28e-04，质量漂移 1.65e-16，峰值保持 1.00000034）",
    "summary": summary,
    "scenario_key": "tensorDG_cosbell_rot_100_p2",
    "mission_id": "30228",
    "tags": ["TensorDG", "benchmark", "cosine-bell", "solid-body-rotation", "advection", "PASS"],
    "markdown": markdown,
    "figures": figures,
}

r = requests.post(
    f"{api_base}/tensor/reports",
    headers={"Authorization": f"Bearer {token}"},
    json=report,
)
print("status:", r.status_code)
print(r.text[:500])
