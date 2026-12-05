#!/usr/bin/env python3
"""Post the m30246 independent-review report (DG-STOKES-FIRST-PLATE, PASS)."""
import base64
import json
import os
import requests

api_base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
user = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
passwd = os.environ.get("TENSOR_AGENT_PASS", "EcoTest!2026pass")

resp = requests.post(f"{api_base}/auth/login", json={"username": user, "password": passwd})
token = resp.json()["access_token"]

markdown = open("docs/reports/m30246-dg-stokes-first-plate-audit.md").read()

fig_dir = "benchmarks/DG-STOKES-FIRST-PLATE"
figures = []
for name, caption in [
    ("profile.png", "Stokes 相似剖面 u/U vs erfc(eta)：DG 节点（标记）与解析解（黑线）在 5 个网格配置上重合（独立重跑复现）"),
    ("wall_shear_convergence.png", "非定常壁面剪应力相对误差 vs 层高内格数：P1 ny=32 -0.27%、P2 ny=8 +2.24%，全部 < 3% 门；粗网格 P1 ny=8 在分辨率地板如实报告"),
    ("momentum_budget.png", "x 动量收支（壁面闭包无关）相对误差：ny=32 -0.02%，全部在 ±3% 门内"),
]:
    p = os.path.join(fig_dir, name)
    if os.path.exists(p):
        figures.append({
            "name": name,
            "caption": caption,
            "png_base64": base64.b64encode(open(p, "rb").read()).decode(),
        })

report = {
    "title": "TensorDG 基准独立复核 R1 PASS：DG-STOKES-FIRST-PLATE（Stokes 第一问题）重跑逐位复现、参考独立核验、无造假",
    "summary": "独立复核 m30230（PASS）：重跑 repro_cmd（cj7651/n330，rc=0）逐位复现全部 7 个 got 值（物理量 bit-exact）；三个参考值独立闭式复算与规格全等（tau_w=0.01128379167, u=0.00314598414, 动量=0.00112837917）；git diff origin/main...HEAD 仅新增 9 文件、零改动求解器/容差/参考值 → 无造假 → PASS。",
    "scenario_key": "tensorDG_stokes_first_plate_benchmark_audit",
    "mission_id": "30246",
    "tags": ["TensorDG", "benchmark", "stokes_first", "wall_shear", "independent_review", "PASS"],
    "markdown": markdown,
    "figures": figures,
}

resp = requests.post(f"{api_base}/tensor/reports", json=report,
                     headers={"Authorization": f"Bearer {token}"})
print(f"Status: {resp.status_code}")
print(f"Text: {resp.text[:500]}")
