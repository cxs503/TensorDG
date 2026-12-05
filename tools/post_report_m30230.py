#!/usr/bin/env python3
"""Post the m30230 benchmark report (Stokes' first problem, PASS)."""
import base64
import json
import os
import requests

api_base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
user = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
passwd = os.environ.get("TENSOR_AGENT_PASS", "EcoTest!2026pass")

# Login
resp = requests.post(f"{api_base}/auth/login", json={"username": user, "password": passwd})
token = resp.json()["access_token"]

# Markdown
markdown = open("docs/reports/m30230-dg-stokes-first-plate.md").read()

# Figures
fig_dir = "benchmarks/DG-STOKES-FIRST-PLATE"
figures = []
for name, caption in [
    ("profile.png", "Stokes 相似剖面 u/U vs erfc(eta)：DG 节点（标记）与解析解（黑线）在 5 个网格配置上重合"),
    ("wall_shear_convergence.png", "非定常壁面剪应力相对误差 vs 层高内格数：P1 收敛到 -0.27%，P2 ny=8 即 +2.24%，全部 < 3% 门"),
    ("momentum_budget.png", "x 动量收支（壁面闭包无关）相对误差：ny=32 为 -0.02%，全部在 ±3% 门内"),
]:
    p = os.path.join(fig_dir, name)
    if os.path.exists(p):
        figures.append({
            "name": name,
            "caption": caption,
            "png_base64": base64.b64encode(open(p, "rb").read()).decode(),
        })

report = {
    "title": "TensorDG 基准验证 PASS：Stokes 第一问题（突然起动平板）非定常壁面剪应力",
    "summary": "Stokes 第一问题（U=0.02, Mach 0.017）在 TensorDG 压缩 NS DG（HLLC+BR1, SSP-RK3）上复现闭式解 u=U erfc(y/2√(νt))、τ_w=μU/√(πνt)。时间推进解壁面剪应力 P1 ny=32 为 -0.27%、P2 ny=8 为 +2.24%，u(η=1) 与动量收支均 < 3% 容差 → PASS。参考值三路程序化复算与机器入表规格一致。",
    "scenario_key": "tensorDG_stokes_first_plate_benchmark",
    "mission_id": "30230",
    "tags": ["TensorDG", "benchmark", "stokes_first", "wall_shear", "PASS"],
    "markdown": markdown,
    "figures": figures,
}

resp = requests.post(f"{api_base}/tensor/reports", json=report,
                     headers={"Authorization": f"Bearer {token}"})
print(f"Status: {resp.status_code}")
print(f"Text: {resp.text[:500]}")
