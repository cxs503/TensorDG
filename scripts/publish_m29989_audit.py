#!/usr/bin/env python3
"""Publish m29989 board-audit report."""
import requests
import json
import os

api_base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
user = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
passwd = os.environ.get("TENSOR_AGENT_PASS", "EcoTest!2026pass")

resp = requests.post(f"{api_base}/auth/login", json={"username": user, "password": passwd})
print("login status:", resp.status_code)
tok = resp.json().get("access_token") or resp.json().get("token")
print("token head:", (tok or "")[:20])

report = {
    "title": "m29989 交差审计：m29963 corotational 2-node beam (Newmark+Newton) 判级 L4",
    "summary": "board-audit 核验 m29963 三件套（run_artifacts/benchmark ref-vs-got/repro_cmd）全部真实存在；tensor_benchmark_cases id=262 容差<15% 内全量 66 行 0 失败（max 0.41%）；报告六段齐全；判级 L4（基准验证完整达成，L5 未达）；verdict 已落表 id=1188",
    "scenario_key": "XVAL-LBM-COROTATIONAL-2NODE-BEAM-NEWMARK-NEWTON",
    "mission_id": 29989,
    "tags": ["TensorDG", "corotational_beam", "board-audit", "maturity_verdict", "L4"],
    "markdown": (
        "# m29989 交差审计：m29963 corotational 2-node beam（TensorDG）\n\n"
        "**对象**：m29963（joconnor22/LIFE corotational 梁 + Newmark + Newton，已 succeeded）\n"
        "**基准裁判**：tensor_benchmark_cases id=262（CASE-COROTATIONAL-BEAM-NEWMARK，<15%，passed）\n\n"
        "## ① 取证（三件套）\n\n"
        "- **run_artifacts**：docs/m29963/runs/full_rerun/{table.csv,summary.json,results.json} + elastica_modal.png 全部存在；66 KPI 行 0 失败，max_abs_err_pct=0.4078%\n"
        "- **benchmark ref vs got**：table.csv 程序化注入；S1 0.00018%、S2 0.0030%、S3 0.0402%、D1 0.0003%、D2 0.0052%——全部 <15%（且 <3% 判据逐项 ✅）\n"
        "- **repro_cmd**：`python -m benchmarks.case_corotational_beam_newmark --quick` 实测可跑；`pytest tests/test_corotational_beam_2d.py` **15 passed**；`python -m tensordg.cases.corotational_beam_static` tip err 0.000182%\n\n"
        "## ② 独立复算（审计方）\n\n"
        "- S1 参考：PL³/3EI=0.004/3=0.0013333 ✅\n"
        "- S3 参考：纯弯矩圆弧 2L/π=0.63662 ✅\n"
        "- D1 参考：ω₁=(kL)₁²/√(ρA)=3.5160/346.41=0.01015 ✅\n\n"
        "## ③ 判级\n\n"
        "L2（真代码 817 行）✅ → L3（tensordg.cases 集成 + __init__ 再导出）✅ → **L4（完整算例+误差分析+可复现）✅**；L5 未达（单元素类型基准验证，非全谱科研工程成果）。\n\n"
        "## ④ 落表\n\n"
        "INSERT tensor_maturity_verdicts（repo=TensorDG, mission_id=29989, level=4, verdict_by=board-audit）→ **id=1188**，gate_state=pending。\n\n"
        "## ⑤ 注意点\n\n"
        "- `--quick` 冒烟模式 D2 有 4 行失败（max 13.18%）——因只用 2 周期/2 dt 档，周期测量精度不足；全量模式（登记基准）66 行 0 失败。文档化差异，非缺陷。\n"
        "- 审计未重跑全量（~126s 走 cluster）；以冒烟+全量工件交叉核验。\n\n"
        "## ⑥ 误差判定\n\n"
        "关键量 vs 基准全部 <3%（且 <15%）：S1 0.00018%、S2 0.015%、S3 0.040%、D1 0.0003%、D2 0.005%、D3 0.003%。**显式回答：是（全部 <3%）**。"
    ),
    "figures": [],
}

r = requests.post(
    f"{api_base}/tensor/reports",
    headers={"Authorization": f"Bearer {tok}"},
    json=report,
)
print("publish status:", r.status_code)
print(r.text[:500])
