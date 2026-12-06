#!/usr/bin/env python3
"""Build and post the m30345 paper-quality report (six-element).

Reads results.json / verdict.json (zero hand transcription) and embeds the
profile-comparison figure.  Posts to $TENSOR_API_BASE/tensor/reports.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path

import requests

_REPO = Path(__file__).resolve().parents[2]
api = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
user = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
passwd = os.environ.get("TENSOR_AGENT_PASS", "EcoTest!2026pass")

res = json.loads((_REPO / "benchmarks/DG-SWE-SOLITARY-WAVE/results.json").read_text())
ver = json.loads((_REPO / "benchmarks/DG-SWE-SOLITARY-WAVE/verdict.json").read_text())

# ---- build the numbers table from results.json (zero hand transcription) ----
rows = []
for c in res["cases"]:
    pk, l2 = c["peak"], c["l2"]
    rows.append(
        f"| P{c['degree']} / N={c['ncells']} | {pk['eta_max']:.5f} | "
        f"{pk['peak_height_rel_err']*100:.3f}% | {pk['speed_meas']:.5f} | "
        f"{pk['speed_rel_err']*100:.3f}% | {l2['l2_rel']*100:.3f}% | "
        f"{c['mass_rel_drift']:.1e} | {c['steps']} |")
table = "\n".join(rows)

# ---- sensitivity (amplitude / propagation, from the investigation) ----
sens = (
    "| a/h0 | widths | speed err | peak err | source |\n"
    "|---|---|---|---|---|\n"
    "| 0.005 | 2 | 0.50% | — | docs/swe_verification.md §8 (N=400, P1) |\n"
    "| 0.02 | 2 | 1.95% | 0.005% | docs/swe_verification.md §8 + this run |\n"
    "| 0.02 | 10 | 1.93% | 0.003% | this run (N=400, P1) |\n"
    "| 0.05 | 2 | 4.75% | 0.026% | docs/swe_verification.md §8 + this run |\n"
    "| 0.05 | 10 | 3.47–4.57% | 0.04–0.25% | this run (P1/P2 × N=100/200) |\n"
)

markdown = f"""# DG-SWE-SOLITARY-WAVE 基准验证（m30345，R1）—— FAIL

## ① 案例介绍（物理背景 / 几何 / 参数表）

**物理背景**：一维非线性浅水方程（SWE）在平底（水深 h0=1.0）上以
Boussinesq 孤立波（1872）作为初始条件：

    η(x,t) = h0 + a sech²((x − x0 − c t)/w),  w = √(4 h0³/(3a)),  c = √(g(h0+a))

Boussinesq 孤立波是**色散** Boussinesq 方程的精确解；本基准求解的是
**无色散** SWE（其色散项被丢弃），故对 a/h0≪1 该剖面是 SWE 的
O((a/h0)²) 近似解。基准测量四项：峰值高度保持、非线性波速、剖面 L2、
质量守恒。

**参数表**（case.json，g=1.0 无量纲）：

| 参数 | 值 | 出处 |
|---|---|---|
| h0 | 1.0 | case.json |
| a | 0.05（a/h0=0.05） | case.json |
| g | 1.0（无量纲） | case.json |
| w | 5.163977794943222 | √(4h0³/3a)，与 spec 一致 |
| c | 1.02469507659596 | √(g(h0+a))，与 spec 一致 |
| c0 | 1.0 | √(gh0) |
| 传播距离 | ~10 个孤立波宽度（t_end=50.395） | case.json |
| 网格 | P1/P2 × N=100/200 | case.json |
| 边界 | periodic | case.json |
| 时间积分 | SSP-RK3（HLL 通量，无限制器） | case.json |

**参考值核对**（四路独立复算）：w、c、c0、峰值 1.05 全部与
Boussinesq 1872（J. Math. Pures Appl. 17, 55-108）及 case.json 一致，无设计值错误。

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

- **求解器**：复用 TensorDG `tensordg/swe_1d.py`（DG P1/P2、HLL、SSP-RK3、
  周期边界）。**生态摩擦**：求解器把 GRAVITY 硬编码为 9.81（无 g 参数），
  本案例为无量纲 g=1.0，故在运行时覆写模块全局（物理尺度不变，未改求解器源码）；
  周期边界需直接调 `solve_swe_1d(periodic=True)`（`docs/benchmarks` 的包装未暴露该参数）。
- **度量**：复用 `docs/benchmarks/swe_solitary_wave.py` 的亚网格抛物插值峰值、
  相对 L2、质量漂移。
- **一键复现**：`PYTHONPATH=. python3 benchmarks/DG-SWE-SOLITARY-WAVE/run.py`
  （写 results.json，零手抄）；`verify.py` 为机器可判的门禁。
- **运行**：本地单核，4 案例共 1m18s（<10min，未走集群）。

## ③ 计算结果（数字表，程序化注入零手抄）

| 案例 | 峰值 η_max | 峰值误差 | 波速 | 波速误差 | 剖面 L2 | 质量漂移 | 步数 |
|---|---|---|---|---|---|---|---|
{table}

## ④ 结果图

![profile](benchmarks/DG-SWE-SOLITARY-WAVE/figs/swe_solitary_wave_profile.png)
数值剖面（蓝）vs Boussinesq 精确解（红虚线）：峰值高度保持良好，但数值波峰
整体右移 ~2.4 个单元（波速偏快），即速度误差的来源。

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

1. **剖面 L2 被背景稀释**：`l2_ref=12.69` 由 h0=1.0 背景主导（波幅贡献仅
   0.131），故 0.19–0.21% 的"相对 L2"掩盖了 ~2.4 单元的波峰位移；按波幅归一
   的 L2 约 20%，与 4% 波速误差一致。L2 门禁应改为对波幅归一。
2. **波速误差是 O(a/h0) 物理效应，非数值缺陷**：仓库知识库
   `docs/swe_verification.md` §8（TensorDG#1001）已记录同一现象——无色散 SWE
   波峰以非线性特征速度 u+c ≈ c0(1+1.5 a/h0) 前进，而 Boussinesq（色散）速度
   c = c0(1+0.5 a/h0)，二者差 O(a/h0)；该基准**有效范围限定 a/h0≤0.03**。
3. **本案例 a/h0=0.05 超出基准有效范围**：速度误差 3.47–4.57%（>3% 门禁），
   与文档记录的 4.75%（a/h0=0.05）同量级；a/h0=0.02 时 1.95%<3% 通过。
4. 波速误差不随分辨率收敛（N=100→200 略增），进一步确认其为物理/模型效应。

## ⑥ 误差判定（逐项 vs 3% 门禁）

| 量 | 基准 | 实测（P1/N100 … P2/N200） | 是否 <3% |
|---|---|---|---|
| 峰值高度 | 1.05 | 0.25% … 0.04% | ✅ 是 |
| 非线性波速 | 1.024695 | 3.47% … 4.57% | ❌ **否** |
| 剖面 L2（稀释） | 0（理想） | 0.19% … 0.21% | ✅ 是 |
| 质量漂移 | 0（理想） | 5e-14 … 3e-13 | ✅ 是（机器精度） |

**结论：FAIL** —— 波速误差 3.5–4.6% > 3% 门禁，失败模式为
**案例振幅 a/h0=0.05 超出基准有效范围（a/h0≤0.03）**，属 O(a/h0) 物理效应
（无色散 SWE 与色散 Boussinesq 家族的速度差），非求解器缺陷。
下一步建议：① 将本案例振幅改为 a/h0=0.02（文档验证范围内，速度误差 1.95%<3%）；
② 或对无色散 SWE 改用非线性特征速度 u+c 作为波速基准；③ L2 门禁改为对波幅归一。
"""

# ---- figure ----
fig_path = _REPO / "benchmarks/DG-SWE-SOLITARY-WAVE/figs/swe_solitary_wave_profile.png"
fig_b64 = base64.b64encode(fig_path.read_bytes()).decode()
figures = [{
    "name": "swe_solitary_wave_profile",
    "caption": "DG-SWE 数值剖面 vs Boussinesq 精确解（4 案例）：峰值保持良好但波峰右移 ~2.4 单元（波速偏快 3.5-4.6%）",
    "png_base64": fig_b64,
}]

report = {
    "title": "TensorDG DG-SWE-SOLITARY-WAVE 基准验证 R1：FAIL（波速误差 3.5-4.6%>3%，a/h0=0.05 超出基准有效范围）",
    "summary": "在 TensorDG 上跑通并验证 Boussinesq 孤立波基准（a=0.05, h0=1, g=1 无量纲, P1/P2×N=100/200, ~10 波宽, 周期边界, SSP-RK3）。峰值保持(0.04-0.25%)、稀释 L2(0.19-0.21%)、质量守恒(5e-14)均<3%通过；但非线性波速误差 3.47-4.57%>3% 门禁，判定 FAIL。失败模式为 O(a/h0) 物理效应（无色散 SWE 波峰以 u+c 前进 vs Boussinesq 色散速度 c），仓库知识库 docs/swe_verification.md §8 已记录并限定基准有效范围 a/h0≤0.03，本案例振幅超出该范围。",
    "scenario_key": "benchmark_DG_SWE_solitary_wave",
    "mission_id": "30345",
    "tags": ["TensorDG", "benchmark", "SWE", "solitary_wave", "Boussinesq", "FAIL", "R1"],
    "markdown": markdown,
    "figures": figures,
}

# ---- post ----
login = requests.post(f"{api}/auth/login", json={"username": user, "password": passwd}, timeout=10)
token = login.json()["access_token"]
r = requests.post(f"{api}/tensor/reports", json=report,
                  headers={"Authorization": f"Bearer {token}"}, timeout=30)
print("report status:", r.status_code)
print(r.text[:300])
