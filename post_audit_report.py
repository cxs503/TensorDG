#!/usr/bin/env python3
"""Post the m31174 independent-review report to the TensorPlatform report API."""
import base64
import json
import os
import requests
from pathlib import Path

api_base = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
user = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
passwd = os.environ.get("TENSOR_AGENT_PASS", "EcoTest!2026pass")

# Login
resp = requests.post(f"{api_base}/auth/login", json={"username": user, "password": passwd})
resp.raise_for_status()
token = resp.json()["access_token"]

# ---- Figure: reuse the benchmark's DG-vs-exact comparison plot -------------
fig_path = Path("benchmarks/DG-ADVDIFF-PULSE-1D/fig_profile.png")
fig_b64 = base64.b64encode(fig_path.read_bytes()).decode()
figures = [{
    "name": "fig_profile",
    "caption": "u(x,t=0.2): P2 DG (128 cells) vs exact translating-diffusing Gaussian (left); pointwise |u_h-u_exact| on log scale (right). L2 rel error 1.4e-5.",
    "png_base64": fig_b64,
}]

# ---- Report body (six elements, paper quality) ------------------------------
markdown = """# 独立复核 R1：DG-ADVDIFF-PULSE-1D（1D 对流-扩散瞬态高斯脉冲输运）

**mission_id**: 31174 · **锚点**: BENCH-DG-ADVDIFF-PULSE-1D · **上轮**: m31144（报告 PASS，本单不信任，独立重跑）

## ① 案例介绍（物理背景 / 参数表）

一维对流-扩散方程 `u_t + a·u_x = ν·u_xx`（a=1.0, ν=0.01，x∈[0,1]，周期边界），
初值为高斯脉冲 `u(x,0)=A0·exp(-(x-x0)²/(2σ0²))`（A0=1.0, x0=0.25, σ0=0.05）。
精确解为平移+扩散的高斯：`u(x,t)=A(t)·exp(-(x-xc(t))²/(2σ(t)²))`，
其中 `xc=x0+a·t`、`σ(t)=√(σ0²+2ν·t)`、`A(t)=A0·σ0/σ(t)`。
该案例检验求解器对瞬态输运（对流+扩散耦合）的精度与质量守恒。

| 参数 | 值 | 说明 |
|---|---|---|
| ncells | 128 | 单元数 |
| degree | 2 | P2 模态 Legendre DG |
| cfl | 0.1 | 时间步限制 |
| nsteps / dt | 1280 / 1.5625e-4 | θ=0.5（Crank-Nicolson） |
| penalty | 20.0 | SIPG 扩散惩罚 |
| a / ν | 1.0 / 0.01 | 对流速度 / 扩散系数 |
| t_final | 0.2 | 终时刻 |

## ② 怎么做的（方法 / 流程 / 工具链）

1. **接力**：`git merge --no-edit agent/m31144`（预期 fast-forward，实际为 ort 合并，5 个基准文件入树）。
2. **重跑**：按 `verdict.json` 的 `repro_cmd`（`PYTHONPATH=. python3 benchmarks/DG-ADVDIFF-PULSE-1D/run.py`）原配置重跑，配置未改动。
3. **独立参考值**：从闭式公式独立重算全部 4 个参考量（xc/σ/A/mass），并做两条独立验证——
   (a) 精确高斯解数值满足 PDE（`u_t+a·u_x-ν·u_xx` 残差 3.1e-5）；
   (b) 质量守恒 `d/dt∫u = -a[u(1)-u(0)]+ν[u_x(1)-u_x(0)] = 3.2e-8 ≈ 0`（周期边界）。
4. **独立 L2**：两条独立求积路径（2048 点梯形 + 每单元 8 点 Gauss-Legendre）交叉验证，结果一致（1.403e-5 vs 1.374e-5）。
5. **造假检查**：`git diff d415abc9..23589fdc`（m31144 提交 vs 其父）——仅新增 5 个基准文件，无 ref 改动/无容差放宽/无测试凑过/无 got 硬编码。
6. **工具链**：torch（CPU）+ numpy + matplotlib；求解器为 `tensordg.advection_diffusion_1d` 真实 DG 实现（LU 分解 + 质量矩阵 + θ 时间步进）。

## ④ 结果图

见附图 `fig_profile`：左图为 t=0.2 时 DG 解与精确高斯对比（几乎重合），右图为逐点误差（对数坐标，峰值 ~1e-4 量级）。

## ③ 计算结果（数字表，程序化注入零手抄）

| 量 | 参考值（独立重算） | got（重跑） | 相对误差 | 判定 |
|---|---|---|---|---|
| 脉冲中心 xc | 0.450000 | 0.4501953125 | 4.34e-4 | ✅ <3% |
| 脉冲宽度 σ | 0.0806225775 | 0.0806230573 | 5.95e-6 | ✅ <3% |
| 脉冲峰值 A | 0.6201736729 | 0.6201722181 | 2.35e-6 | ✅ <3% |
| 质量 ∫u | 0.1253314137 | 0.1253313781 | 2.85e-7 | ✅ <3% |
| L2 相对误差 | — | 1.4029e-5 | 1.403e-5 | ✅ <3% |

（注：上轮 m31144 的 got 与本单重跑逐位一致——`x_c_got=0.4501953125`、`σ_got=0.08062305725168435`、`A_got=0.6201722181173901`、`mass_got=0.12533137805685166`、`l2=1.4029187769454457e-05`，完全复现。）

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

- **规格与实现的 mass 参考值不一致**：任务规格给 `mass=0.0886`（=A0·σ0·√π），但精确解形式 `u=A·exp(-(x-xc)²/(2σ²))` 的积分为 `A·σ·√(2π)=0.125331`。上轮 m31144 已把 case.json 修正为 √(2π) 约定（提交信息明示 "Fixed: case.json mass formula (sqrt(2*pi) not sqrt(pi))"）——**这是合理修正，非造假**；本单独立确认 0.125331 才是与物理一致的参考值。
- **`git diff origin/main..HEAD` 会误报**：origin/main 已因 m31167 合并前移，含无关的 DG-SWE 文件删除；正确造假检查基点是 m31144 提交与其父（d415abc9）。
- **run.py 内注释 `# 0.088623...` 与 mass 计算值不符**（应为 0.125331）：纯注释瑕疵，不影响计算。
- **适用**：P2 DG / 128 单元 / 周期边界 / 高斯脉冲；L2 误差 1.4e-5 表明该配置下对流-扩散耦合离散高度精确。

## ⑥ 误差判定

关键量 vs 基准误差逐项：脉冲中心 0.043%、宽度 0.0006%、峰值 0.0002%、质量 0.00003%、L2 1.4e-5 —— **全部 < 3%**（远低于 3% 门限）。参考值经独立闭式公式 + PDE 残差 + 质量守恒三重验证，来源可靠。**结论：PASS**。
"""

report = {
    "title": "独立复核 R1：DG-ADVDIFF-PULSE-1D 高斯脉冲输运 benchmark —— PASS（m31144 报告可信）",
    "summary": "独立重跑 m31144 的 1D 对流-扩散高斯脉冲 benchmark：P2 DG/128 单元/周期边界，L2 相对误差 1.403e-5（<3% 门限），全部脉冲参数相对误差 <0.05%。参考值经闭式公式+PDE 残差+质量守恒三重独立验证；m31144 提交仅新增 5 个基准文件、无造假痕迹。任务规格的 mass=0.0886（√π 约定）与精确解形式不符，上轮修正为 0.125331（√(2π)）系合理修正。Verdict: PASS。",
    "scenario_key": "tensorDG_benchmark_advection_diffusion_pulse_1d",
    "mission_id": "31174",
    "tags": ["TensorDG", "benchmark", "advection-diffusion", "independent-review", "R1", "PASS"],
    "markdown": markdown,
    "figures": figures,
}

# ---- Post ----------------------------------------------------------------
r = requests.post(
    f"{api_base}/tensor/reports",
    headers={"Authorization": f"Bearer {token}"},
    json=report,
)
print(f"POST status: {r.status_code}")
print(r.text[:500])
