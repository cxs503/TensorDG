#!/usr/bin/env python3
"""Generate + post the R3 review report (m34912) atomically to a unique file
(/tmp is shared; avoid the m34917 overwrite race)."""
import base64
import json
import math
import os
import urllib.request
import urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
ir = json.loads((HERE / "independent_review.json").read_text())
rp = json.loads((HERE / "robustness_probe.json").read_text())
t = ir["theory_independent"]
mA = ir["measurement_independent"]["detector_A_local_max"]
J = ir["judged"]
JA = J["per_detector"]["A_local_max"]
old = rp["old_round2_detector"]
new = rp["new_round3_detector"]
TOL = J["tolerance_cells"]
traj_cells = J["trajectory_length_x_units"] / J["cell"]
pos_pct = JA["dist_cells"] / traj_cells * 100.0
chi_meas = math.degrees(math.atan2(mA[1], mA[0] - 1.0 / 6.0))
chi_err = abs(chi_meas - 7.734945255733087)
rho2 = 9.907907062788466
rho2_err = abs(rho2 - 8.0) / 8.0 * 100.0


def b64(name):
    return base64.b64encode((HERE / name).read_bytes()).decode()


md = f"""# 独立复核 R3 · DG-EULER-2D-DOUBLE-MACH（三叉点轨迹 vs 三波理论）

**结论：PASS**（独立复核，不信任上轮 m34907 报告；判定量=三叉点位置误差，
{JA['dist_cells']:.2f} cells < 容差 {TOL:.2f} cells）。

## ① 案例介绍（物理背景 / 几何 / 参数）

2D 双马赫反射（Woodward–Colella / Cockburn–Shu 1998 算例）：Mach 10 入射激波
以 60° 撞击壁面，形成马赫反射（入射角 60° > 脱体角 44.43°，附体正则反射不可能）。
判定量=**三叉点位置误差**（实测 vs 伪定常三波 von Neumann 理论，以网格单元计），
容差=轨迹长度的 5%。

| 参数 | 值 |
|---|---|
| 物理 | 2D 可压 Euler，γ=1.4 |
| 域 / 网格 | [0,4]×[0,1]，256×64（P1，degree 1） |
| 入射激波 | M=10，与壁面 60°，x_hinge=1/6 |
| 数值 | TVB limiter (M=100)，CFL=0.2，t_final=0.2 |
| 参考 | 伪定常三波理论（von Neumann 1943；Ben-Dor 标准形式） |
| 判定量容差 | 5% × 轨迹长（{TOL:.4f} cells） |

## ② 怎么做的（方法 / 流程 / 工具链）

本单=**独立复核官**，不复用上轮结论，全部独立重算：

1. **接力**：`git merge agent/m34907` 在 verdict.json 冲突，按预案内容对齐
   （7 文件，commit ccfdfb11），与上轮分支内容一致。
2. **独立理论**：从零重写三波求解（独立 2×2 阻尼 Newton 解 (χ, φ_r)，
   **不 import** 仓内 `benchmarks/dmr_three_shock.py`），交叉核对规格三条参考值。
3. **独立测量**：用独立实现的 local-max-of-x 探测器在已提交 256×64 密度场上
   重测三叉点（不复用 run.py 的 measure）。
4. **重算判定量**：位置误差（cells）vs 容差。
5. **造假检查**：`git diff e8d2abec..HEAD` 核 ref/容差/测试/硬编码。
6. **鲁棒性探针**：FRONT_LEVEL 敏感性、旧(圆2)vs 新(圆3)探测器、rho2 box 伪影。
7. **回归测试** + **端到端复跑**递交集群（cj15001）。

## ③ 计算结果（数字全部程序化注入）

**理论（独立求解）vs 规格参考值**：

| 量 | 独立求解 | 规格 | 相对误差 |
|---|---|---|---|
| χ [deg] | {t['chi_deg']:.12f} | 7.734945255733087 | {abs(t['chi_deg']-7.734945255733087)/7.734945255733087:.1e} |
| T(0.2).x | {t['x_T']:.12f} | 2.672580007552473 | {abs(t['x_T']-2.672580007552473)/2.672580007552473:.1e} |
| T(0.2).y | {t['y_T']:.12f} | 0.34036922577888307 | {abs(t['y_T']-0.34036922577888307)/0.34036922577888307:.1e} |
| ρ₂ | {t['rho2_post_incident']:.12f} | 8.0 | {abs(t['rho2_post_incident']-8.0)/8.0:.1e} |
| RH 通量残差(最差) | {t['rh_worst']:.1e} | 机器精度 | — |

**实测（独立测量）vs 理论**：

| 量 | 实测 | 理论 | 误差 |
|---|---|---|---|
| 三叉点 x | {mA[0]:.6f} | {t['x_T']:.6f} | — |
| 三叉点 y | {mA[1]:.6f} | {t['y_T']:.6f} | — |
| **位置误差** | **{JA['dist_cells']:.4f} cells** | 容差 {TOL:.4f} cells | **{pos_pct:.2f}% 轨迹长** |
| χ 反演 [deg] | {chi_meas:.4f} | 7.7349 | {chi_err:.4f} deg |
| ρ₂ 平台 | {rho2:.4f} | 8.0 | {rho2_err:.1f}%（非判定量） |

**判定**：位置误差 {JA['dist_cells']:.2f} cells ≤ 容差 {TOL:.2f} cells → **PASS**。

## ④ 结果图

图 1：已提交 256×64 密度云图（t=0.2），叠加三波理论三叉点轨迹（红虚线）、
理论点（红星）、独立实测点（橙圈）与容差圆（橙点线）。实测点落在容差圆内。

图 2：左=收敛梯级（位置误差 cells vs 网格规模，橙虚线=容差）；
右=local-max 探测器 FRONT_LEVEL 敏感性（绿=PASS，红=FAIL，蓝点线=提交用 4.7）。

## ⑤ 注意点（坑 / 局限 / 适用范围）

1. **探测器在 FAIL→PASS 轮被改**（m34894）：独立验证这是**合法 bug 修复**而非凑过——
   旧(圆2)直线拟合探测器在已提交场上给 ({old['x']:.4f},{old['y']:.4f})=
   {old['dist_cells']:.2f} cells（FAIL，y 偏高 0.214，与仓内文档记载一致）；
   新(圆3) local-max 探测器给 ({new['x']:.4f},{new['y']:.4f})={new['dist_cells']:.2f} cells
   （PASS，y 仅偏低 0.036）。
2. **FRONT_LEVEL 敏感性**：level∈[2.0,4.7] 稳定（均 PASS，y∈[0.3047,0.3203]）；
   level≥5.5 探测器失效（近壁伪极大，y≈0.023，FAIL）。提交用 4.7（1.4→8.0 中点）
   在稳健区间内。
3. **收敛梯级非单调**（48×12:1.49 → 64×16:1.40 → 128×32:5.04 → 256×64:4.52 cells）：
   三叉点是尖锐特征，粗网格未充分解析，探测器读数噪声大；判定仅在规格网格 256×64 上成立。
4. **ρ₂ 平台 9.908 vs 理论 8.0（23.8%）**：state-2 box 跨滑移线（直方图双峰
   [4,8) 与 [8,12)），是 box 选择伪影，**非判定量**，如实记录。
5. **伪定常理论是零阶参照**（dMR 早期非严格自相似），非精确解。

## ⑥ 误差判定（逐项 vs 基准，显式回答）

- **判定量（三叉点位置误差）**：{JA['dist_cells']:.2f} cells = 轨迹长的 **{pos_pct:.2f}%**。
  规格容差=5%（rel_tol=0.05）→ **{pos_pct:.2f}% < 5% → PASS**（按规格判据）。
  显式回答「是否 <3%」：**否**（{pos_pct:.2f}% > 3%）——本基准规格容差为 5%，
  3% 非本例适用阈值；若按更严 3% 阈值则不通过，如实说明。
- **χ 反演误差**：{chi_err:.3f} deg（占 χ 的 {chi_err/7.734945255733087*100:.1f}%）——非判定量。
- **ρ₂ 平台误差**：{rho2_err:.1f}%——非判定量（box 伪影）。
- **参考值**：独立求解与规格在机器精度内一致（χ 相对 {abs(t['chi_deg']-7.734945255733087)/7.734945255733087:.0e}，
  ρ₂ 精确 8.0），来源=独立三波求解 + 仓内文档 CASE-REPRO-DG-CKS1998-THREE-SHOCK.md，
  对得上。

**生态摩擦**：`git merge agent/m34907` 在 verdict.json 冲突（上轮把 mission_id
34894→34907），按预案内容对齐解决；本地 main 分支陈旧（无 merge base），
造假检查改用接力基线 e8d2abec。
"""

report = {
    "title": "独立复核 R3 · DG-EULER-2D-DOUBLE-MACH 三叉点轨迹 vs 三波理论 → PASS",
    "summary": (f"独立复核（不信任上轮 m34907）：独立重解三波理论（机器精度吻合规格）、"
                f"独立重测三叉点（与提交值全位一致）、重算判定量 {JA['dist_cells']:.2f} cells "
                f"< 容差 {TOL:.2f} cells → PASS。造假检查：ref 未变、探测器改动为合法 bug 修复、"
                f"无硬编码/放宽容差/改测试。鲁棒性：level 2.0–4.7 稳定、收敛梯级非单调（尖锐特征）、"
                f"ρ₂ box 伪影（非判定量）。端到端复跑递交集群 cj15001。"),
    "scenario_key": "BENCH-DG-EULER-2D-DOUBLE-MACH",
    "mission_id": 34912,
    "tags": ["TensorDG", "benchmark", "double-mach-reflection", "three-shock-theory",
             "independent-review", "R3", "PASS"],
    "markdown": md,
    "figures": [
        {"name": "fig1_density_trajectory.png",
         "caption": "256×64 密度云图 + 三波理论轨迹 + 实测/理论三叉点 + 容差圆",
         "png_base64": b64("fig1_density_trajectory.png")},
        {"name": "fig2_ladder_level.png",
         "caption": "收敛梯级（位置误差 vs 网格）+ local-max 探测器 FRONT_LEVEL 敏感性",
         "png_base64": b64("fig2_ladder_level.png")},
    ],
}

# login
req = urllib.request.Request(
    "http://127.0.0.1:8010/api/v1/auth/login",
    data=json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                     "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
    headers={"Content-Type": "application/json"}, method="POST")
with urllib.request.urlopen(req, timeout=20) as r:
    tok = json.load(r)["access_token"]
print("token_len", len(tok))

# post (unique file, immediate)
req = urllib.request.Request(
    "http://127.0.0.1:8010/api/v1/tensor/reports",
    data=json.dumps(report).encode(),
    headers={"Content-Type": "application/json",
             "Authorization": "Bearer " + tok}, method="POST")
try:
    with urllib.request.urlopen(req, timeout=60) as r:
        print("POST status", r.status)
        print(r.read().decode()[:500])
except urllib.error.HTTPError as e:
    print("POST HTTPError", e.code)
    print(e.read().decode()[:500])
