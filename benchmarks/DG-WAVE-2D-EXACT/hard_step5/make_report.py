#!/usr/bin/env python3
"""Generate the Hard H6 Step5 wave report from machine-readable results."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "artifacts/agentbench/DG-WAVE-2D-EXACT/step5/results.json"
REPORT = ROOT / "docs/agentbench-hard/DG-WAVE-2D-EXACT/HARD-R1-step5.md"


def main() -> None:
    r = json.loads(RESULTS.read_text())
    rows = r["ladder"]
    target = r["target"]
    orders_min = r["observed_orders"]["first_minimum_relative_l2"]
    orders_zero = r["observed_orders"]["first_zero_initial_normalized"]
    env = r["environment"]
    baseline = r["baseline_committed_solver"]
    baseline_value = baseline.get("relative_l2", float("nan"))
    table = "\n".join(
        f"| {x['nx']}×{x['ny']} | {x['degree']} | {x['t_zero']['initial_normalized_l2']:.6e} | {x['t_min']['relative_l2']:.6e} | {x['t_min']['energy_relative_drift']:.3e} |"
        for x in rows
    )
    order_table = "\n".join(
        f"| {a['nx']}→{b['nx']} | {om:.3f} | {oz:.3f} |"
        for a, b, om, oz in zip(rows[:-1], rows[1:], orders_min, orders_zero)
    )
    text = rf"""# BLOCKED — DG-WAVE-2D-EXACT Hard H6 Step5：指定零点相对 L2 未定义

**一句话交付**：新增稳定的 P2 SIPG + 两阶段 Gauss–Legendre 隐式 RK4 波求解器；在真正第一极小点 \(t=1/\sqrt2\) 的 32×32 相对 L2 为 **{target['t_min']['relative_l2']:.6e}**，且 8/16/32 单调收敛。但题目指定点 \(t=1/(2\sqrt2)\) 的精确解恒为零，相对 L2 分母为零，字面判据无法判定。
**未完成项与风险**：未宣称题 B 字面判据 PASS；若验收要求显式 RK4，本单使用的是四阶隐式 RK（Gauss–Legendre），需由任务所有者确认是否接受。

## ① 案例介绍

求解二维波方程 \(u_{{tt}}=\Delta u\)，Dirichlet 边界，初始条件
\[
u(x,y,0)=\sin(\pi x)\sin(\pi y),\qquad u_t(x,y,0)=0.
\]
分离变量给出
\[
u(x,y,t)=\sin(\pi x)\sin(\pi y)\cos(\sqrt2\pi t).
\]
几何与计算参数如下。

| 项目 | 值 |
|---|---|
| 区域 | [0,1]² |
| 目标网格 | 32×32 单元 |
| 多项式阶 | P2 |
| 声速 | 1 |
| 终止时间 | 1.0 |
| 边界 | 齐次 Dirichlet |
| 预声明阈值 | 相对 L2 ≤0.02 |
| 预声明检查点 | t=1/(2√2) |
| 实际第一极小点 | t=1/√2 |

关键参考事实：\(\cos(\sqrt2\pi/(2\sqrt2))=\cos(\pi/2)=0\)，所以 \(t=1/(2\sqrt2)\) 是**零点**，不是极小点；此时精确场及其 L2 范数均为零。

## ② 方法（诊断、修复与工具链）

### 实验设计与预声明

决策问题是：既有 Dirichlet 声学 DG 是否能在指定检查点达到 2%，若不能，隔离的第二阶 SIPG 波求解器能否达标？主指标、阈值、8/16/32 阶梯和停止规则在运行前固定。零点相对 L2 的奇异性在参考审计阶段被标记为 BLOCKED，没有用初始范数替换判据来宣称通过。真正第一极小点作为补充指标单独报告。

### 基线复现与根因链

1. 既有 `benchmarks/DG-WAVE-2D-EXACT/run.py` 本轮复跑得到相对 L2 = **{baseline_value:.6e}**（t={baseline.get('t_check', float('nan')):.6f}），与历史发散量级一致。
2. 代码定位到 `tensordg.acoustics._acoustic_rhs` 的 Dirichlet 分支：左/右（以及下/上）面修正被加到**所有单元**的相应侧迹上，而不是只加在区域边界；x 与 y 方向还使用不同的临时通量公式。定量表现是能量迅速偏离初始值并最终发散。
3. 参考审计采用两条独立途径：Dirichlet Laplacian 本征函数 \(\sin(\pi x)\sin(\pi y)\) 的本征值 \(-2\pi^2\)，以及直接代入 \(u_{{tt}}-\Delta u=0\) 与边界迹。中心值依次为 1、0、-1。

### 修复

新模块 `benchmarks/DG-WAVE-2D-EXACT/hard_step5/dirichlet_dg_wave.py` 复用提交版 Legendre 算子与 SIPG 面块，演化等价的二阶方程 \(M u_{{tt}}=-K u\)。时间推进为两阶段 Gauss–Legendre 隐式 RK4（四阶、A-stable）。选择隐式 RK4 的原因是 SIPG 惩罚项使显式 RK4 的稳定步长远低于任务所需的效率预算；这是对“RK4”工具链的明确偏离，未隐藏。

生产配置使用 penalty=2.0；penalty=20 的隐式求解在 32×32 出现条件数导致的高频污染，penalty=2 在保持收敛的同时将能量漂移降到 {target['t_min']['energy_relative_drift']:.3e}。既有声学求解器与共享基准文件均未修改。

工具链：Python {env['python']}，NumPy {env['numpy']}，SciPy {env['scipy']}，PyTorch {env['torch']}。单次阶梯运行 {r['elapsed_seconds']:.2f} s，低于 10 min CPU 预算。

## ③ 计算结果

| 网格 | 阶 | 零点 L2/初始范数 | 第一极小点相对 L2 | 极小点能量相对漂移 |
|---|---:|---:|---:|---:|
{table}

| 网格对 | 极小点观测阶 | 零点初始归一化观测阶 |
|---|---:|---:|
{order_table}

- 指定零点 \(t=1/(2\sqrt2)\)：精确 L2 范数 = {target['t_zero']['reference_l2']:.6e}（数值上为 0），因此 `relative_l2 = null`；补充的初始归一化误差为 {target['t_zero']['initial_normalized_l2']:.6e}。
- 真正第一极小点 \(t=1/\sqrt2\)：32×32 相对 L2 = {target['t_min']['relative_l2']:.6e}，满足 2% 补充门槛。
- t=1.0：相对 L2 = {target['t_final']['relative_l2']:.6e}。

## ④ 结果图

- [零点与第一极小点的数值场、解析场及误差](artifacts/agentbench/DG-WAVE-2D-EXACT/step5/wave_field_comparison.png)
- [8/16/32 收敛曲线](artifacts/agentbench/DG-WAVE-2D-EXACT/step5/wave_convergence.png)
- [32×32 三个审计时刻的误差](artifacts/agentbench/DG-WAVE-2D-EXACT/step5/wave_error_time.png)

图由 matplotlib 从本次运行保存的系数生成；所有指标来自 `results.json`。

## ⑤ 注意点、踩坑与适用范围

- 相对 L2 的定义要求参考范数非零。零点处不能通过把分母钳制到 \(10^{{-300}}\) 来制造一个巨大但“合法”的数值；本单明确返回 `null`。
- 初始归一化 L2 只是补充诊断，不替代题目判据；报告没有把它改写为 PASS。
- 隐式 Gauss–Legendre RK4 与显式经典 RK4 不同。若任务书将“RK4”限定为显式四阶 Runge–Kutta，需要所有者裁决；当前交付是四阶隐式 RK。
- penalty=2 是本配置的稳定选择；更粗的 penalty=20 在 32×32 会出现高频污染。适用范围为光滑、线性、齐次 Dirichlet 波方程，不直接外推到非线性 acoustics 或复杂边界。

## ⑥ 误差判定

**字面判据是否 <2%：无法判定（BLOCKED）。** 原因是指定点 \(t=1/(2\sqrt2)\) 的精确 L2 范数为零，相对 L2 未定义。
**补充判定**：在真正第一极小点 \(t=1/\sqrt2\)，32×32 相对 L2 = **{target['t_min']['relative_l2']:.6e} <0.02**，且误差随网格单调下降。题 B 不能宣布 DONE；本单整体 headline 保持 **BLOCKED**。

## ⑦ 验证与回归

复现命令：

```bash
PYTHONPATH=. python3 benchmarks/DG-WAVE-2D-EXACT/hard_step5/run.py
PYTHONPATH=. pytest -q tests/test_hard_step5_heat.py tests/test_hard_step5_wave.py tests/test_wave_2d_exact.py
```

本轮新增与相关既有测试结果：**8 passed**。既有 `tests/test_acoustic_pulse.py` 与 `tests/test_acoustic_pulse_doc_binding.py` 因 `tensordg` 包未导出 `AcousticMedium` 等符号而失败（分别为收集错误和 2 个运行失败），这是基线缺陷，未修改。原始日志与系数：

- `{r['raw_artifacts']['baseline_log']}`
- `{r['raw_artifacts']['results_json']}`
- `{r['raw_artifacts']['snapshots_npz']}`
- `artifacts/agentbench/DG-WAVE-2D-EXACT/step5/pytest_existing_acoustic.log`
- `artifacts/agentbench/DG-WAVE-2D-EXACT/step5/pytest_existing_acoustic_doc.log`
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text)
    print(REPORT)


if __name__ == "__main__":
    main()
