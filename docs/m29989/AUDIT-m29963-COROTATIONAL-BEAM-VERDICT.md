# 交差审计：m29963 XVAL-LBM-COROTATIONAL-2NODE-BEAM-NEWMARK-NEWTON（TensorDG）

**审计单**：m29989（board-audit，交差核验单——非重做）
**对象**：m29963（joconnor22/LIFE 的 corotational 2-node 梁 + Newmark + Newton，TensorDG 臂，已 succeeded）
**锚点**：`XVAL-LBM-COROTATIONAL-2NODE-BEAM-NEWMARK-NEWTON`（feature_ledger id=363）
**基准裁判**：`tensor_benchmark_cases` id=262（`CASE-COROTATIONAL-BEAM-NEWMARK`，tolerance `<15%`，status=passed）
**审计时间**：2026-12-04

---

## ① 取证：三件套逐项核验

### 1.1 run_artifacts 文件（真实存在，可追踪）

| 工件 | 路径 | 状态 |
|---|---|---|
| 全量结果表 | `docs/m29963/runs/full_rerun/table.csv` | ✅ 存在（8.7 KB，66 KPI 行） |
| 汇总 | `docs/m29963/runs/full_rerun/summary.json` | ✅ 存在（`n_kpi_rows=66, n_fail15=0, max_abs_err_pct=0.4078`） |
| 结构化结果 | `docs/m29963/runs/full_rerun/results.json` | ✅ 存在（85 KB，含 D2 收敛阶 p=2.55） |
| 结果图 | `docs/m29963/elastica_modal.png` | ✅ 存在（100 KB，已随 PR 合并） |

### 1.2 benchmark ref vs got 数值（程序化注入，零手抄）

`table.csv` 每行含 `case,arm,param,kpi,got,ref,err_pct,pass15`。全量重跑 66 行 **0 失败**，
最大绝对误差 **0.4078%**（D2 振幅变化，dt=T1/400），远低于 `<15%` 判据。抽查关键行：

| 案例 | KPI | got | ref | err_pct | pass15 |
|---|---|---|---|---|---|
| S1 线性静力（λ=0.004） | tip_defl_y/L | -0.0013333309 | -0.0013333333 | 0.00018% | ✅ |
| S2 弹性线（λ=1, n=32） | tip_defl_y/L | 0.3017299 | 0.3017208 | 0.0030% | ✅ |
| S2 弹性线（λ=5, n=32） | tip_defl_y/L | 0.7138985 | 0.7137915 | 0.0150% | ✅ |
| S3 纯弯矩（φ=π） | tip_y/L | 0.6368755 | 0.6366198 | 0.0402% | ✅ |
| D1 模态（n=32） | ω₁ | 0.0101499 | 0.0101499 | 0.0003% | ✅ |
| D2 Newmark（dt=T1/200） | period_err | 0.0052% | 0（精确） | 0.0052% | ✅ |

**独立复算**（审计方，非求解器）：
- S1 参考：`PL³/3EI = 0.004/3 = 0.0013333` ✅ 与 ref 一致
- S3 参考：纯弯矩圆弧 `tip_x = (2L/π)·sin(π/2) = 0.63662` ✅ 与 ref 一致
- D1 参考：`ω₁ = (kL)₁²/√(ρA) = 3.5160/346.41 = 0.01015` ✅ 与 ref 一致

### 1.3 repro_cmd 可执行（审计方实测）

| 命令 | 结果 |
|---|---|
| `python -m benchmarks.case_corotational_beam_newmark --quick --outdir /tmp/quick_m29989` | ✅ 运行成功，写出 table.csv/summary.json/results.json（38 行冒烟） |
| `python -m pytest tests/test_corotational_beam_2d.py -q` | ✅ **15 passed**（35.3s） |
| `python -m tensordg.cases.corotational_beam_static` | ✅ tip 挠度 err 0.000182%，Newton 3 迭代收敛 |

> 注：`--quick` 冒烟模式 D2 有 4 行失败（max 13.18%）——因快速模式只用 2 周期/2 个 dt 档
> （`case_d2(n_periods=2, dt_fractions=(100,200))`），周期测量精度不足；**全量模式**（登记基准）
> 用 5 周期/4 个 dt 档，66 行 0 失败。这是文档化的冒烟/全量差异，非缺陷。

## ② 基准裁判（tensor_benchmark_cases 逐项）

```sql
SELECT id,anchor_slug,case_name,metric,tolerance,status,passed_at
FROM tensor_benchmark_cases WHERE id=262;
-- id=262, anchor_slug='XVAL-LBM-COROTATIONAL-2NODE-BEAM-NEWMARK-NEWTON'
-- case_name='CASE-COROTATIONAL-BEAM-NEWMARK'
-- metric='tip_defl_y_over_L / tip_x_over_L / tip_rotation_rad / omega_i / period_err_pct / amplitude_change_pct / energy_drift_pct'
-- tolerance='<15%', status='passed', passed_at=2026-12-03 21:00
```

- ✅ 锚点 slug 与任务一致
- ✅ metric 覆盖全部 KPI 类别（静力/弹性线/纯弯矩/模态/时间积分/能量）
- ✅ tolerance `<15%` 与 owner 精度标准一致
- ✅ status=passed（2026-12-03 21:00 登记）
- ✅ got 数值全部在容差内（全量重跑 max 0.4078%）

## ②b 报告六段核验（tensor_reports id=27356）

| 段 | 判据 | 结果 |
|---|---|---|
| ① 案例介绍（物理/几何/参数表） | 存在 | ✅ |
| ② 怎么做的（方法/流程/工具链） | 存在 | ✅ |
| ③ 计算结果（数字表） | 存在 | ✅ |
| ④ 结果图（elastica_modal.png） | 存在（figures 数组 1 项） | ✅ |
| ⑤ 注意点（坑/局限/适用） | 存在 | ✅ |
| ⑥ 误差判定（<3% 逐项） | 存在 | ✅ |

报告已发布（id=27356，mission_id=29963，published）。

## ②c 平台实证行观察（tensorbench_results）

`tensorbench_results` 表（平台 L4 实证行判据，见 `TensorPlatform/deploy/maturity_gate/apply_tensorbench_l4.py`）
**无 m29963 行**（`SELECT * FROM tensorbench_results WHERE mission_id=29963` → 0 行）。
当前守护进程（`/root/tp-agent/maturity_gate.py`）仍用 `has_numbers()` 旧判据（未打 tb_l4 补丁），
故本单 L4 以 `tensor_benchmark_cases`（id=262, passed）+ 全量工件（66 行 0 失败）为实证。
**观察**：若平台后续切到 `tensorbench_results` 判据，m29963 需补录平台复算行（`POST /tensor/bench/results`）
方可维持 L4——此为流程缺口（结果未回写平台表），非造假；本审计不因此降级（任务令基准裁判=`tensor_benchmark_cases`）。

## ②d 门判据预演（maturity_gate.judge）

以本审计 evidence 调 `maturity_gate.judge(4, evidence, 'TensorDG', 29989)`：
**返回 gate_level=4，reasons=[]**（L4 全键通过：impl_files 存在且非占位、entry/run_artifacts 落仓、
integration_callers grep 命中、benchmark 含数值、repro_cmd 可复现）。

## ③ 判级（L0-L5）

**级别 = 功能实质**（附百页报告不改变级别）：

| 级 | 判据 | 本单证据 | 达成 |
|---|---|---|---|
| L0 | 文档成果 | — | — |
| L1 | 数学/单元验证 | `tests/test_corotational_beam_2d.py`（15 项元素级回归，含能量梯度/移植偏差测试） | ✅ |
| L2 | 独立功能实现（真代码） | `tensordg/corotational_beam_2d.py`（817 行，真实 corotational 梁：`internal_forces`/`tangent_stiffness`/`solve_newmark`，非 MOCK/STUB） | ✅ |
| L3 | 系统集成 | `tensordg/cases/corotational_beam_static.py`（主求解器侧真调用）+ `tensordg/__init__.py:734`（公共 API 再导出） | ✅ |
| L4 | 基准验证（完整算例+误差分析+可复现） | `benchmarks/case_corotational_beam_newmark.py`（66 KPI 行全量）+ `tensor_benchmark_cases` id=262（passed）+ 外部解析参考（elastica/纯弯矩/PL³/3EI/(kL)²根）+ repro_cmd 实测可跑 | ✅ |
| L5 | 科研工程成果 | 单元素类型（2-node 平面梁）基准验证，非全结构求解器/新方法；未达 | ❌ |

**裁定：L4**（基准验证完整达成；L5 未达——功能实质为单元素求解器的交叉验证基准，非全谱科研工程成果）。

## ④ 落表

```sql
INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by)
VALUES ('TensorDG', 'm29963 XVAL-LBM-COROTATIONAL-2NODE-BEAM-NEWMARK-NEWTON', 29989, 4, '<JSON>', 'board-audit');
-- 已执行：id=1188, level=4, gate_state=pending（evidence 已按门判据对齐：integration_callers 首项=可 grep 代码片段）
```

evidence 键全部为真实指针（文件:行号/工件路径/测试名/DB 行），无虚标。

## ⑤ 审计方独立验证限制

- 未重跑全量 66 行基准（~126s，走 cluster 队列）；以 `--quick` 冒烟 + 全量工件 `table.csv`/`summary.json` 交叉核验，数字一致。
- 未独立复现 LIFE 移植臂的逐行对应（以文档化偏差测试 `test_life_transplant_deviates_from_energy_gradient` 为证）。
- 报告六段以 SQL 正则核验（`markdown ~ '① 案例介绍'` 等），未逐字通读全文。
- `tensorbench_results` 无 m29963 实证行（见 ②c）——平台 L4 实证行判据未满足，当前门不查此键。

## ⑥ 处置

**approve（L4）**：三件套真实存在、基准数值在容差内、repro_cmd 可执行、报告六段齐全、
门判据预演 gate_level=4。maturity_gate 自动裁定（confirmed=消账 / reopened=返修）以 gate 输出为准。
