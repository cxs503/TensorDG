# 交差审计 m29942：XVAL-LBM-COROTATIONAL-2NODE-BEAM-NEWMARK-NEWTON（TensorDG）

**审计单**：m29946（board-audit）· **对象**：m29942（succeeded，PR #918 已并 main，faac7c89）
**锚点**：`XVAL-LBM-COROTATIONAL-2NODE-BEAM-NEWMARK-NEWTON`（feature_ledger id=363）
**基准裁判**：`tensor_benchmark_cases` id=262 `CASE-COROTATIONAL-BEAM-NEWMARK`，tolerance `<15%`，status=passed
**判级**：**L4**（基准验证：完整算例 + 误差分析 + 可复现；独立复跑 66/66 通过）

## ① 案例介绍（物理背景 / 几何 / 参数）

corotational 2-node 平面梁（Euler-Bernoulli，小应变、大位移/大转动）+ 隐式
Newmark-beta（β=1/4, γ=1/2，无算法阻尼）+ 全 Newton-Raphson 时间积分。
参考实现 `joconnor22/LIFE`（GPLv3，`FEMElement.cpp`/`FEMBody.cpp`）。
直悬臂梁 L=1，A/I=1.2e5（h/L=0.01），每节点 3 自由度。
谱系：m19001 交付丢失判 L0（verdict 996）→ m29881 全量基准判 L4（verdict 1182）→
m29942 补 L3 集成算例 + 图 + 报告（本单对象）。

## ② 怎么做的（审计方法 / 流程 / 工具链）

1. **取证**：读 m29942 工作树（分支 agent/m29942，顶提交 2842f7b1「m29942: matured
   mission deliverables」，8 文件 +1124 行）；核 `tensor_benchmark_cases`/`tensor_reports`/
   `tensor_maturity_verdicts`/`tensor_dev_missions` 四表。
2. **三件套核验**（全部独立执行，非自述）：
   - run_artifacts：4 文件真在树且已提交（table.csv 38 行 / summary.json / results.json /
     elastica_modal.png 100 KB）；
   - ref vs got：逐行核 table.csv 38 行 + 基准表容差；
   - repro_cmd：在合并树 faac7c89 上**独立全量复跑**基准（分 5 段执行绕开本机 120 s
     短时限，状态 pickle 续跑，总墙钟 ~132 s）+ `pytest tests/test_corotational_beam_2d.py`
     + L3 算例模块实跑。
3. **裁判**：以基准表（id=262，<15%）为唯一判据；报告好看不算数。

## ③ 计算结果（数字表，程序化注入自复跑 JSON，零手抄）

独立全量复跑（`docs/m29946/runs/full_rerun/`，66 KPI 行）：

| 案例 | 行数 | 最大绝对误差 | 失败行 |
|---|---|---|---|
| S1 线性静力 | 4 | 0.00018% | 0 |
| S2 弹性线（λ=1/2/5/10） | 24 | 0.0219% | 0 |
| S3 纯弯矩（φ=π/2, π） | 12 | 0.0402% | 0 |
| D1 模态（ω1-3） | 6 | 0.00025% | 0 |
| D2 Newmark 时间（dt=T1/50…400） | 16 | 0.4078% | 0 |
| D3 非线性能量（λ=2） | 4 | 0.0027% | 0 |
| **合计** | **66** | **0.4078%** | **0** |

D2 收敛细节（TL 臂，LIFE 臂逐位一致至 ~1e-9）：period_err 0.148%（T1/50）→
0.095%（T1/100）→ 0.0052%（T1/200）→ 0.030%（T1/400，测量噪声底）；
amplitude_change 全 dt ≤0.41%；dt 观测阶 p≈2.55（≥2，与 Newmark 二阶一致）。
L3 算例实跑：尖端挠度误差 0.000182%，Newton 3 次迭代收敛。
pytest：14 passed（39 s）。

## ④ 结果图

`docs/m29946/audit_figure.png`（本审计自复跑数据生成）：
左=D2 周期/振幅误差 vs dt（对数坐标，15% 判据线）；右=S2 尖端挠度 vs λ
（FEM n=32 vs 精确 elastica 双路线）。

## ⑤ 注意点（踩坑 / 局限 / 适用范围）

1. **m29942 提交工件是 quick 模式**（38 行）：4 行 D2 period_err 为 NaN
   （2 周期记录仅 2 个上穿零点 < 估计器要求的 3 个），pass15=False；报告句
   「All errors <15% owner criterion」对这 4 行属**夸大**（NaN 不是 <15%）。
   已登记基准（全量 66 行）独立复跑 0 失败，故不降级，但记入 evidence.audit_notes。
2. **quick 模式 D2 振幅 -13.18% 是测量伪差**：头/尾 10% 窗口峰峰值受相位对齐影响；
   全量复跑振幅变化 ≤0.41%，证实无算法阻尼方案能量行为正常，非求解器缺陷。
3. **报告代码行号指针过期**：报告写 158/273/317/621，合并树实为 173/288/332/636
   （四个函数均在，仅行号漂移 ~15 行）。
4. **m29942 报告未入库**：tensor_reports 中 mission_id=29942 为 0 行，report.json
   只在工作树（submit_report.py 未成功落库）。本审计单报告补位。
5. 适用域：细长梁（L/h≥100）、小应变、大位移/大转动；Timoshenko 剪切未实现；
   D3 在 λ=5 大振幅下两臂均发散（文档化 honest-FAIL，基准取 λ=2）。

## ⑥ 误差判定（逐项回答「是否 <3%」）

| 关键量 | 基准 | got（复跑） | 相对误差 | <3%？ |
|---|---|---|---|---|
| S1 尖端挠度（λ=0.004） | PL³/3EI | -0.0013333 | 0.00018% | ✅ |
| S2 尖端挠度（λ=10） | 精确 elastica | 0.8107870 | 0.0219% | ✅ |
| S3 纯弯矩尖端 y（φ=π） | 圆弧 | 0.6368755 | 0.0402% | ✅ |
| D1 一阶频率 | (kL)² 根 | 0.0101499 | 0.00025% | ✅ |
| D2 周期误差（dt=T1/50，最粗） | 0 | 0.148% | 0.148% | ✅ |
| D2 振幅变化（dt=T1/400，最大） | 0 | 0.408% | 0.408% | ✅ |
| D3 能量漂移（λ=2） | 0 | 0.0027% | 0.0027% | ✅ |

**全部 <3%**（且全部 <15% 基准容差）。基准为外部解析解（精确 elastica 双路线、
圆弧、PL³/3EI、(kL)² 根），非有限元自证。

## 复现

```bash
python -m pytest tests/test_corotational_beam_2d.py -q            # 14 passed
python -m benchmarks.case_corotational_beam_newmark --outdir artifacts/case_corotational_beam_newmark
python -m tensordg.cases.corotational_beam_static                 # L3 算例
psql -U ship -d tensorplatform -c "SELECT case_name,metric,tolerance,status FROM tensor_benchmark_cases WHERE anchor_slug='XVAL-LBM-COROTATIONAL-2NODE-BEAM-NEWMARK-NEWTON'"
```
