<!-- m29144 交差审计产物 · 锚点 FEAT-COMPUTE-WORKER-GATE · 对象 m21271 · 已发布 tensor_reports#26496 -->
<!-- verdict: tensor_maturity_verdicts id=969 (level=2, verdict_by=board-audit) -->

# m21271 交差审计：FEAT-COMPUTE-WORKER-GATE（TensorDG 计算递交门验证）

## ① 案例介绍

本单为**交差核验**（非重做）：对象 m21271，锚点 FEAT-COMPUTE-WORKER-GATE（tp_worker 计算递交门：run_compute 工具替代 run_cluster v2 + 本机重计算硬拦），仓 TensorDG，状态 succeeded，PR#738 已合并入 main（短哈希 d254b89c）。

m21271 交付物（mission result 自述 + 工作树核对一致）：
- 验证脚本 `benchmarks／compute_worker_gate_validation.py`（6922 B）：P2 一维周期线性平流收敛研究（4 个分辨率 10/20/40/80 单元，t=0.5，解析初值 sin(2πx)），内置 5 项判据，输出机器可读 JSON。
- 文档 `docs／COMPUTE-WORKER-GATE-VALIDATION.md`（5579 B）：run_compute 递交/取回/回执/hog guard 工作流说明。
- 平台报告 #19242（2026-11-15）：收敛表 + 5/5 PASS。

锚点验收四件套（feature_ledger，状态 open）：①递交语义 ②hog guard ③红队实证（32 核 20min 被拦+迁移）④local vs queued 用量回执。

## ② 怎么做的（审计流程）

1. 取证：读 tensor_dev_missions#21271 result（changed_files、PR#738 merged）、tensor_reports#19242 全文、feature_ledger 锚点验收、tensor_benchmark_cases 基准裁判查询。
2. 工作树核对：两交付文件均在当前 main 检出中存在；git log 确认 PR#738 合并链（merge befb92a7）。
3. 基准裁判：`SELECT case_name,metric,tolerance FROM tensor_benchmark_cases WHERE anchor_slug='FEAT-COMPUTE-WORKER-GATE'` → **0 行**（该锚点无注册基准案）。
4. 独立复算：在本审计工作树执行 repro_cmd `python -m benchmarks.compute_worker_gate_validation --json /tmp/cwg_audit_m29144.json`（约 7 s，4 级分辨率），逐项比对报告数值。
5. 判级 + verdict 落表（tensor_maturity_verdicts id=969，level=2，verdict_by=board-audit，gate 异步裁定）。

## ③ 计算结果（程序化注入，零手抄）

复算（m29144，2026-12-02）vs 报告 #19242 vs 文档 §4.2 表：

| cells | 复算 rel-L2 | 报告 #19242 | 文档 §4.2 | EOC（复算） |
|------:|------------:|------------:|----------:|------------:|
| 10 | 8.550955e-04 | 8.550955e-04 | 1.211360e-03 | — |
| 20 | 1.069582e-04 | 1.069582e-04 | 1.512790e-04 | 2.9990 |
| 40 | 1.337199e-05 | 1.337199e-05 | 1.891100e-05 | 2.9998 |
| 80 | 1.671568e-06 | 1.671568e-06 | 2.363960e-06 | 2.9999 |

- 平均 EOC（无量纲）：复算 2.9996，报告 2.9996，理论值 3.0（P2 光滑问题 p+1）。
- 内置判据 5/5 PASS（average_eoc、finest_grid_error、eoc_at_20/40/80），与报告一致。
- **复算与报告 #19242 逐位一致；文档 §4.2 表与当前求解器输出不一致（偏高约 40%），为陈旧数值，未随求解器更新刷新。**

## ④ 结果图

图 1：左=P2 平流收敛（复算点 + 斜率 3 参考线，参考=理论 p+1=3.0）；右=文档陈旧表 vs 报告/复算的偏差对照。
（本单为后端/审计任务，无场量云图；以收敛曲线与偏差对照图替代，理由在此写明。）

## ⑤ 注意点（坑/局限/适用范围）

1. **文档数值陈旧**：docs §4.2 表（1.211360e-03 等）与当前求解器输出不符，疑为旧版求解器产物，交付后未刷新——文档与代码脱节是本次审计唯一实质性文档缺陷。
2. **hog guard 无实证**：文档 §4.3 声称「hog guard 拦截并迁移」，但无 job_id、无工件、无队列记录；锚点验收③（红队 32 核 20min 实证）在 m21271 交付中**无证据支撑**，属未验证声明。
3. **基准未注册**：tensor_benchmark_cases 该锚点 0 行，基准裁判无注册参考可比对；本次审计以理论 EOC（p+1）为参考并独立复算替代。
4. 交付物是**独立基准/验证脚本**（消费主求解器），run_compute 工具本体属平台侧能力，不在本仓交付范围内——判级按本仓交付实质计。
5. 适用范围：本审计结论仅覆盖 m21271 在 TensorDG 的交付物；平台侧 run_compute/hog guard 机制本身需另行在平台仓核验。

## ⑥ 误差判定（逐项，显式回答是否 <3%）

| 关键量 | got（复算） | 基准 ref | 基准来源 | 相对偏差 | <3%？ |
|---|---:|---:|---|---:|---|
| 平均 EOC（无量纲） | 2.9996 | 3.0 | 理论 p+1（P2 光滑） | 0.013% | 是 |
| EOC@20（无量纲） | 2.9990 | 3.0 | 理论 p+1 | 0.033% | 是 |
| EOC@40（无量纲） | 2.9998 | 3.0 | 理论 p+1 | 0.007% | 是 |
| EOC@80（无量纲） | 2.9999 | 3.0 | 理论 p+1 | 0.003% | 是 |
| 最细网格 rel-L2 | 1.671568e-06 | 阈值 1e-04 | 脚本内置判据 | 低于阈值 4 个量级 | 是 |

**结论：关键量 vs 基准误差全部 <3%（最大 0.033%）。** 无注册基准案（tensor_benchmark_cases 0 行），原因=该锚点交付时未注册基准案，已如实声明并以理论值+独立复算替代。

## 判级

**L2（独立功能实现）**：真代码 输入→计算→输出，驱动真实 DG 求解器（tensordg／advection_1d.py:116 solve_advection），可复现（repro_cmd 已独立执行，数值与报告逐位一致）。
- 非 L3：交付物为独立基准脚本，未接入主求解器/平台（run_compute 工具本体在平台侧）。
- 非 L4：基准案未注册（0 行）+ 锚点核心验收（hog guard 红队实证）无证据。
- 虚标差异：文档 §4.2 陈旧数值、§4.3 无实证声明，已在 evidence.gaps 落表。

verdict 已落表：tensor_maturity_verdicts id=969（repo=TensorDG, scope=m21271 FEAT-COMPUTE-WORKER-GATE, level=2, verdict_by=board-audit），maturity_gate 异步裁定。
