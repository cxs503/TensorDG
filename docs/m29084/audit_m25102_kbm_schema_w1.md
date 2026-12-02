# m25102 交差审计｜KBM-SCHEMA-W1 五类知识卡 schema + 挖掘管道 v1（TensorDG）

> 审计单 m29084（board-audit）· 2026-12-02 · 基准裁判=tensor_benchmark_cases + 独立复算，报告好看不算数

## ① 案例介绍（对象/背景/参数表）

被审计对象 = 任务 m25102（repo=TensorDG，status=succeeded，PR #874 已合并，claimed_by=tp-q35b-809）。
该单认领总账锚点 **KBM-SCHEMA-W1**（feature_ledger 状态 open），交付物=「报告洗掘」知识治理基础设施 v1：
五类知识卡 JSON Schema（method / parameter / failure / benchmark / code-pointer）+ 抽取管道
（LLM 输出 → 规则核验 → KE claim 记录）。

| 参数 | 值 |
|---|---|
| 总账验收判据 | 【洗掘|W1-mine｜schema文档+管道repro_cmd+抽样一致率≥80%】 |
| 被审计单终态 | succeeded（finished_at 2026-11-18T22:43Z） |
| PR | #874（state=merged，2026-11-18T22:48Z） |
| 自报 checks | 40 passed, 0 failed |
| 自报一致率 | 83.3%（≥80% 判据） |

## ② 怎么做的（审计方法/流程/工具链）

1. **取证**：API 读 m25102 result（pr_gate/changed_files/checks）；psql 只读 tensor_benchmark_cases /
   tensor_reports / feature_ledger / tensor_maturity_verdicts；文件级核验 main 工作树（b7f482a0）内
   9 个交付文件 + demo-sample 工件树。
2. **独立复算**（不信任自述）：
   - 重跑 `pytest tensordg/tests/test_kbm_extract.py -q` → **40 passed, 1 warning in 4.96s**（与自报一致）；
   - 重放 repro_cmd（demo-sample 全管道）→ exit 0，manifest 复算
     cards_extracted=6, cards_verified=5,
     verification_rate=0.8333（与在库 manifest 逐字段一致）；
   - 基准裁判：`SELECT case_name,metric,tolerance FROM tensor_benchmark_cases WHERE anchor_slug='KBM-SCHEMA-W1'`
     → **0 行**（裁判带未注册）。
3. **判级**：按 L0-L5 功能实质判据（级别=功能实质，附百页报告不改变级别）。
4. **落表**：tensor_maturity_verdicts id=934（level=2, verdict_by=board-audit），evidence 全键真实指针；
   用 maturity_gate.judge() 离线模拟复核 → gate_level=2, why=[]（L2 三键 impl_files/entry/run_artifacts
   全部机器核过）。

## ③ 计算结果（数字表，程序化注入零手抄）

| 判据项 | 自报 | 独立复算 | 判定 |
|---|---|---|---|
| 单元测试 | 40 passed, 0 failed | 40 passed, 1 warning in 4.96s | ✅ 一致 |
| 抽样一致率（≥80%） | 83.3% | 5/6 = 83.3% | ✅ 达标 |
| repro_cmd 可执行 | — | exit 0，manifest 逐字段复现 | ✅ |
| schema 文档 | 5 类 schema + 文档 | 9 文件在 main（PR #874） | ✅ |
| run_artifacts | — | run_manifest + 5 claims + 1 provenance + INDEX 在库 | ✅ |
| 基准裁判带 | — | tensor_benchmark_cases 0 行 | ⚠️ 未注册 |
| 平台报告 | — | tensor_reports mission_id=25102 → 0 行（report_owed=true） | ❌ 缺 |

demo benchmark-card 数值对照（样本输入数据，非注册基准）：

| case | ref（Holtrop & Mennen 1982 文献引） | got | rel_error | tolerance | 容差内 |
|---|---|---|---|---|---|
| wigley-fr025 | 0.00325 | 0.00328 | 0.92% | 5% | ✅ |
| wigley-fr035 | 0.00408 | 0.00412 | 0.98% | 5% | ✅ |

## ④ 结果图

**无图，理由**：本单为纯审计/文档核验任务（交差核验，非重做），无场量计算、无求解器运行，
不产生云图/比较曲线；全部关键数字以表格程序化注入（来源：psql 只读 + 独立复算 stdout）。

## ⑤ 注意点（坑/局限/适用范围）

1. **裁判带缺失**：KBM-SCHEMA-W1 在 tensor_benchmark_cases 无注册行——「基准裁判」按定义不可达 L4；
   demo 里的 ref/got 是管道**输入样本**（文献引文），不是注册基准的 got。
2. **报告欠账**：m25102 的 tensor_reports 行为 0（report_owed=true, report_id=NULL）——六要素报告从未发布，
   按报告纪律属欠账（本审计单已补发本核验报告，但原单六要素报告仍缺）。
3. **evidence 目录缺**：run_manifest 声明 extract/evidence/ 目录，但仓库只提交了 claims/ 与 provenance/。
4. **gate 格式坑**：maturity_gate 机器复核对 impl_files/entry/run_artifacts/external_anchor 做**纯路径**
   存在性检查（file:line 后缀/CLI 串会判缺失降级）——evidence 已按通过先例（verdict#929）格式落表。
5. 判级适用性：L2 判定基于「独立功能实现」实质（输入→计算→输出+40 测试+可复现 demo），
   与交付规模无关。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 关键量 | 基准 | 误差 | <3%？ |
|---|---|---|---|
| 抽样一致率 | ≥80%（总账判据，非误差带） | 83.3%（达标余量 3.3pp） | 不适用（达标判据非误差） |
| demo Ct@Fr0.25 | 0.00325（文献引，未注册基准） | 0.92% | ✅ <3%（但基准未注册，仅样本级） |
| demo Ct@Fr0.35 | 0.00408（文献引，未注册基准） | 0.98% | ✅ <3%（同上） |

**无注册基准声明**：tensor_benchmark_cases 对 KBM-SCHEMA-W1 为 0 行，故不存在「注册基准 vs got」的
容差裁判；上表 ref 为 demo 输入内嵌文献引文，误差数字可复算但**不构成 L4 基准验证**。

## 判级结论

**L2（独立功能实现）**：kbm_extract.py 543 行真实管道（输入=源报告+LLM 输出 JSON → 计算=引文/数值
核验+schema 校验 → 输出=5 张 tkc: claim 卡+provenance+manifest），40/40 测试独立复跑绿，repro_cmd
独立重放 exit 0 且 manifest 逐字段复现。
**非 L3**：0 集成调用方（独立模块，无主求解器/平台侧消费者）。
**非 L4**：裁判带未注册（0 行）；demo ref-vs-got 为样本输入数据。

落表：tensor_maturity_verdicts id=934（repo=TensorDG, scope='m25102 KBM-SCHEMA-W1', level=2,
verdict_by=board-audit, gate_state=pending→待 gate 周期裁定；离线 judge 模拟 gate_level=2）。
