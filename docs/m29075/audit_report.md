# m21437 交差审计：FEAT-OSS-INVENTORY-LBM（LBM 开源实现方式集）判级 L2

## ① 案例介绍（审计对象）

m21437（TensorDG，succeeded，2026-11-15 经 PR#537 合并，commit 9f10e022）：把 LBM 域 24+ 开源项目的
代码级盘点条目（源表 oss_solutions 294 行 / oss_inventory 33 仓）按 **96 个 LBM 功能点** 归集为
可检索的「实现方式集」，落库注入 PANORAMA 每单可见面。本单（m29075）= 交差核验，非重做：
逐项核验收三件套（run_artifacts / benchmark ref-vs-got / repro_cmd），按 L0-L5 判级并落
tensor_maturity_verdicts。

| 项 | 值 |
|---|---|
| 审计对象 | m21437（TensorDG，succeeded） |
| 锚点 | FEAT-OSS-INVENTORY-LBM（feature_ledger: in_progress） |
| 合并身份 | commit 9f10e022，Merge #537 via merge-master，2026-11-15 |
| 审计工作树 | m29075（TensorDG main 检出，b7f482a0） |

## ② 怎么做的（审计方法）

1. **产物在仓核验**：在 main 检出中确认 6 个交付文件全部存在（tools/build_oss_solutions_lbm.py、
   tools/oss_solutions_lbm_taxonomy.py、tools/probe_oss_pointers.py、docs/oss_solutions_lbm_registry.json、
   docs/OSS-SOLUTIONS-LBM.md、tests/test_oss_solutions_lbm_registry.py）。
2. **注册表独立复算**：直接解析 registry JSON 重数功能点/条目/迁移级别/指针探测状态，与报告③节对照。
3. **DB 注入实测**：psql 直查 oss_solutions（feature_slug 过滤）与 tensor_benchmark_cases（anchor 过滤）。
4. **测试独立复跑**：在 main 检出跑 pytest 13 项，记录通过/失败与失败根因。
5. **判级**：按 L0-L5 判据（级别=功能实质）裁定，evidence 全键落 tensor_maturity_verdicts（verdict_by=board-audit）。

## ③ 计算结果（程序化注入，零手抄）

| 指标 | 报告声称 | 独立复算 | 一致 |
|---|---|---|---|
| 功能点数 | 96 | 96 | 是 |
| 条目数 | 162 | 162 | 是 |
| 迁移级别 direct/adapt/reference/none/unlabelled | 45/67/47/1/2 | 45/67/47/1/2 | 是 |
| oss_solutions 在库行数/仓数 | 162/24 | 162/24 | 是 |
| 行号指针实测（pointer_probe） | not_run | 162/162 条为 null（从未探测） | 与报告一致（not_run 属实） |
| pytest 13 项 | 全绿（原工作树） | 3 failed, 10 passed, 1 warning in 0.32s | 见⑤ |
| tensor_benchmark_cases 锚点行数 | （报告未声称） | 0 | 无基准 case |
| 判级落表 | — | verdict id/level/gate = 933 / 2 / pending | 已落 |

## ④ 结果图

无图。理由：本单为**纯审计/后端核验任务**（读 DB、复跑测试、落 verdict 表），不产生场量或收敛曲线；
被审计对象 m21437 本身是代码级盘点（知识工件），其报告④节的分类统计图属原单产物，本审计不重绘。

## ⑤ 注意点 / 局限

1. **3/13 测试在推送仓内红**：test_entries_are_verbatim_copies_of_source_rows、
   test_sql_injection_artifact_matches_entry_count、test_regeneration_is_deterministic 均因
   `artifacts/oss_solutions_lbm/`（source_rows.json / insert.sql 快照）未随仓推送 GitHub 而
   FileNotFoundError。属**可复现性缺口**（artifacts/ 按规约不上 GitHub），非数据错误；
   10 项结构性断言（规模/选择器唯一/指针格式/迁移枚举/统计自洽/MD 六段）全绿。
2. **指针实测 not_run 属实**：162 条条目 pointer_probe 全为 null，上游 path:line 指针从未被
   浅克隆回读验证——报告⑤节已如实声明，本审计确认未粉饰。
3. **m21437 原工作树已清理**（/root/tp-agent/work/m21437 不存在），artifacts 快照不可二次复核，
   逐字一致性只能依赖原单构建时的 --check 与 sha256 入册（provenance 段）。
4. 审计范围限于 m21437 交付面；9 个无盘点条目仓（openLB/XLB 等）的欠账属后续波次，不在本单。

## ⑥ 误差判定

本任务（审计）与被审计任务（盘点）均**无物理量基准**：tensor_benchmark_cases 中
anchor_slug='FEAT-OSS-INVENTORY-LBM' 行数为 0，故「关键量 vs 基准误差 <3%」不适用（N/A），
原因=盘点类任务无解析解/文献参考值可对标，报告⑥节已按机械可验指标（规模/指针完备度/再生确定性）
逐项判定并如实标注 not_run 项。审计侧误差判定以**独立复算 vs 报告声称**为准：上表 7 项声称值
全部复算一致（0 项偏差），唯一差异=pytest 3 项红（根因=artifacts 未推送，见⑤.1，非数值失实）。

**判级结论：L2（独立功能实现）**。依据：真实构建管线（输入=DB 快照 → 计算=归集/逐字提取 →
输出=registry/MD/SQL，入口 tools/build_oss_solutions_lbm.py:471）+ 13 项单测 + DB 注入实测在库
（162 行/24 仓）。不判 L3：集成=一次性知识表 INSERT，未接主求解器/平台计算路径。不判 L4：
无基准 case，指针实测 not_run。
