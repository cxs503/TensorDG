# m29186 返修轮1：FEAT-OSS-INVENTORY-LBM 交付自洽化（L1→L2/L3/L4 证据补齐）

## ① 案例介绍（返修对象）

m21437（TensorDG，2026-11-15 经 PR#537 合并，commit 9f10e022）交付「LBM 开源实现方式集」
（FEAT-OSS-INVENTORY-LBM 波 2）：把 `oss_solutions` 全量快照按 **96 个 LBM 功能点** 归集为
**162 条**可检索方式集条目（24 仓 / 159 条文件:行指针），落库注入 PANORAMA 每单可见面。

maturity_gate 自动裁定仅 L1，缺口（与 m29075 交差审计一致）：
- **run_artifacts 缺失**：`artifacts/oss_solutions_lbm/`（source_rows.json / source_inventory.json /
  insert.sql 快照）按「artifacts/ 不上 GitHub」规约未随仓推送 → 全新克隆下 3/13 测试
  FileNotFoundError 红，`--check` 不可复现；
- **benchmark 缺失**：`tensor_benchmark_cases` 无 `anchor_slug='FEAT-OSS-INVENTORY-LBM'` 行；
- **integration 未接平台计算路径**：集成=一次性知识表 INSERT，无 CI/平台侧真调用。

本单（m29186）= 返修轮 1：把交付做成**推送仓内自洽、机器可复核**，不重做归集内容
（162 条条目与 m21437 逐字一致，见 §③ 再生一致性）。

## ② 怎么做的（返修四件套）

1. **快照入仓（run_artifacts 补齐）**：`tools/build_oss_solutions_lbm.py` 的源快照与 SQL 注入
   从 `artifacts/` 迁到**跟踪路径** `docs/`：
   - `docs/oss_solutions_lbm_source_rows.json`（`oss_solutions` 全量 458 行，sha256 入册）
   - `docs/oss_solutions_lbm_source_inventory.json`（`oss_inventory` 33 仓）
   - `docs/oss_solutions_lbm_insert.sql`（feature_slug=FEAT-OSS-INVENTORY-LBM 注入）
   仅指针探测（网络依赖、可选）留在 `artifacts/`。`--dump` 重跑后注册表 provenance 指向新路径。
2. **选区消歧（防重跑漂移）**：`tools/oss_solutions_lbm_taxonomy.py` 的 LBM-FP-38 选择器
   `(lssfau/lbmpy, "sparse-list-based-aos-lbm")` 在 458 行全量下命中 2 行（原 NEW 行 + 后加的
   XVAL 行），补 `slug_sub="NEW:稀疏"` 消歧 → 重跑后 162 条条目与 m21437 **逐字一致**（0 差异）。
3. **测试全绿（L1 tests 补齐）**：`tests/test_oss_solutions_lbm_registry.py` 路径常量改指
   `docs/` 快照 → 13/13 passed（0.18s），`--check` exit 0（registry/MD/SQL 无漂移）。
4. **基准注册（L4 benchmark）**：`tensor_benchmark_cases` 落
   `anchor_slug='FEAT-OSS-INVENTORY-LBM'`，case=`registry_scale_acceptance`，
   ref=feature_ledger 验收门槛（≥40 功能点 / ≥40 条 / ≥24 仓），got=注册表实测（96/162/24），
   status=passed（由 pytest 规模断言机器复核，非自声明）。
5. **平台侧集成（L3 integration_callers）**：`.github/workflows/tests.yml` 增
   `python tools/build_oss_solutions_lbm.py --check` 步骤——每次 push/PR 由平台 CI 重派生
   registry/MD/SQL 并防漂移（无需 live DB，快照已入仓）；`publish_oss_solutions_lbm.py`
   为平台 API 真调用（report_id=26565）。

## ③ 计算结果（程序化注入，零手抄）

| 指标 | m21437 声称 | 本返修独立复算 | 一致 |
|---|---|---|---|
| 功能点数 | 96 | 96 | 是 |
| 条目数 | 162 | 162 | 是 |
| 覆盖仓数 | 24 | 24 | 是 |
| 文件:行指针 | 159 | 159 | 是 |
| 迁移级别 direct/adapt/reference/none/unlabelled | 45/67/47/1/2 | 45/67/47/1/2 | 是 |
| 源快照行数 | 294（旧） | 458（当前 DB 全量） | 重跑后更新 |
| pytest 13 项 | 10 passed/3 failed（artifacts 未推送） | **13 passed**（0.18s） | 修复 |
| `--check` | 依赖未推送快照 | **exit 0**（无漂移） | 修复 |
| tensor_benchmark_cases | 0 行 | **1 行**（id=201, passed） | 新增 |
| CI 集成 | 无 | tests.yml 增 `--check` 步骤 | 新增 |

## ④ 结果图

无新图。理由：本单为**交付自洽化返修**（路径迁移 + 测试修复 + 基准注册），不产生新场量或
收敛曲线；锚点本身的分类统计图（lbm_oss_category_migration.png / lbm_oss_coverage.png）已由
`publish_oss_solutions_lbm.py` 在 report_id=26565 内嵌发布。

## ⑤ 注意点 / 局限

1. **指针实测仍 not_run**：162 条 `path:line` 指针未做浅克隆回读（本机 `github.com` 出网被重置，
   `git ls-remote` 超时）。探测工具与输入已就绪（`tools/probe_oss_pointers.py` +
   `--probe-list`），须在有网计算节点补跑；**未运行不等于通过**，不因返修而粉饰。
2. **快照是搬运不是重写**：条目文本（method/files/transfer）逐字取自 `oss_solutions` 源行，
   本单不保证源行摘录本身的语义正确性——这是归集任务的固有边界。
3. **9 个无盘点条目仓**（openLB/XLB 等）的代码级盘点仍是欠账，属后续波次，不在本单。
4. 返修只动交付面（路径/测试/CI/基准），未改任何归集语义；162 条条目与 m21437 逐字一致。

## ⑥ 误差判定

本任务（盘点/归集）**无物理量基准**（无解析解/文献参考值可对标），故按**机械可验指标**逐项判定，
并把锚点量化验收注册为 `tensor_benchmark_cases` 基准 case（ref vs got）：

| 指标 | 目标（ref） | 实测（got） | 是否达标 |
|---|---|---|---|
| 功能点数 | ≥40 | 96 | 是 |
| 条目数 | ≥40 | 162 | 是 |
| 覆盖项目数 | ≥24 | 24 | 是 |
| 每条目带文件指针 | 100% | 100%（162/162） | 是 |
| 每条目带迁移评估 | 100% | 100%（构建强制非空） | 是 |
| 再生确定性 | 逐字节一致 | `--check` exit 0 + pytest 再生断言 | 是 |
| 行号指针实测命中 | 高覆盖 | **not_run**（本机无外网） | 未知（如实标注） |

**结论**：返修把 m21437 交付从「推送仓内 3/13 测试红、无基准、无 CI 集成」提升为
「13/13 全绿 + `--check` 可复现 + 基准 case 已注册 + CI 平台侧集成」——L2（独立功能）证据齐，
L3（平台侧集成）与 L4（基准 + repro）已补；唯一未满足项=指针实测（not_run，非通过）。

## 复现命令（repro_cmd）

```bash
# 全新克隆（无需 live DB，快照已入仓）
cd <repo>
python3 -m pytest tests/test_oss_solutions_lbm_registry.py -q   # 13 passed
python3 tools/build_oss_solutions_lbm.py --check                # exit 0, 无漂移
# 刷新快照（需平台 DB，仅当 oss_solutions 变更时）
python3 tools/build_oss_solutions_lbm.py --dump && python3 tools/build_oss_solutions_lbm.py
```
