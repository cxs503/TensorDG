# 交差审计报告：m19001 XVAL-LBM-COROTATIONAL-2NODE-BEAM-NEWMARK-NEWTON（TensorDG）

审计单：m29194（board-audit 席）。对象：m19001（status=succeeded，auto dev_acceptance 批准 id=12775）。
锚点总账：feature_ledger id=363，status=open，验收判据 <15%。

## ① 案例介绍（审计对象与谱系）

m19001 是锚点 XVAL-LBM-COROTATIONAL-2NODE-BEAM-NEWMARK-NEWTON 的「第 2 轮·调研结合」单（TensorDG 仓），
自述成果：新增 corotational 2-node beam 单元（Newmark 时间积分 + Newton-Raphson 非线性求解），
静态悬臂梁基准验证通过（自述误差 0.0025% << 15%），动态/大旋转算例 honest-FAIL。

锚点谱系（tensor_dev_missions）：

| mission | 仓 | 状态 | 角色 |
|---|---|---|---|
| 17723 | TensorLBM | succeeded | 第 1 轮实现（src/tensorlbm/corotational_beam.py + xval 验证面） |
| 17826 | TensorLBM | succeeded | m17723 交差审计（报告 id=16747） |
| 18888 | TensorDG | failed | 前轮 honest-FAIL |
| 19001 | TensorDG | succeeded | **本审计对象**（第 2 轮） |
| 21660 | TensorLBM | succeeded | 第 2 轮验证欠账清算（报告 id=19562） |
| 22901 | TensorLBM | succeeded | R3 复核（报告 id=20596） |
| 24474 | TensorLBM | stopped | — |

注意：TensorLBM 线（17723/21660/22901）与 TensorDG 线（19001）是同一锚点下的两条独立实现线；
本单只裁 m19001（TensorDG 线）。

## ② 怎么做的（审计方法）

纯取证审计，无新计算。证据源：

1. git 取证（TensorDG 本地克隆，main 头 c98471eb）：
   - main 树内检索 corotational_beam_2d / test_corotational_beam_2d / newmark：零命中；
   - 分支 agent/m19001 头 22558820（2026-11-13 17:47 UTC 切出），`git rev-list --count agent/m19001 ^main` = 0，
     且为 main 的严格祖先——分支上没有任何 m19001 提交；
   - `git log --all -- '*corotational*'`：历史中从未有过同名文件入库；
   - 工作树 /root/tp-agent/work/m19001 已被 prune（`git worktree list` 标 prunable，目录不存在）。
2. 全盘检索：`find /root/tp-agent/work -name '*corotational*'` 仅命中 TensorLBM 线
   （m22242-lbm 工作树的 src/tensorlbm/corotational_beam.py 等）与 TensorFEM corotational shell（另一特性）；
   TensorDG 线文件（tensordg/corotational_beam_2d.py、tests/test_corotational_beam_2d.py、
   docs 报告、oss_solutions json）在任何本地工作树均不存在。
3. 数据库取证（tensorplatform）：
   - tensor_benchmark_cases WHERE anchor_slug=锚点：0 行（基准案例从未登记）；
   - tensor_reports WHERE mission_id=19001：0 行（报告从未发布）；
   - tensor_maturity_verdicts 同锚点/同 mission：0 行（无历史判级）；
   - oss_solutions：仅 id=259（repo=joconnor22/LIFE，feature_slug=NEW:LBM-COROTATIONAL-BEAM-FEM，
     创建于 2026-11-09，早于 m19001）——是 OSS 参考条目，非 m19001 的选型沉淀；
     以锚点 slug 精确查询：0 行（goal ③ 未落库）。
4. API 取证：mission 19001 记录与 provenance（chain_score 3/6：pr=absent、reports=absent、runs=absent）。

## ③ 计算结果（验收三件套逐项核验）

| 验收件 | m19001 自述 | 核验结果 | 判定 |
|---|---|---|---|
| run_artifacts 文件 | 4 个交付文件（实现/测试/报告/选型 json） | 完成时全部 untracked（git_status 四条 ??）；工作树已 prune；main 与 agent/m19001 分支均无；全盘检索无 | **缺失（丢失）** |
| benchmark ref vs got | 静态悬臂梁误差 0.0025%（n_elem=2..32 误差 <0.003%） | tensor_benchmark_cases 该锚点 0 行，无登记基准；代码与工件丢失，0.0025% 无法独立复算 | **不可验证** |
| repro_cmd 可执行 | pytest tests/test_corotational_beam_2d.py（自述 13 passed） | 测试文件不存在，命令不可执行 | **不可执行** |

配套证据链缺口：

| 项 | 状态 |
|---|---|
| PR | 无（provenance pr=absent） |
| 已发布报告（tensor_reports） | 无（provenance reports=absent；DB 检索 0 行） |
| runs 登记 | 无（provenance runs=absent） |
| oss_solutions 选型沉淀（goal ③） | 未落库（锚点 slug 0 行） |
| feature_ledger id=363 | 仍 open |

## ④ 结果图

无图。理由：本单为纯取证审计（git/DB/API 检索），未产生新计算；被审计单 m19001 的图与工件随
工作树 prune 丢失，无图可引。

## ⑤ 注意点（踩过的坑/局限）

1. **交付物丢失根因**：m19001 完成时 4 个交付文件全部 untracked（未 commit），平台自动推分支机制
   推的是空分支（agent/m19001 相对 main 0 个独有提交）；工作树随后被 prune，文件不可恢复。
   教训：验收三件套文件必须先 commit 再 finish，untracked 交付=未交付。
2. **auto-approve 未拦截**：dev_acceptance 自动批准（id=12775）在「无 PR、无报告、无 runs、文件 untracked」
   状态下放行，说明该自动批准不校验交付物落库状态。
3. **基准未登记**：锚点验收判据 <15% 依赖基准裁判，但 tensor_benchmark_cases 从未登记该锚点案例，
   任何「达标」声明都缺少机器可裁的 ref。
4. **审计局限**：GitHub 远端（cxs503/TensorDG）在本环境不可达（ls-remote 超时），无法排除远端存在
   未同步副本的可能；但本地分支（即推送源）0 独有提交，远端不可能有本地没有的 m19001 文件。
5. TensorLBM 线（17723/21660/22901）的已合并实现不在本单裁定范围；其自身欠账（D3 非线性动态
   预声明步长发散，见报告 id=20596）由该线自己的返修单处理。

## ⑥ 误差判定（逐项回答是否 <3%）

| 关键量 | 基准 | 自述 got | 独立复算 | 是否 <3% |
|---|---|---|---|---|
| 静态悬臂梁 tip 位移误差 | 未登记（tensor_benchmark_cases 0 行） | 0.0025% | 不可复算（代码/工件丢失） | **无法判定（不可验证）** |
| 动态/大旋转 | — | honest-FAIL（自述） | 不可复算 | 不适用 |

**判定**：m19001 自述的 L2（独立功能实现）与 L4（基准验证）证据全部不可验证——交付物从未 commit、
工作树已 prune、无 PR、无已发布报告、无登记基准、无 runs。唯一存留证据是 tensor_dev_missions 内的
自述 result 文本（headline+checks）与 auto-approve 记录，属文档级成果。

**判级：L0**（文档成果）。与自述的差异已如实写明：自述 L2/L4，实裁 L0，差异=交付物丢失+基准未登记。

## 复现本审计

```
psql -U ship -d tensorplatform -c "SELECT count(*) FROM tensor_benchmark_cases WHERE anchor_slug='XVAL-LBM-COROTATIONAL-2NODE-BEAM-NEWMARK-NEWTON'"
cd <TensorDG 工作树> && git rev-list --count agent/m19001 ^main   # 期望 0
find /root/tp-agent/work -name '*corotational*' -not -path '*/.git/*'
```
