# m30556 交接单（BENCH-DG-NS-MMS-2D-EOC 求解器修正 R1）

状态：honest-FAIL（fail_stage = root_cause_analysis，未开始诊断即被预算截断）

## 本轮已完成
- `git merge --no-edit agent/m30506` 成功（merge commit d8244094），上轮全部工件已入本工作树：
  benchmarks/DG-NS-MMS-2D-EOC/{case.json,run.py,run_case.py,combine.py,shards/,results.json,verdict.json,convergence.png,error_field_finest.png}
- 未改任何求解器/案例代码，未改参考值/容差/测试。

## 上轮失败画像（m30506 verdict，tolerance rel_tol=0.1 对 EOC_u/v/p）
| 量 | P1 (期望2) | P2 (期望3) | P3 (期望4) |
|---|---|---|---|
| EOC_u | 2.26 / 2.13 ✓ | 3.12 ✓ | 3.98 ✓ |
| EOC_v | 2.25 / 2.12 ✓ | 3.07 ✓ | 3.95 ✓ |
| EOC_p | 1.99 / 1.996 ✓ | **2.564 ✗ (rel_err 0.145)** | 3.855 ✓ |

唯一超标项：P2 压力 EOC=2.564（rel_err 0.1452 > 0.1）。
网格梯：P1=[8,16,32]，P2=[8,16]，P3=[8,16]（P2/P3 仅两级，EOC 由两点估计）。

## 下轮诊断建议（按性价比排序）
1. 复现：`PYTHONPATH=. python3 benchmarks/DG-NS-MMS-2D-EOC/run_case.py --degree 2 --ncells 8` 与 `--ncells 16`（fresh process，shard 模式），确认 2.564 可复现。
2. 重点怀疑 P2 压力恢复路径：p 从守恒态恢复（tensordg/ns_dg_2d.py），检查 P2 下压力恢复/重构算子是否有阶次相关缺陷（P1/P3 正常而 P2 掉阶，指向 P2 特有的恢复或通量实现问题，而非全局时间步/源项问题——源项已独立中心差分交叉验证过）。
3. 备选：P2 梯扩到三级 [8,16,32] 看 EOC 是否回升（若 16→32 段恢复 3 阶，则是粗网格前渐近污染而非求解器 bug）。
4. 回归测试要求：修前失败、修后通过，落 tests/；禁止改参考值/放宽容差/改测试凑过。

## 复现命令（上轮）
PYTHONPATH=. python3 benchmarks/DG-NS-MMS-2D-EOC/combine.py
（shard 模式：run_case.py --degree D --ncells N 逐级 fresh process，combine.py 组装 EOC+verdict）
