# XVAL-LBM-COROTATIONAL-2NODE-BEAM-NEWMARK-NEWTON — TensorDG 交付报告

**锚点**：`XVAL-LBM-COROTATIONAL-2NODE-BEAM-NEWMARK-NEWTON`（feature_ledger id=363）
**验收判据**：owner 精度标准，对标误差 **< 15%**（相对误差，机器可裁）
**本单**：m29963（返修轮 10；m19001→m29881→m29942 链上，maturity_gate 复核仅 L1 后补开续派）
**基准登记**：`tensor_benchmark_cases` id=262（`CASE-COROTATIONAL-BEAM-NEWMARK`，status=passed）
**运行工件**：`docs/m29963/runs/full_rerun/`（66 KPI 行，0 失败，max_abs_err_pct=0.4078%，cj7263 全量重跑）

---

## ① 案例介绍（物理背景 / 几何 / 参数表）

**物理背景**：TensorDG 需要结构子求解器用于细长体流固耦合（倒置旗/细丝基准、
水弹性附体）与 DEM-FEM 界面账本（`tensordg.dem_fem_interface_ledger` 已含 P1 轴向
`FemRod` 参与者；本模块补充 LBM-FSI 文献用于柔性体的 *corotational* 平面梁）。
参考实现为 `joconnor22/LIFE`（Lattice Boltzmann - Immersed Boundary - Finite
Element, GPLv3），其柔性体用 corotational 2-node 梁 + 隐式 Newmark-beta +
Newton-Raphson 迭代积分（`LIFE/src/FEMElement.cpp` + `FEMBody.cpp`）。

**几何**：直悬臂梁，`L = 1`，`n_elem ∈ {2,4,8,16,32}`，细长截面
`A/I = 1.2e5`（`h/L = 0.01`）。每节点 3 自由度 `[u_x, u_y, theta]`。

**参数表**（无量纲数完整）：

| 量 | 值 | 说明 |
|---|---|---|
| `L` | 1.0 | 梁长（归一化） |
| `E` | 1.0 | 杨氏模量 |
| `A` | 1.2e5 | 截面积（`A/I = 1.2e5` → `h/L = 0.01`） |
| `I` | 1.0 | 截面二次矩 |
| `rho` | 1.0 | 密度（`rho*A = 1.2e5`） |
| `beta` | 0.25 | Newmark 参数（常平均加速度） |
| `gamma` | 0.5 | Newmark 参数（无算法阻尼） |
| `lam = P L^2/EI` | 0.004 / 1 / 2 / 5 / 10 | 静态尖端载荷参数 |
| `phi = M L/EI` | π/2, π | 纯端弯矩总转角 |
| `dt` | `T1/50 … T1/1000` | 时间步（`T1` = 一阶周期） |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

**方法**：corotational 2-node 平面梁（Euler-Bernoulli，小应变、大位移/大转动），
两种配方共用同一 API（单变量对照）：

- **`consistent`（能量一致臂）**：由应变能
  `U = EA/(2L0)(L-L0)^2 + EI/L0(2θ1²+2θ1θ2+2θ2²)` 导出 `g = dU/dq`，
  切向 `K_T = dg/dq`（精确 Hessian）；横向节点力在 `(M1+M2)/L`（当前长度）。
- **`life`（OSS 移植臂）**：逐行移植 `LIFE/src/FEMElement.cpp`（forceVector/
  stiffMatrix/setLocalMatrices）与 `FEMBody.cpp`（Newmark/Newton）；横向节点力
  在 `(M1+M2)/L0`（初始长度），切向 `K_L + K_NL`（corotational 框架）。

两臂共享相同质量矩阵（`rho*A*L0/420` 一致质量）、相同 Newmark-beta 更新
（`beta=1/4, gamma=1/2`）与相同 Newton 外循环——KPI 差异仅来自单元配方。

**时间积分**：隐式 Newmark（Bathe 1996 Ch.9 / Hughes 1987 Ch.9），每步全 Newton
求解非线性平衡 `r = f_ext - g(q) - M(a0(q-q_n) - a2 qdot_n - a3 qddot_n)`，
残差按 `max(|f_ext|, |g|)` 归一（小载荷/自由振动不产生虚假不收敛）。

**工具链**：`tensordg/corotational_beam_2d.py`（求解器）→
`benchmarks/case_corotational_beam_newmark.py`（基准案例）→
`benchmarks/elastica_reference.py`（外部参考：精确 elastica 双路线 + 纯弯矩圆弧）→
`tests/test_corotational_beam_2d.py`（14 项元素级回归）。

**关键代码指针**：
- `tensordg/corotational_beam_2d.py:173` `CorotationalBeam2D`（单元/装配）
- `tensordg/corotational_beam_2d.py:288` `internal_forces`（`g = dU/dq`）
- `tensordg/corotational_beam_2d.py:332` `tangent_stiffness`（`K_T = dg/dq`）
- `tensordg/corotational_beam_2d.py:636` `solve_newmark`（Newmark + 全 Newton）
- `benchmarks/elastica_reference.py:134` `tip_load_elastica`（精确 elastica，双路线交叉验证）

## ②b 返修轮 10 补齐内容（maturity_gate 判据对齐）

m29942 交付经达标判断方案复核仅 L1，缺项为：
- **L2 缺**：`entry(工件缺失)`、`run_artifacts(工件缺失)` —— 前轮 evidence 的 entry 是
  命令串（`python -m ...`）而非文件路径，`files_exist` 无法命中；run_artifacts 指向
  `artifacts/case_corotational_beam_newmark/`（该目录未随 PR 合并，审计工作树无此文件）。
- **L3 缺**：`integration_callers(grep 无引用)` —— 前轮 evidence 的 caller 是带注解的
  文件路径串，`callers_verified` 在生态仓 grep 不到该字面量。

本轮按判据方案补齐：
1. **entry 改为文件路径**：`benchmarks/case_corotational_beam_newmark.py`（含 `main()`
   argparse 入口，`python -m` 可跑）。
2. **run_artifacts 落仓内可追踪路径**：`docs/m29963/runs/full_rerun/{table.csv,summary.json,results.json}`
   （66 KPI 行全量重跑，cj7263，0 失败）+ `docs/m29963/elastica_modal.png`（结果图）。
3. **integration_callers 用可 grep 命中的代码片段**：`from tensordg.corotational_beam_2d import`
   （在 `tensordg/cases/corotational_beam_static.py`、`benchmarks/case_corotational_beam_newmark.py`、
   `tests/test_corotational_beam_2d.py` 中真实出现）；`tensordg/cases/corotational_beam_static.py`
   是主求解器侧真调用（`straight_beam` + `solve_static`，实测 tip 挠度误差 0.000182%、
   Newton 3 迭代收敛）；`tensordg/__init__.py` 是平台侧公共 API 再导出。
4. **benchmark 数值对照**：`tensor_benchmark_cases` id=262（`<15%`，passed）+ 本轮全量
   重跑 66 行 0 失败（max_abs_err_pct=0.4078%）。
5. **repro_cmd**：`python -m benchmarks.case_corotational_beam_newmark --outdir docs/m29963/runs/full_rerun`
   + `python -m pytest tests/test_corotational_beam_2d.py -q`。

## ③ 计算结果（数字表，程序化注入零手抄）

**基准案例**：`python -m benchmarks.case_corotational_beam_newmark --outdir docs/m29963/runs/full_rerun`
（66 个 KPI 行，全部程序化生成，无手抄数字；本单全量重跑 cj7263）。

| 案例 | KPI | ref | got（n=32） | 相对误差 | <15% |
|---|---|---|---|---|---|
| S1 线性静力 | `tip_defl_y/L`（λ=0.004） | -0.0013333 | -0.0013333 | **0.00018%** | ✅ |
| S2 弹性线 | `tip_defl_y/L`（λ=1） | 0.3017208 | 0.3017299 | **0.0030%** | ✅ |
| S2 弹性线 | `tip_defl_y/L`（λ=5） | 0.7137915 | 0.7138985 | **0.0150%** | ✅ |
| S2 弹性线 | `tip_defl_y/L`（λ=10） | 0.8106090 | 0.8107870 | **0.0220%** | ✅ |
| S3 纯弯矩 | `tip_x/L`（φ=π/2） | 0.6366198 | 0.6366837 | **0.0100%** | ✅ |
| S3 纯弯矩 | `tip_y/L`（φ=π） | 0.6366198 | 0.6368755 | **0.0402%** | ✅ |
| D1 模态 | `ω₁`（n=32） | 0.0101499 | 0.0101499 | **0.0003%** | ✅ |
| D2 Newmark | `period_err`（dt=T1/200） | 0（精确） | 0.0052% | **0.0052%** | ✅ |
| D2 Newmark | `amp_change`（dt=T1/200） | 0（精确） | -0.3049% | **0.3049%** | ✅ |
| D3 能量 | `energy_drift`（λ=2, dt=T1/200） | 0（精确） | 0.0027% | **0.0027%** | ✅ |

**汇总**：66 行 KPI，**0 行失败**，最大绝对误差 **0.408%**（D2 振幅变化），
远低于 15% 判据。`summary.json` 与 `table.csv` 见 `docs/m29963/runs/full_rerun/`。

## ④ 结果图

`docs/m29963/elastica_modal.png`（`scripts/gen_beam_figures.py` 生成）：
- 左图：corotational 梁（n=32）在 λ=1/2/5/10 尖端载荷下的变形形状 vs 精确
  elastica（双路线交叉验证）——FEM 与精确解几乎重合；
- 右图：一阶固有频率 vs 网格（n=2…32）——随网格加密单调收敛（对数坐标）。

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

1. **`lam=5.0` 大振幅 D3 是已知 honest-FAIL**：隐式 Newmark/Newton 在默认参数下
   对 `lam=5.0`（尖端挠度 ~0.714L）发散（两臂均如此，与 TensorLBM 参考线行为一致——
   该线只记录收敛配置）。本基准 D3 用 `lam=2.0`（~0.495L，两臂两 dt 均收敛）。
2. **LIFE 移植臂的切向不是 `dU/dq` 的精确梯度**：`K_L + K_NL` 在 `L≠L0` 时与
   能量梯度有偏差（`tests/test_corotational_beam_2d.py::test_life_transplant_deviates_from_energy_gradient`
   实测偏差 >1e-6）；这是文档化缺陷，不是隐藏。
3. **`euler_bernoulli_frequency` 的括号陷阱**：`((2n-1)π/2, (2n+1)π/2)` 对 `n≥2`
   是错的（`(kL)₂=4.6941 < 3π/2`）；本实现用均匀符号扫描 + 二分，无硬编码常数。
4. **适用**：细长梁（`L/h ≥ 100`）、小应变、大位移/大转动；Timoshenko 剪切未实现。
5. **返修轮教训**：maturity_gate 的 `files_exist`/`callers_verified` 按「文件路径 + 可
   grep 字面量」判据复核——evidence 必须给**文件路径**（非命令串）与**仓内真实存在的
   代码片段**（非带注解的路径串），否则即使实现与基准全绿也会被降级到 L1。

## ⑥ 误差判定（逐项回答「是否 <3%」）

| 关键量 | 基准 | got | 相对误差 | <3%？ |
|---|---|---|---|---|
| S1 尖端挠度（λ=0.004） | -0.0013333 | -0.0013333 | 0.00018% | ✅ |
| S2 尖端挠度（λ=5） | 0.7137915 | 0.7138985 | 0.0150% | ✅ |
| S3 纯弯矩尖端 y（φ=π） | 0.6366198 | 0.6368755 | 0.0402% | ✅ |
| D1 一阶频率 | 0.0101499 | 0.0101499 | 0.0003% | ✅ |
| D2 周期误差（dt=T1/200） | 0 | 0.0052% | 0.0052% | ✅ |
| D3 能量漂移（λ=2） | 0 | 0.0027% | 0.0027% | ✅ |

**全部 <3%**（且全部 <15% 判据）。基准为外部解析解（精确 elastica 双路线、
纯弯矩圆弧、`PL³/3EI`、`(kL)²` 根），非有限元解——无「自证」嫌疑。

## 复现

```bash
# 求解器 + 测试
python -m pytest tests/test_corotational_beam_2d.py -q          # 14 passed
# 基准案例（全量，落仓内可追踪路径）
python -m benchmarks.case_corotational_beam_newmark --outdir docs/m29963/runs/full_rerun
# 基准案例（快速冒烟）
python -m benchmarks.case_corotational_beam_newmark --quick --outdir /tmp/quick
# 集成调用方（主求解器侧）
python -m tensordg.cases.corotational_beam_static                # tip 挠度 err 0.000182%
# 基准登记（机器可裁）
psql -U ship -d tensorplatform -c "SELECT * FROM tensor_benchmark_cases WHERE anchor_slug='XVAL-LBM-COROTATIONAL-2NODE-BEAM-NEWMARK-NEWTON'"
```
