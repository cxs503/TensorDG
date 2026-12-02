# 交差审计：m22735 FEAT-ASSET-PROPS-DB（物性数据库 v1 · TensorDG）

- 审计任务：m29147（board-audit，adversarial-review）
- 被审对象：m22735（FEAT-ASSET-PROPS-DB·物性数据库 v1，已 succeeded）
- 审计日期：2026-12-02
- 方法：独立取证（读 result/报告/工作树）+ 独立复算（跑测试/CLI/样例）+ 平台基准裁判对照

## 一、取证与独立复算（非自述，全部实测）

### 1.1 交付物三件套核验

| 交付物 | 声称 | 实测 | 结论 |
|---|---|---|---|
| 代码 | `tensordg/props/{__init__,schema,db,units,cli,__main__}.py` | 文件存在，db.py 463 行 / schema.py 175 行 / units.py 131 行 / cli.py 181 行，非占位实现 | ✅ REAL |
| 数据 | 5 个 JSON（water/air/ice/sediment/structural） | 16 物质 / 5 类 / 125 行带 provenance；`python -m tensordg.props validate` → `OK: 16 substances, 125 rows, all with provenance and a declared domain` | ✅ REAL |
| 测试 | `tests/test_props_db.py` 31 项 | `python -m pytest tests/test_props_db.py -q` → **31 passed**（30.21s） | ✅ REAL |
| 运行工件 | `outputs/figures/props_db_v1_fluids.png` + `props_db_v1_validation.png` | 存在（1950×600 RGBA，121893/141228 字节，PIL 可读） | ✅ REAL |
| 样例 | `examples/props_solver_integration.py` | `PYTHONPATH=. python examples/props_solver_integration.py` 正常运行，输出 C_F 比值 2.2029、DG 初场、SWE 摩阻、结构/冰筛选 | ✅ REAL |
| 报告 | tensor_reports id=20434 | 六段齐全（①案例 ②方法 ③结果 ④图 ⑤注意 ⑥误差判定） | ✅ 齐全 |

### 1.2 关键数值独立复算（CLI 实测，非读报告）

| 量 | 报告值 | 实测值 | 偏差 |
|---|---|---|---|
| 海水 ν(15°C) | 1.1883e-06 m²/s | 1.1883e-06 m²/s | 0.000% |
| 淡水 μ(20°C) | 1.0016 cP | 1.0016 cP | 0.000% |
| 淡水 ρ(20°C) | 998.21 kg/m³ | 998.21 kg/m³ | 0.000% |
| 空气 μ(15°C) | 0.01789 cP | 0.017893 cP | 0.017% |
| 空气 ρ(15°C) | 1.2250 kg/m³ | 1.225 kg/m³ | 0.000% |
| 空气 a(15°C) | 340.29 m/s | 340.294 m/s | 0.002% |
| 海冰 σ_f(−10°C) | 0.90 MPa | 0.9 MPa | 0.000% |
| 海冰 E | 8.0 GPa | 8 GPa | 0.000% |
| AH36 fy | 355 MPa | 355 MPa | 0.000% |
| AH36 E | 206 GPa | 206 GPa | 0.000% |

全部数值与报告一致，且与文献锚点（ITTC 7.5-02-01-03、Sutherland/ISO 2533、Timco & Weeks 2010、IACS UR W11、DNV-RP-C201）吻合。

### 1.3 平台基准裁判对照（关键发现）

任务规定的基准裁判：`SELECT case_name,metric,tolerance FROM tensor_benchmark_cases WHERE anchor_slug='FEAT-ASSET-PROPS-DB'`

**实测结果：0 行（空）。**

- `tensor_benchmark_cases` 全表 169 行，**无任何 FEAT-ASSET-PROPS-DB / PROPS / ASSET 锚点行**（`tensor_bench_cases` 亦 0 行）。
- 即：m22735 声称 succeeded，但**从未在平台基准表注册基准算例**——「benchmark ref vs got 数值是否在容差内」这一基准裁判**无对象可核**（missing check，非 passed）。
- 报告 §⑥ 的误差判定是**对文献锚点的独立复算**（0.000%~0.040%，全部 <3%），这是真实且可复现的；但**不是**平台 `tensor_benchmark_cases` 注册的基准对照。

### 1.4 其他平台状态（佐证）

| 表 | 状态 | 含义 |
|---|---|---|
| `feature_ledger` id=317 FEAT-ASSET-PROPS-DB | **status='open'，done_at=NULL** | 功能从未在总账标记完成 |
| `tensor_dev_missions` id=22735 | succeeded, accepted=true | 但 `server_quality_audit: {gate_valid: false, key_present: false, gate_missing_warning: true}`——服务端质量审计自报**门无效** |
| `tensor_maturity_verdicts` | 无 m22735 行 | 本单为首个交差 verdict |

## 二、判级（L0-L5，级别=功能实质）

| 级 | 判据 | 判定 |
|---|---|---|
| L0 文档 | 仅文档 | 否（有真代码） |
| L1 数学/单元验证 | 测试 | 是（31 项文献锚点测试） |
| **L2 独立功能实现** | 真代码：输入→计算→输出 | **是**（查询引擎/CLI/单位换算/域拒绝，全部真实可运行） |
| L3 系统集成 | 接入主求解器/平台 | **部分**（仅 `examples/props_solver_integration.py` 独立样例，主求解器 `tensordg/` 无任何 props 调用；引用仅存在于 props 包自身与样例/测试） |
| L4 基准验证 | 完整算例+误差分析+可复现 | **否**（平台 `tensor_benchmark_cases` 无 FEAT-ASSET-PROPS-DB 注册行；报告误差分析为文献锚点复算，非平台基准注册） |
| L5 科研工程 | L4+外部锚 | 否 |

**裁定：L2（独立功能实现）。**

差异说明（虚标对照）：
- 原单自报 succeeded 且报告含「误差判定」表，但**平台基准注册缺失**——L4 的「benchmark ref vs got」在 `tensor_benchmark_cases` 无对象可核，属未完成项而非通过项。
- 集成仅到「可执行样例」层（原单自述「验收⑤≥2 仓接入只完成 TensorDG 一仓可执行样例」），未达 L3「接入主求解器」。
- 功能实质（真代码+真数据+真测试+可复现）确为 L2，不因报告篇幅升级。

## 三、证据指针（供 maturity_gate 机器复核）

- impl_files: `tensordg/props/db.py`（463 行，查询引擎）、`tensordg/props/schema.py`（175 行）、`tensordg/props/units.py`（131 行）、`tensordg/props/cli.py`（181 行）
- entry: `tensordg/props/__init__.py`（load_db 入口）
- run_artifacts: `docs/m22735/outputs/figures/props_db_v1_fluids.png`、`docs/m22735/outputs/figures/props_db_v1_validation.png`（1950×600 PNG，PIL 可读）
- tests: `tests/test_props_db.py`（31 passed，含 test_water_dynamic_viscosity_anchor / test_ittc_1957_line_viscosity_anchor / test_water_density_anchor / test_air_sutherland_anchor / test_ice_timco_weeks_anchor / test_structural_rule_minima）
- integration_callers: `examples/props_solver_integration.py`（4 条消费路径，独立样例；主求解器无引用）
- benchmark: **缺失**——`tensor_benchmark_cases` 无 FEAT-ASSET-PROPS-DB 行（0 行）；报告 §⑥ 为文献锚点复算（0.000%~0.040%）
- repro_cmd: `python -m pytest tests/test_props_db.py -q`（实测 31 passed）；`python -m tensordg.props validate`（实测 OK）
- external_anchor: ITTC 7.5-02-01-03 (2011)、Sutherland/ISO 2533、Timco & Weeks (2010)、IACS UR W11、DNV-RP-C201

## 四、处置

- 级别：**L2**（≥2 → maturity_gate 应裁定 confirmed=消账）
- 未跑检查：全仓 pytest 全量回归（原单自述未跑，与本改动无交集）；平台基准注册（缺失，见上）
- 建议：后续若升 L4，需在 `tensor_benchmark_cases` 注册 FEAT-ASSET-PROPS-DB 基准行（case_name/metric/tolerance），并补主求解器集成调用。
