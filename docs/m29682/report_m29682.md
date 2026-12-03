# m29669 交差审计报告：XVAL-DG-ROUND2-CERTIFIED-REFERENCE（TensorDG）

> 审计单：m29682（board-audit，非重做）· 被审计单：m29669（succeeded，PR#913 merged）
> 基准裁判：tensor_benchmark_cases id=79（status=passed, 2026-12-02T18:19:22Z）
> 判据：D1 <1.00%；D3 <5% rel L1（owner 通用线 <3%）；U/tau <= 1/3
> 本报告全部数字由 gen_audit_m29682.py 从已提交工件 certified_reference.json 程序化注入，零手抄。

## ① 案例介绍（审计对象与判据）

被审计交付 = Shu–Osher 激波/熵波相互作用（Shu & Osher 1988, JCP 77:439；1D Euler，
γ=1.4，Mach-3 激波 + 右域熵波 ρ=1+0.2 sin(5x)，x∈[-5,5]，t=1.8）的**认证参考解**：
四级独立 FV-WENO5/HLLC/SSP-RK3 梯次（N=800/1600/3200/6400，CFL=0.3）→ 观测阶
p=1.176735 → Richardson 外推（Fs=1.25）→ 认证参考 + Roache GCI 不确定带 U；
11 条 DG 腿（P1/P2/P3 × N=200/400/800 CFL=0.4；P2 N=400 CFL=0.1/0.2）对参考做窗口分辨误差。
该算例无闭式解（论文只给图形），参考解自身可信度即论证核心——这正是本锚点的能力实质。

## ② 怎么做的（审计方法，独立复核非重做）

1. **取证**：读 m29669 mission result、docs/m29669/evidence_m29669.json、工作树
   /root/tp-agent/work/m29669（HEAD=023e07c0）；
2. **三件套逐项核真**：
   - run_artifacts：evidence 所列 9 个文件（4 impl + 3 certified 工件 + 报告 + 2 图）
     全部存在且 git-tracked（git ls-files 逐一核）；
   - repro_cmd：端到端实跑 `python3 -m benchmarks.shu_osher_certified_ref
     --rawdir …/raw --outdir /tmp/audit_m29669_certified` → certified_reference.json /
     benchmark_ref_vs_got.md 与提交工件 **cmp bit 级一致**，certified_reference.npz
     全部数组 **np.array_equal 一致**；
   - tests：`pytest -q tests/test_shu_osher_certified_ref.py
     tests/test_certified_reference.py tests/test_repro_shu_osher_bundle.py` →
     **42 passed, 1 skipped**（与自述逐字一致）；
3. **基准裁判**：从 certified_reference.json 重算 D1/D3/U-tau 三项判据（零手抄）；
4. **集成调用方**：`grep -rl --include='*.py' -F "from tensordg.certified_reference import"`
   在 gate 的 grep 根（/root/tensor-ecosystem/TensorDG）命中 **38 个 .py**，含平台侧
   tensordg/feature_gate.py:74（`from .certified_reference import FAIL, PASS,
   PASS_MARGINAL, WITHHELD, judge_functional`）；
5. **报告核真**：tensor_reports id=26875 在库，六段（①–⑥）齐全 + 2 图（jsonb_array_length=2）。

## ③ 计算结果（数字表，程序注入自 certified_reference.json）

**D1 参考自收敛（门 1.00%）**：

| FV 梯次差 | rel L1 % | <1.00% |
|---|---|---|
| N=800 vs 1600 | 0.230839 | PASS |
| N=1600 vs 3200 | 0.094893 | PASS |
| N=3200 vs 6400 | 0.041976 | PASS |

**D3 DG 腿 vs 认证参考（门 5%，owner 线 15%）**：

| 配置 | rel L1 % | 5% 门 |
|---|---|---|
| DG P1 N=200 CFL=0.4 | 2.448436 | PASS |
| DG P1 N=400 CFL=0.4 | 1.545491 | PASS |
| DG P1 N=800 CFL=0.4 | 0.580254 | PASS |
| DG P2 N=200 CFL=0.4 | 2.413098 | PASS |
| DG P2 N=400 CFL=0.4 | 1.513771 | PASS |
| DG P2 N=800 CFL=0.4 | 0.564234 | PASS |
| DG P3 N=200 CFL=0.4 | 2.419341 | PASS |
| DG P3 N=400 CFL=0.4 | 1.520547 | PASS |
| DG P3 N=800 CFL=0.4 | 0.664745 | PASS |
| DG P2 N=400 CFL=0.1 | 1.517166 | PASS |
| DG P2 N=400 CFL=0.2 | 1.515633 | PASS |

11/11 腿过 5% 门；最坏 DG P1 N=200 CFL=0.4 = 2.448436%；
最好 DG P2 N=800 CFL=0.4 = 0.564234%。

**参考不确定带**：U(GCI finest) = 0.041622%，U/tau = 0.008324 ≤ 1/3 → PASS。

**闭式 Oracle**（xval_round2_audit.json，前轮已提交）：激波位置 0.575818%、
平台密度 1.225e-10%、质量积分 8.350e-07%（均 <1%）。

**OSS 跨实现腿**：WITHHELD（集群可达节点无 Clawpack 树，探测 cj7040/cj7041）；
引用前轮 m17365 已提交证据 D1=0.011501%（独立复算 max|delta|=0.0）。

## ④ 结果图

- fig_m29682_dg_legs.png：11 条 DG 腿 rel L1 vs 认证参考，5% 案例门 / 3% owner 通用线 / 15% owner 线。
- fig_m29682_convergence.png：左=FV 梯次自收敛（全 <1% 门）；右=GCI 带 U 与 U/tau 门。

（图由本脚本从提交工件程序化生成，零手抄。）

## ⑤ 注意点（审计发现与局限）

1. **38 vs 27 文件计数**：evidence 称 import 串在「38 个 .py」逐字出现——在 gate 的
   grep 根（ECO 检出）实测 38 命中，属实；在 m29669 工作树（更新提交）实测 27 文件
   （部分文件后续移动/改名）。gate 判据=≥1 命中，两种口径均 PASS，不影响裁定。
2. **行号小疵**：evidence 记 tensordg/__init__.py:255，255 行实为分节注释，import 在
   261 行；feature_gate.py:74 与 xval_oss_shu_osher.py:63 行号准确。不改变「真调用」结论。
3. **OSS 腿非新鲜重跑**：集群无 Clawpack 树，引用前轮已提交证据，报告已如实标 WITHHELD。
4. **N=12800 第五级未入梯次**：四级已把 GCI 压到 0.041622%，第五级边际收益 <0.01%。
5. **PR#913 合并态**：本地 git fetch 超时（网络），合并态以平台 pr_gate 记录为准
   （state=merged, 2026-12-03T02:38:31Z, reported_by=eco_admin）；m29669 工作树
   HEAD=023e07c0 与 result 自述一致。
6. **审计边界**：本审计核「交付物真实性 + 判据达标」，不重做数值方法本身；
   参考解为 Richardson 外推（非闭式），其可信度由 D1 自收敛 + GCI 带 + 闭式 Oracle
   三重背书。

## ⑥ 误差判定（逐项对基准，显式回答）

| 关键量 | 基准 | 误差 | 是否 <3% |
|---|---|---|---|
| 最坏 DG 腿 rel L1 | 认证参考 | 2.448436% | **是** |
| 最好 DG 腿 rel L1 | 认证参考 | 0.564234% | **是** |
| 参考 GCI 带 U | — | 0.041622% | **是** |
| Oracle 激波位置 | Hugoniot 速度 | 0.575818% | **是** |
| Oracle 平台密度 | Rankine-Hugoniot | 1.225e-10% | **是** |
| Oracle 质量积分 | 精确全局预算 | 8.350e-07% | **是** |
| OSS 跨实现 D1 | Clawpack 5.14.0 | 0.011501%（前轮） | **是** |

**显式回答：所有关键量 vs 基准误差均 <3%（最坏 2.448436%），
且全部 <15% owner 线。基准判据（tensor_benchmark_cases id=79）三项全 PASS。**

## 判级（L0–L5）

- **L2 独立功能**：4 个非占位 impl 文件（5.6KB–43.5KB 真实现）+ entry
  benchmarks/shu_osher_certified_ref.py + 3 个真实运行工件 → PASS；
- **L3 系统集成**：integration_callers grep 命中 38 个 .py（含平台 feature_gate.py:74、
  包 __init__ 再导出、OSS 交叉驱动）→ PASS；
- **L4 基准验证**：benchmark ref-vs-got 数值对照（本审计重算全过）+ repro_cmd
  bit 级复现 + 42 passed/1 skipped → PASS；
- **L5 未达**：external_anchor 为文献引用（Shu & Osher 1988；Roache 1994），非文件指针；
  交付实质=基准验证而非科研工程成果。

**裁定：L4（基准验证），confirmed。**
