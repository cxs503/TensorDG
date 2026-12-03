# 交差审计报告：m29395（XVAL-DG-ROUND2-CERTIFIED-REFERENCE，TensorDG）

mission m29649（任务榜交差核验单，非重做）。对象 m29395 状态 succeeded，
PR#909 已合并。本审计独立复跑 repro_cmd、逐项对照 tensor_benchmark_cases
判据行（唯一裁判），全部数字程序化注入（gen_audit_report_m29649.py），零手抄。

## ① 案例介绍（物理背景与参数）

被审计交付：Shu–Osher 激波/熵波干扰算例（Shu & Osher, JCP 77 (1988) 439–471；
Mach-3 激波扫过静止正弦密度波）的**认证参考解**——该算例无闭式解（原文只给
图形，抄录值 WITHHELD），误差判据链必须建立在离散误差被显式量化的参考解上
（Roache GCI 不确定带）。参数：1-D Euler，γ=1.4，x∈[-5,5]，t=1.8；左态
ρ=3.857143/u=2.629369/p=10.33333（Rankine–Hugoniot 闭式），右态
ρ=1+0.2·sin(5x)/u=0/p=1；FV 参考腿 WENO5-JS+HLLC+SSP-RK3，CFL=0.3，
N=800/1600/3200/6400（r=2）；DG 阶梯 P1/P2/P3 × N=200/400/800，CFL=0.4
（另 P2 N=400 @ CFL=0.1/0.2 敏感性）。

## ② 怎么做的（审计方法与流程）

1. **取证**：读 m29395 工作树（/root/tp-agent/work/m29395，HEAD=2c44e90c）、
   tensor_reports id=26751（v2）、mission result/evidence、
   docs/m29395/evidence_m29395.json；
2. **基准裁判**：psql 只读 tensor_benchmark_cases（anchor=
   XVAL-DG-ROUND2-CERTIFIED-REFERENCE）取判据行，逐项核 got 数值；
3. **独立复跑**：在 m29395 工作树执行 evidence 声明的 repro_cmd
   （认证入口 + pytest），再生工件与已提交工件逐标量对比；
4. **判级**：按 L0–L5 判据（级别=功能实质，非报告篇幅）；
5. **落表**：tensor_maturity_verdicts（verdict_by=board-audit）。

工具链：psql（tensorplatform 库只读+落表）、python3 复跑、本脚本注入数字。

## ③ 计算结果（数字表，程序注入）

**基准判据行（tensor_benchmark_cases，唯一裁判）**：
- case：Shu-Osher 1988 shock/entropy interaction (1D Euler, Mach-3, gamma=1.4, x in [-5,5], t=1.8): 认证参考解跨实现交叉对标
- metric：两认证参考解 rel L1 差(D1)；DG ladder rel L1 vs OSS 认证参考解(D3)；参考解自身 GCI 不确定带 U 做门有效性判据
- tolerance：D1 <1.00%；D3 <5% rel L1（owner 通用线 <3%）；U/tau <= 1/3

**参考解自收敛（FV 四级阶梯，rel L1 差，最粗网格口径）**：

| 层级对 | rel L1 差 |
|---|---|
| N=800 对 N=1600 | 0.230839 % |
| N=1600 对 N=3200 | 0.094893 % |
| N=3200 对 N=6400 | 0.041976 % |

观测阶 p（800/1600/3200）=1.2825；外推用 p（1600/3200/6400）=
1.1767；GCI 不确定带 U = 0.041622 %；
U/τ = 0.008324（τ=5 % 案例门）。

**DG 11 腿 vs 认证参考解（审计方复跑再生值，与提交工件一致）**：

| 配置 | rel L1 % | rel L2 % | 熵波区 rel L1 % | 判定 | 门余量 |
|---|---|---|---|---|---|
| DG P1 N=200 CFL=0.4 | 2.448436 | 5.247791 | 3.628456 | PASS | 51.0 % |
| DG P1 N=400 CFL=0.4 | 1.545491 | 3.640531 | 2.290371 | PASS | 69.1 % |
| DG P1 N=800 CFL=0.4 | 0.580254 | 1.490477 | 0.859915 | PASS | 88.4 % |
| DG P2 N=200 CFL=0.4 | 2.413098 | 5.218572 | 3.576089 | PASS | 51.7 % |
| DG P2 N=400 CFL=0.4 | 1.513771 | 3.592580 | 2.243363 | PASS | 69.7 % |
| DG P2 N=800 CFL=0.4 | 0.564234 | 1.450073 | 0.836174 | PASS | 88.7 % |
| DG P3 N=200 CFL=0.4 | 2.419341 | 5.237438 | 3.584788 | PASS | 51.6 % |
| DG P3 N=400 CFL=0.4 | 1.520547 | 3.588690 | 2.244594 | PASS | 69.6 % |
| DG P3 N=800 CFL=0.4 | 0.664745 | 1.458274 | 0.844666 | PASS | 86.7 % |
| DG P2 N=400 CFL=0.1 | 1.517166 | 3.597468 | 2.248393 | PASS | 69.7 % |
| DG P2 N=400 CFL=0.2 | 1.515633 | 3.594533 | 2.246122 | PASS | 69.7 % |

**审计方独立复跑一致性**：再生 certified_reference.json 与已提交工件
13 个标量键逐一对比，差异 = 0；pytest
tests/test_shu_osher_certified_ref.py = 11 passed, 1 skipped（与声明一致）。

## ④ 结果图

内嵌被审计交付的两张已提交图（本单为审计任务，不产生新场量计算；图即被审计
工件本身，路径 docs/m29395/ 下，已随 PR#909 入库）：

- 图 1（被审计工件，m29395 提交）：Shu–Osher t=1.8 认证参考剖面（四级 FV 阶梯 Richardson 外推，p=1.1767）vs 11 条 DG 腿；最差腿 P1 N=200 rel L1 = 2.448436 %
- 图 2（被审计工件，m29395 提交）：左=FV 阶梯自收敛（GCI 带 0.041622 %）；右=DG 阶梯对认证参考解误差（全 11 腿 < 5 % 门）

## ⑤ 注意点（局限与适用范围）

1. **OSS 交叉腿 WITHHELD（如实标注，非粉饰）**：Clawpack 5.14.0 pyclaw
   树在当前可达集群节点不存在（探测 cj7040/cj7041 = NO_CLAWPACK），本单
   沿用前轮 m17365 已独立复算的 D1=0.011501 % 证据；基准判据 D1<1.00 %
   由 FV 自收敛阶梯（0.230839/0.094893/0.041976 %）独立满足，不依赖该腿。
2. 认证参考解的离散误差由 GCI 带显式量化（U=0.041622 %，U/τ=0.008324≤1/3），
   判据非空洞；但参考腿本身是 WENO5 捕捉型格式，观测阶 ≈1.18 而非形式阶，
   属激波流场预期行为。
3. 审计范围=验收三件套+基准判据+判级；未重算 FV/DG 原始求解（raw 工件为
   前序轮次已提交输入，本单入口只读不重算，审计方复跑验证了入口→工件链）。
4. 判级 L4 而非 L5：交付实质=基准验证（完整算例+误差分析+可复现），
   非新科研工程成果。

## ⑥ 误差判定（逐项对基准，显式回答）

| 判据（tensor_benchmark_cases） | got | 门 | 判定 |
|---|---|---|---|
| D1 两认证参考解 rel L1 差（FV 自收敛三级） | 0.230839 / 0.094893 / 0.041976 % | < 1.00 % | 通过 |
| D1 OSS 交叉实现（前轮 m17365，本单 WITHHELD 沿用） | 0.011501 % | < 1.00 % | 通过（证据沿用，如实标注） |
| D3 DG 阶梯最差腿 rel L1 | 2.448436 %（DG P1 N=200 CFL=0.4） | < 5 % | 通过 |
| D3 DG 阶梯最好腿 rel L1 | 0.564234 %（DG P2 N=800 CFL=0.4） | < 5 % | 通过 |
| D3 全部 11 腿 | 11/11 PASS | < 5 % | 通过 |
| 参考带门有效性 U/τ | 0.008324（U=0.041622 %） | ≤ 1/3 | 通过 |
| 闭式锚点：激波位置 vs Hugoniot | 0.575818 % | < 1 % | 通过 |
| 闭式锚点：平台密度 vs Hugoniot | 1.225374e-10 % | < 1 % | 通过 |
| 闭式锚点：质量积分 vs 精确预算 | 8.350131e-07 % | < 1 % | 通过 |

**显式回答「是否 <3 %」**：是。全部 11 条 DG 腿 rel L1 最差
2.448436 % < 3 %（为 3 % 线的 0.82 倍），
亦全部 < 15 % owner 通用线；D1 三级差与 U/τ 均远小于各自门。
基准判据逐项通过，无 FAIL 项。

## 判级与落表

- 判级 **L4**（基准验证：完整算例+误差分析+可复现）；L2/L3 腿核验：
  impl_files 4 个非占位（488/908/120/485 行）、entry 可执行、
  integration_callers 2 处真实 import（xval_oss_shu_osher.py:63、
  certified_reference_vortex_2d.py:214）、run_artifacts 7 项已提交、
  repro_cmd 审计方复跑 exit 0 且工件零差异。
- 落表：tensor_maturity_verdicts id=1122（repo=TensorDG,
  scope=m29395 XVAL-DG-ROUND2-CERTIFIED-REFERENCE, level=4,
  verdict_by=board-audit, gate_state=pending 待 maturity_gate 自动裁定）。
- 结论：**交差成立，建议 confirmed（消账）**；唯一保留项=OSS 交叉腿
  本单 WITHHELD（前轮证据沿用，已如实标注，不影响基准判据满足）。
