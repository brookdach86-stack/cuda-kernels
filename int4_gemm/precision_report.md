# INT4 量化精度归因报告（阶段 1 · 算法侧）

> 回答三个问题：① group_size 怎么影响精度 ② W4A16 vs W4A4 差多少 ③ outlier 是不是精度头号杀手。
> **一句话结论：误差来源排序 outlier ≫ A 量化 > group_size；均匀分布下 group_size 几乎无感，outlier 才是真正杀手，必须靠激活感知缩放（AWQ 思路）来救。**

## 0. 实验口径与交叉验证

- 量化：NF4 对称 ±7（`q ∈ [-8, 7]`），per-group `scale = amax / 7`，与 [common.cuh](common.cuh) 完全一致
- 尺寸：M=N=K=512（与 v3 默认一致）
- 数据：A ~ half-roundtrip(`U[-1,1]`)，W ~ `U[-0.5,0.5]`，seed=2026
- 指标：`max|diff|` = 量化后 GEMM vs fp32 GEMM 的最大绝对误差；`rel%` = max|diff| / max|C_fp|
- **交叉验证**：W4A4 gs=128 的 `max|diff| = 1.7927`，与 `v3.cu` 实测 `quant_err = 1.7927e+00` **逐位吻合**，证明扫描口径正确。

## 1. Q1：group_size 对精度的影响（均匀分布、无 outlier）

| group_size | W4A16 max\|diff\| | W4A16 rel | W4A4 max\|diff\| | W4A4 rel | W4A4 − W4A16 |
| --- | --- | --- | --- | --- | --- |
| 32 | 1.3944 | 8.47% | 1.6212 | 9.84% | +1.37pp |
| 64 | 1.3582 | 8.25% | 1.6834 | 10.22% | +1.97pp |
| 128 | 1.2999 | 7.89% | 1.7927 | 10.89% | +3.00pp |
| 256 | 1.2759 | 7.75% | 1.8664 | 11.33% | +3.58pp |

**结论**：均匀分布下缩 group **几乎没有收益，甚至 max 误差略升**（8.47% → 7.75%，波动 < 1pp）。

**归因**：均匀分布每 group 的 `amax` 几乎相等（`max` of 32 个 vs 256 个只差 2.7%），`scale` 已经足够精确，缩 group 只白增 scale 存储（scale 数量 = K/gs，gs=32 时是 gs=256 的 8 倍）与 kernel 里 per-group 浮点后乘的开销。**缩 group 的真正收益只在「有 outlier / 非均匀分布」时才体现**（见 Q3）。

## 2. Q2：W4A16 vs W4A4

同一 gs 下，**W4A4 比 W4A16 系统性差 2~3.5 个百分点**，且差距随 gs 增大而扩大（gs=32 差 1.37pp，gs=256 差 3.58pp）。

**归因**：A 量化是误差的第二大来源。W4A16 只有 W 一个量化误差源；W4A4 把 A、W 都量化，两个误差源在 GEMM 累加（K=512 项求和）中叠加。v3 用原生 s4 张量核要求 A、W 同为 int4，这是它精度代价（6.47% → 8.87%）的根源——工业界 W4A16 因此走「解包成 fp16 → fp16 张量核」，保住激活精度。

## 3. Q3：outlier 对同 group 正常权重的污染（W4A16，gs=128，1% 位置放大 amp 倍）

| outlier 幅度 amp | 正常 99% mean 误差 | 正常 99% max 误差 | outlier 1% mean 误差 |
| --- | --- | --- | --- |
| 1（无 outlier） | 0.01759 | 0.0357 | 0.01762 |
| 2 | 0.02259 | 0.1338 | 0.01511 |
| 4 | 0.03792 | 0.4978 | 0.02504 |
| 8 | 0.06821 | 0.4993 | 0.04822 |
| 16 | 0.13518 | 0.5000 | 0.09904 |

**三个决定性发现**：

1. **正常权重的 mean 误差被 outlier 线性放大**：0.0176 → 0.1352（amp 16×，误差 7.7×）。一个 group 里混进 1 个 outlier，`amax` 被它拉高，`scale = amax/7` 变大，同 group 其余 127 个正常权重的量化台阶被**整体变粗**，误差线性上涨。
2. **正常权重的 max 误差封顶 0.5**（= W 满幅）：说明极端情况下正常权重被「量化成 0」，信息彻底丢失。
3. **outlier 自己反而损失小**（amp=16 时 outlier mean 误差 0.099 < 正常 0.135）：制造麻烦的是 outlier，受害的是同 group 的正常权重——这正是「outlier 污染」的讽刺本质。

![outlier 污染](../figures/fig5_outlier_pollution.png)

## 4. 归因总结

| 误差来源 | 影响量级 | 机制 |
| --- | --- | --- |
| outlier 污染 | ★★★（mean 误差 7.7× 线性放大） | outlier 拉高 scale → 同 group 正常权重台阶变粗 |
| A 量化（W4A4 vs W4A16） | ★★（+2~3.5pp） | 两个量化误差源在 GEMM 累加中叠加 |
| group_size | ★（<1pp，均匀分布下几乎无感） | 均匀分布 amax 处处相等，scale 已足够精确 |

**一句话**：量化精度的头号敌人不是「group 太粗」，而是「outlier 混进 group 摊薄了正常权重的 scale」。

## 5. 对阶段 2（AWQ vs GPTQ）的启示

- **AWQ 的动机在此被量化验证**：outlier 是精度杀手，所以 AWQ 不按「最大绝对值」取 scale，而按「激活感知」给 outlier 通道单独缩放（或等效地调整 scale），避免它污染同 group 的正常权重。
- **算法选择反推 kernel 设计**：若引入 per-channel / per-outlier 缩放，scale 的存储布局从 `[N, K/gs]` 变成 `[N]`（per-channel）或更细，kernel 里「per-group 浮点后乘」要改成「per-channel 后乘」，数据搬运路径也随之变化——这是阶段 2 要回答的核心问题。
- **GPTQ 走另一条路**：不动 scale，而是用 Hessian 信息补偿量化误差（把误差回灌到剩余权重），等价于「事后纠偏」。AWQ vs GPTQ 的取舍，正是「事前防污染」vs「事后补误差」。

---

*实验脚本：[precision_scan.cu](precision_scan.cu)（纯 CPU，`nvcc precision_scan.cu -o precision_scan.exe` 编译，输出 `precision_scan.csv` / `outlier_scan.csv`）。*
