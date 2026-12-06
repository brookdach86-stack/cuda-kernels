# W4A16 GEMM（阶段 1：CUDA 进阶 + INT4 量化）

RTX 5060 Laptop（sm_120 / Blackwell 消费级，8GB，GDDR7 @ 12001 MHz）
CUDA 13.3。**实测 device-to-device copy 带宽 314 GB/s**（读+写合计，即单向 ~157 GB/s）；FP32 理论峰值约 15 TFLOPS。

## 迭代路线

| 版本 | 核心改动 | 状态 |
| --- | --- | --- |
| v0 | 每线程一元素，边算边解包 int4，无共享内存 | ✅ 完成（5.342 ms） |
| v1 | shared memory 分块（BM×BK / BK×BN），反量化结果暂存 | ✅ 完成（0.935 ms，5.7×） |
| v2 | 向量化加载（float4 读 A、uint32 一次解 8 nibble）+ shared padding | ✅ 完成（0.411 ms，2.28×） |
| v3 | `mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32` PTX（真 int4 张量核，A 也量化为 int4） | ✅ 完成（0.171 ms） |
| v3_multistage | v3 + 双缓冲 cp.async 软件流水线（思想学习版，int4 下负收益） | ✅ 完成（0.196 ms，对 int4 略逊） |

## v0 实测（M=N=K=1024，group_size=128，NF4 对称 ±7 量化）

| 指标 | 数值 |
| --- | --- |
| 单次耗时 | 5.342 ms（warmup=10, reps=50） |
| 有效算力 | 402 GFLOPS |
| kernel vs 反量化参考 max\|diff\| | 3.62e-05（反量化逻辑正确） |
| 量化误差 vs fp32 参考 max\|diff\| | 1.98（相对 6.47%） |

## v0 的 roofline 定位：瓶颈在「重复访存」，不是解包

算术强度（每读 1 byte 权重能做多少次乘加）：

- 权重 0.5 byte/元素，每个权重被 M 行复用 → **2·M = 2048 FLOP/byte**（权重侧）
- 但 v0 **没有分块**，A 矩阵被每个输出元素重新读一遍：总读入 ≈ 4·N·K·M byte = 4.29 GB
- 实测 5.342 ms → 等效读带宽 **804 GB/s**

**结论**：804 GB/s 远超实测物理带宽（单向 ~157 GB/s、双向 314 GB/s），说明这部分流量绝大部分被 L2（32 MB 级）吸收，v0 实际被**计算/解包指令**与 **L2 带宽**双重限制，是典型「没做分块 → 访存放大 N 倍」的教科书反例。

**v1 的目标**：把 A 和 W 分块进 shared memory，让每个 tile 只从 global 读一次，理论上把等效读量从 `O(M·N·K)` 压到 `O(M·K + N·K)`，这是 v0→v1 最大的性能台阶。

## v1 实测（v1.cu，BM=64 BN=64 BK=32 TM=8 TN=8）

| 指标 | v0 | v1（v1.cu） | v1（v1_ref.cu） |
| --- | --- | --- | --- |
| 单次耗时 | 5.342 ms | **0.935 ms（5.7×）** | 0.973 ms（5.5×） |
| 有效算力 | 402 GFLOPS | **2296 GFLOPS** | 2208 GFLOPS |
| kernel vs 反量化参考 max\|diff\| | 3.62e-05 | 3.62e-05 | 3.62e-05 |
| 量化误差 | 6.47% | 6.47% | 6.47% |

**为什么能快 5.7×**：v0 的 A 矩阵被重读 N=1024 次，global 读量 4.29 GB；v1 每 tile 只读一次，读量降到 `(M·K + N·K)·4 = 8.4 MB`（约 512× 减少）。误差完全一致，说明分块没有改变数值行为，只是把重复访存消掉了。v1.cu 与 v1_ref.cu 误差逐位相同，耗时差异属测量抖动。

**v1 剩余瓶颈**：0.935 ms 仍远低于 tensor core 能力——因为内层还是「标量 FMA + 每次循环从 shared 逐元素读」，没做向量化、没做寄存器双缓冲。这就是 v2/v3 的空间。

## v2 实测（v2.cu / v2_ref.cu）

| 指标 | v1 | v2（v2.cu） | v2（v2_ref.cu） |
| --- | --- | --- | --- |
| 单次耗时 | 0.935 ms | **0.411 ms（2.28×）** | 0.413 ms（2.25×） |
| 有效算力 | 2296 GFLOPS | **5183 GFLOPS** | 5161 GFLOPS |
| kernel vs 反量化参考 max\|diff\| | 3.62e-05 | 3.62e-05（逐位一致） | 3.62e-05 |
| 量化误差 | 6.47% | 6.47% | 6.47% |

**两处改动带来 2.25×**：

1. **global 读向量化**：A 用 `float4` 一次读 4 个（读指令数 1/4）；W 用 `uint32` 一次读 8 个 nibble（读指令数 1/8）。
2. **shared padding 消 bank conflict**：见下节判据。

### bank conflict 判据

**规则**：bank 号 = `(shared 内字节地址 / 4) % 32`；同一 warp 内**落在同一 bank 的线程数 = 冲突路数**（同一地址的多线程是 broadcast，不算冲突）。

**为什么 `BK+1` 有效**（A 的读侧 `As[ty*TM+i][kk]`，同 warp 内 ty=0..3）：行距 32 → 相邻 ty 地址差 `8*32=256`，`256%32=0` → 4 个 ty 全落 bank 0 → **4-way**；行距 33 → 差 `8*33=264`，`264%32=8` → ty 落在 bank 0/8/16/24 → **无冲突**。

**为什么 `BN+1` 有效**（W 的写侧 `dequant8_store`，同 warp 内 nn=0..7、kg=0..3）：行距 64 → `8*64=512`，`512%32=0` → 4 个 kg 全落同一组 bank → **4-way**；行距 65 → 错开 → **无冲突**。

**padding 救不了的情况**（W 的读侧 `Ws[kk][tx*TN+j]`，tx=0..7 步长 8）：冲突来自**行内列间距**（tx 与 tx+4 同 bank），改行距无效 → **恒为 2-way**。

**一句话**：padding 只改「行与行」的距离；冲突来自「行内列间距」时它帮不上忙。

**注意「向量读、标量写」**：`float4` 读 global 要求 16 字节对齐（K 是 4 的倍数天然满足）；但写进带 padding 的 shared 后地址不再对齐，所以拆成 4 个标量写。若改成无 padding 的 `As[BM][BK]` 则可 `float4` 写，但读侧会退化为 4-way —— 这是二选一的取舍。

**v2 剩余瓶颈**：0.41 ms 下瓶颈已转移到「标量 FMA 指令数」——每个线程每 kk 做 64 次 FMA，峰值算力利用率约 34%。再往上只能靠 tensor core，即 v3 的 `mma.sync`。

## v3 实测（v3.cu，原生 s4 tensor core）

**前提**：`mma.sync...s4.s4.s32` 要求 A、B 同为 int4，因此 A 也必须量化——这是 W4A16 无法直接用原生 s4 张量核的根本原因。

| 指标 | v2 | v3 |
| --- | --- | --- |
| 单次耗时（1024³） | 0.411 ms | **0.171 ms（2.4×）** |
| kernel vs 反量化参考 max\|diff\| | 3.62e-05 | **3.81e-06** |
| 量化误差 vs fp32 | 6.47% | **8.87%**（A 也被量化，误差必然变大） |

**三处必须做对的细节**：

1. **PTX dtype 顺序**：格式为 `dtype.atype.btype.ctype`，必须写全 `.s32.s4.s4.s32`；漏掉开头的 `.s32` 会报 `Unexpected instruction types`。整数 mma **不能**用 `.satfinite`（那是 f32 累加器专用）。
2. **补码 vs 偏移码**：`quantize_pack_int4` 存的是偏移码 `q+8`（0~15），而 `mma.s4` 按补码解释 nibble（-8~7）。二者只差最高位，整字节 `^ 0x88` 即可转换。不做这步误差会大到 25.8。
3. **fragment 映射**（m16n8k64）：A 每线程 4 个寄存器（`row=gid`、`row=gid+8`，各配 `k=tig*8` 与 `k=tig*8+32` 两个 8-nibble 段）；B 每线程 2 个寄存器（`col=gid`，`k=tig*8` 与 `+32`）；C 每线程 4 个（`(gid, tig*2)`、`(gid, tig*2+1)`、`(gid+8, tig*2)`、`(gid+8, tig*2+1)`），其中 `gid=lane/4`、`tig=lane%4`。

**per-group scale 的累加**：s4 mma 只出 s32 整数累加，必须在**每个 group（128 个 k）结束时**按 `scale_A[m] * scale_W[n]` 乘回 fp32 再累加。这就是原生 s4 的额外开销：精度换不到 W4A16 的「激活不量化」，还多一层按 group 的浮点乘。

**结论**：v3 比 v2 快 2.4×，但代价是 A 也被量化（误差 6.47% → 8.87%）。这正是工业界 W4A16 走「解包成 fp16 → fp16 tensor core」而非原生 s4 的原因——保住激活精度，且免掉 per-group 浮点后乘。

## v3 进阶实验：swizzle / shared relay / cp.async multi-stage（均为负结果）

在 v3 基础上依次尝试了三类「教科书级」GEMM 优化，**实测对 int4 全部无收益甚至回退**。这是本次最有价值的发现：优化必须对准真实瓶颈，int4 的瓶颈不在访存。

| 变体 | 改动 | 512³ | 1024³ | 512×512×K8192 |
| --- | --- | --- | --- | --- |
| base（global 直读） | 原始 v3，mma 直接从 global 加载 | **0.025 ms** | **0.171 ms** | 0.396 ms |
| swizzle | `bx ^ (bx >> 2)` 打散 block 列号，错开 L2 slice 冲突 | 0.032 ms（−28%） | — | — |
| shared relay | global → shared → mma，中转台（验证搬数正确性） | 0.026 ms（≈持平） | — | — |
| cp.async multi-stage | 双缓冲 + `__pipeline_memcpy_async`，读 i+1 块同时算 i 块 | 0.027 ms（≈持平略慢） | 0.196 ms（−15%） | 0.393 ms（−0.8%，≈噪声） |

**根因**：int4 把数据量压到 fp32 的 **1/8**，访存压力天然就小，瓶颈在张量核计算本身。multi-stage 靠「藏访存延迟」吃饭——访存不是瓶颈时，prologue/epilogue 的固定开销反而拖累小 K。swizzle 同理：512³ 三块矩阵共 1.5 MB，远小于 32 MB L2，全在 cache 里，打散列号只破坏空间局部性。K 拉大到 8192 后 multi-stage 才追回噪声级的 0.8%，仍无实质收益。

> `v3.cu` 为最快的 base 直读版（0.171 ms @ 1024³）；完整双缓冲流水线单独存于 `v3_multistage.cu`，思想已掌握但对 int4 性能略逊，工程上直接用 CUTLASS 现成 multi-stage 即可。

## 编译与运行

```bat
build.bat v0 1024 1024 1024
build.bat v1 1024 1024 1024
build.bat v2 1024 1024 1024
build.bat v3 1024 1024 1024
build.bat v3_multistage 1024 1024 1024
```

编译参数 `-O3 -std=c++17 -arch=sm_120 -lineinfo`（`-lineinfo` 供 ncu 定位到源码行）。

## 量化口径说明

- 对称 int4：`q ∈ [-8, 7]`，`w = (q - 8) * scale`（`common.cuh` 中 `q+8` 存入 nibble，读出后减 8）
- 每 `GROUP_SIZE=128` 个权重共享一个 fp32 scale（`amax/7`）
- 参考实现先反量化成 fp32 再算，因此 `kernel_err` 只反映 kernel 实现误差；`quant_err` 才是 int4 量化本身的精度损失

## 精度归因报告（阶段 1 算法侧，已补上）

量化精度归因的完整实验与结论见 **[precision_report.md](precision_report.md)**，配套脚本 [precision_scan.cu](precision_scan.cu)。三个问题一句话结论：

| 问题 | 结论 |
| --- | --- |
| group_size（32/64/128/256） | 均匀分布下缩 group 几乎无收益（<1pp），只白增 scale 存储；收益只在有 outlier 时显现 |
| W4A16 vs W4A4 | W4A4 系统性差 2~3.5pp，差距随 gs 增大——A 量化是误差第二来源 |
| outlier 污染 | 头号杀手：1% 的 outlier 让正常 99% 权重 mean 误差线性放大（amp 16× → 误差 7.7×），正常权重被「量化成 0」 |

**误差来源排序：outlier ≫ A 量化 > group_size。** 缩 group 救不了 outlier，得靠 AWQ 的激活感知缩放（或 GPTQ 的误差补偿）——这直接导向阶段 2。

![outlier 污染](../figures/fig5_outlier_pollution.png)
