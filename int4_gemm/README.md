# W4A16 GEMM（阶段 1：CUDA 进阶 + INT4 量化）

RTX 5060 Laptop（sm_120 / Blackwell 消费级，8GB，GDDR7 @ 12001 MHz）
CUDA 13.3。**实测 device-to-device copy 带宽 314 GB/s**（读+写合计，即单向 ~157 GB/s）；FP32 理论峰值约 15 TFLOPS。

## 迭代路线

| 版本 | 核心改动 | 状态 |
| --- | --- | --- |
| v0 | 每线程一元素，边算边解包 int4，无共享内存 | ✅ 完成（5.342 ms） |
| v1 | shared memory 分块（BM×BK / BK×BN），反量化结果暂存 | ✅ 完成（0.935 ms，5.7×） |
| v2 | 向量化加载（float4 读 A、uint32 一次解 8 nibble）+ shared padding | ✅ 完成（0.411 ms，2.28×） |
| v3 | `mma.sync.aligned.m16n8k64.s4.s4.s32` PTX（真 int4 张量核） | 待写 |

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
2. **shared padding 消 bank conflict**：v1 的 `As[64][32]` 行宽恰好 32 个 float = 32 个 bank，同列读取必然 8-way conflict；`As[BM][BK+1]` 让行宽变 33，列访问自然错开 bank。`Ws[BK][BN+1]` 同理。

**注意「向量读、标量写」**：`float4` 读 global 要求 16 字节对齐（K 是 4 的倍数天然满足）；但写进带 padding 的 shared 后地址不再对齐，所以拆成 4 个标量写。这是刻意取舍。

**v2 剩余瓶颈**：0.41 ms 下瓶颈已转移到「标量 FMA 指令数」——每个线程每 kk 做 64 次 FMA，峰值算力利用率约 34%。再往上只能靠 tensor core，即 v3 的 `mma.sync`。

## 编译与运行

```bat
build.bat v0 1024 1024 1024
build.bat v1 1024 1024 1024
build.bat v2 1024 1024 1024
```

编译参数 `-O3 -std=c++17 -arch=sm_120 -lineinfo`（`-lineinfo` 供 ncu 定位到源码行）。

## 量化口径说明

- 对称 int4：`q ∈ [-8, 7]`，`w = (q - 8) * scale`（`common.cuh` 中 `q+8` 存入 nibble，读出后减 8）
- 每 `GROUP_SIZE=128` 个权重共享一个 fp32 scale（`amax/7`）
- 参考实现先反量化成 fp32 再算，因此 `kernel_err` 只反映 kernel 实现误差；`quant_err` 才是 int4 量化本身的精度损失

## 精度观察（留给阶段 2 的实验点）

group=128 时量化误差 6.47%（相对）。缩小 group（如 32/64）或改用 AWQ 的激活感知缩放，是阶段 2 要回答的问题——**算法侧的粒度选择如何反推 kernel 侧的 scale 布局**。
