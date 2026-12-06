# 矩阵乘法 GEMM — CUTLASS 级（阶段 3）

在 WMMA tensor core GEMM 基础上补齐 CUTLASS 级三大组件：**epilogue 融合**、**CTA swizzle**、**多 stage 流水线**。全部实现在 `wmma_gemm.cu` 一条 k1→k8 迭代链里，1024³、FP16 in / FP32 acc / FP32 out，RTX 5060 Laptop（sm_120，26 SM，32 MB L2）。

编译：`nvcc -O3 -std=c++17 -arch=sm_120 -lineinfo wmma_gemm.cu -o wmma_gemm.exe -lcublas`

## 迭代链（1024³ 实测，cudaEvent，WARMUP=10 / REPS=100）

| Kernel | 改了什么 | Latency | TFLOPS | % of cuBLAS |
| ------ | --------- | ------ | ------ | ----------- |
| k1 | naive WMMA，global 反复读 | 255.77 us | 8.4 | 29.1% |
| k2 | shared memory 分块 | 313.27 us | 6.9 | 23.8% |
| k3 | shared padding 消 bank conflict | 218.19 us | 9.8 | 34.1% |
| k4 | cp.async 双缓冲 | 160.94 us | 13.3 | 46.2% |
| k5 | 沿 N 方向 register blocking（4 个 acc） | 92.00 us | 23.3 | 80.9% |
| k6 | k5 + epilogue（bias + ReLU 融合） | 118.88 us | 18.1 | 62.6% |
| k7 | k5 + CTA swizzle（XOR 打散） | 92.72 us | 23.2 | 80.3% |
| k8 | k5 + 3-stage 流水线 | 99.61 us | 21.6 | 74.7% |
| cuBLAS | 官方 baseline | 74.43 us | 28.9 | 100.0% |

正确性：所有 kernel `max|gpu-cpu| ≤ 0.05`、`max|kernel-k1| ≤ 1e-3`，全 PASS。

## 三大组件逐个拆

### 1. Epilogue 融合（k6）—— 融合换带宽

k5 算完 accumulator 直接 `store_matrix_sync` 写回 global。k6 改成：accumulator 先落 shared memory，在 shared 上做 `per-column bias + ReLU`，再写回 global。省掉一次独立的 elementwise 遍历（一次 kernel 启动 + 一次 C 的 global 读写）。

代价：多一次 shared 写入和读出，GEMM 纯算力视角从 92.00 us 升到 118.88 us。但真实收益是**省掉一次 elementwise kernel 的启动开销和 C 的额外 HBM 往返**——单测 GEMM 时看是负收益，融合进完整网络时是正收益。这是 CUTLASS epilogue 的本质：`GEMM + bias + 激活` 一个 kernel 搞定。

### 2. CTA swizzle（k7）—— 1024³ 无收益

把 `blockIdx.x` 与 `blockIdx.y` 低 3 位异或，打散相邻 CTA 的列 tile 排布，缓解 L2 slice 冲突（CUTLASS rasterization）。

实测 92.72 us ≈ k5 的 92.00 us，**几乎零收益**。根因：1024³ 的 A+B+C 总共 12 MB，32 MB L2 全装得下，没有 L2 冲突可缓解。swizzle 的收益要到大矩阵（tile 塞不进 L2、多个 CTA 抢同一 slice）才体现。

### 3. 多 stage 流水线（k8）—— 1024³ 回退

双缓冲扩成 3 级 stage：prologue 预取前 2 个 stage，循环内 `wait_prior(1)` 只等最老 stage 就绪，在途 cp.async 指令更多。

实测 99.61 us，比 k5 还慢。根因：1024³ 的 K 只有 1024（64 个 BK=16 步），流水线填充/排空的开销占比高；且访存本就不是瓶颈（数据在 L2 里），多 stage 靠藏访存延迟吃饭，自然用不上。

## 结论

1. **k5（register blocking + 双缓冲）是 GEMM 主体的最优解**，23.3 TFLOPS 已到 cuBLAS 的 80.9%。
2. **epilogue / swizzle / multistage 三个"高级组件"在 1024³ 都是负收益或零收益**——这不是 bug，是 1024³ 太小：数据全在 L2，访存不是瓶颈，靠藏访存延迟的优化全部失效。
3. 这条结论和阶段 1 int4 GEMM 的 v3 进阶实验**完全一致**：swizzle、relay、multi-stage 对 int4 全无收益，根因同为"访存非瓶颈"。CUTLASS 级优化要在大矩阵（≥ 8192³、塞不进 L2）才有意义。
