# 矩阵乘法 GEMM — CUTLASS 级（阶段 3）

在 WMMA tensor core GEMM 基础上补齐 CUTLASS 级三大组件：**epilogue 融合**、**CTA swizzle**、**多 stage 流水线**。全部实现在 `wmma_gemm.cu` 一条 k1→k8 迭代链里，FP16 in / FP32 acc / FP32 out，RTX 5060 Laptop（sm_120，26 SM，32 MB L2）。

编译（尺寸用 `-DGEMM_M/N/K` 覆盖，默认 1024；>4096 自动跳过 CPU 三重循环验证只跑性能）：

```
nvcc -O3 -std=c++17 -arch=sm_120 -lineinfo wmma_gemm.cu -o wmma_gemm.exe -lcublas
nvcc -O3 -std=c++17 -arch=sm_120 -lineinfo -DGEMM_M=8192 -DGEMM_N=8192 -DGEMM_K=8192 wmma_gemm.cu -o wmma_gemm_8192.exe -lcublas
```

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

## 迭代链（8192³，A+B=256 MB 塞不进 L2）

| Kernel | Latency | TFLOPS | % of cuBLAS |
| ------ | ------ | ------ | ----------- |
| k1 | 513210 us | 2.1 | 6.3% |
| k2 | 201697 us | 5.5 | 16.1% |
| k3 | 169625 us | 6.5 | 19.2% |
| k4 | 96065 us | 11.4 | 33.8% |
| k5 | 54823 us | 20.1 | 59.3% |
| k6 | 74907 us | 14.7 | 43.4% |
| k7 | 55331 us | 19.9 | 58.8% |
| k8 | 56408 us | 19.5 | 57.6% |
| cuBLAS | 32514 us | 33.8 | 100.0% |

![GEMM k1-k8 TFLOPS](https://ghfast.top/https://raw.githubusercontent.com/brookdach86-stack/cuda-kernels/main/figures/fig6_gemm_tflops_k8_v2.png)

## 三大组件逐个拆

### 1. Epilogue 融合（k6）—— 融合换带宽

k5 算完 accumulator 直接 `store_matrix_sync` 写回 global。k6 改成：accumulator 先落 shared memory，在 shared 上做 `per-column bias + ReLU`，再写回 global。省掉一次独立的 elementwise 遍历（一次 kernel 启动 + 一次 C 的 global 读写）。

代价：多一次 shared 写入和读出，GEMM 纯算力视角从 92.00 us 升到 118.88 us。但真实收益是**省掉一次 elementwise kernel 的启动开销和 C 的额外 HBM 往返**——单测 GEMM 时看是负收益，融合进完整网络时是正收益。这是 CUTLASS epilogue 的本质：`GEMM + bias + 激活` 一个 kernel 搞定。

### 2. CTA swizzle（k7）—— 1024³ 与 8192³ 都无收益

把 `blockIdx.x` 与 `blockIdx.y` 低 3 位异或，打散相邻 CTA 的列 tile 排布，缓解 L2 slice 冲突（CUTLASS rasterization）。

- 1024³：92.72 us ≈ k5 的 92.00 us，零收益（数据全在 L2，无冲突可缓解）。
- 8192³：55331 us ≈ k5 的 54823 us，依然零收益。

**根因（8192³ 验证后修正）**：8192³ 的 A+B=256 MB 已塞不进 32 MB L2，此时瓶颈转移到 DRAM 带宽——swizzle 改善的是 L2 slice 冲突，而 L2 已经不是主要瓶颈了。swizzle 在这个规模区间内帮不上忙。

### 3. 多 stage 流水线（k8）—— 1024³ 与 8192³ 都回退

双缓冲扩成 3 级 stage：prologue 预取前 2 个 stage，循环内 `wait_prior(1)` 只等最老 stage 就绪，在途 cp.async 指令更多。

- 1024³：99.61 us，比 k5 慢 8%。
- 8192³：56408 us，比 k5 慢 3%。

**根因**：每个 block 有 128 threads（4 warps），warp 间切换已经足够隐藏访存延迟——多 stage 靠"更深的软件流水线藏延迟"吃饭，但延迟早被 warp-level 并行藏掉了。额外 stage 只增加 shared memory 占用（As/Bs 各 3 份）和 prologue 填充开销。

## 结论

1. **k5（register blocking + 双缓冲）是 GEMM 主体的最优解**——1024³ 达 cuBLAS 的 80.9%，8192³ 达 59.3%。
2. **swizzle / multistage 两个"高级组件"在 1024³ 和 8192³ 都无收益或回退**。起初以为"1024³ 太小、数据在 L2 里所以没用"，但 8192³ 验证推翻了这条假设——数据塞不进 L2 后，瓶颈变成 DRAM 带宽（swizzle 帮不上）和 warp 调度（multistage 的活早被 warp 并行干完了）。
3. **这条负结果和阶段 1 int4 GEMM 的 v3 进阶实验同源**：swizzle / relay / multi-stage 这些"访存优化"在 tensor core GEMM 上收益很薄——WMMA 本身已把访存压力摊薄，真正的瓶颈在计算密度和指令调度，不在访存。
4. 要逼出这些组件的收益，需换场景：更大的 K 方向复用（CUTLASS 的 256-bit 加载 + 8×8 CTA swizzle tile 分组）、更深的 epilogue 链（bias+residual+layernorm）、或非 WMMA 的 mma.sync 路径。当前 WMMA + 4-warp 配置下，它们就是负资产。
