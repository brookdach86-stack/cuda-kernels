# FlashAttention CUDA（阶段 3：CUDA 终极进阶）

RTX 5060 Laptop（sm_120 / Blackwell 消费级，8GB，GDDR7）
CUDA 13.3。规模 S=256、D=64、M=1024、scale=1/√64，CPU 参考实现逐元素比对。

![FlashAttention v0-v2 latency](https://ghfast.top/https://raw.githubusercontent.com/brookdach86-stack/cuda-kernels/main/figures/fig7_flashattention_v0v2.png)

上图：v0 标量 → v1 只换 QK^T（4.7× 回退）→ v2 S+O 全 WMMA（比 v0 快 2.8×）。

## 迭代路线

| 版本 | 核心改动 | 耗时 | max\|gpu-cpu\| |
| --- | --- | --- | --- |
| v0 | 标量分块 + online softmax（每线程一行 query） | 0.121 ms | 5.1e-9 |
| v1 | S=QK^T 用 WMMA，O=PV 仍标量 | 0.574 ms（**回退 4.7×**） | 1.9e-6 |
| v2 | S 与 O 都走 WMMA tensor core | **0.043 ms（2.8×）** | 2.5e-6 |

## v0：算法地基（标量）

- 数据流严格对齐 Triton 版：Q 分块 BM=64 → K/V 沿序列分块 BN=64 → 循环加载 → online softmax → O = P@V 累加。
- online softmax 递推：`m_new = max(m, max(score))`、`l = alpha*l + sum(p)`、`O = alpha*O + P@V`。
- 每线程独立一行 query，纯标量计算，只验证算法正确性、不做性能优化。max|diff| 5.1e-9，逐位正确。

## v1：只 tensor core 化一半，反而慢（负结果）

把 S=QK^T 换成 WMMA（16×16×16），O=PV 仍是标量。预期变快，实测 **0.121 → 0.574 ms，回退 4.7×**。

**根因**：

1. **O 仍是标量**：每 warp 16 行 query（WM=16），softmax 与 O 阶段只有 `lane<16` 的 16 线程活跃，其余 16 线程空转；全 block 活跃线程只有 64，不到 v0 的 256。
2. **store/load 开销倒挂**：S 的 WMMA 结果要 store 进 shared、softmax 再逐元素读回，这份搬运在小规模下比省下的计算还贵。

**结论**：FlashAttention 的 tensor core 优势是「两条 GEMM 一起搬」才成立，只搬一条 = 纯负收益。

## v2：完整形态（S 与 O 都 WMMA）

- S=QK^T 与 O=PV 都走 `wmma::mma_sync`，softmax 里 P 直接转 f16 回填 shared，作下一轮 O 的 A 矩阵。
- **rescale 用 store/load 方式**：O fragment store 进 shared → `lane<16` 按行乘 `alpha` → load 回 accumulator。不硬编码 wmma fragment 布局，靠 shared 中转，正确性优先。
- 结果：**0.121 → 0.043 ms，约 2.8×**，且 max|diff| 2.5e-6（half 精度上限内）。

### 关键实现点

1. **动态共享内存**：Qs/Ks/Vs(half) + Ss/Ps/Osh/alpha_sh，共约 64 KB，超静态 48 KB 上限，走 `extern __shared__` + `cudaFuncSetAttribute(MaxDynamicSharedMemorySize)`。
2. **K^T 用 col_major**：B fragment 从 `Ks[n*16*D + k*16]` 按 `col_major` 读，等价于读 K 的转置，省一次显式转置。
3. **P 转 f16 回填**：softmax 算出 p 后 `__float2half` 存 Ps，作为 O=PV 的 A fragment，P 值域 (0,1]，half 足够。

## 边界说明（诚实）

S=256 规模偏小，tensor core 优势没拉满——v2 里 rescale 的 store/load、Ps 回填仍是固定开销，占比偏高。要看到教科书级加速，把 S 放大到 ≥1024 再对比，届时 QK^T 的 O(S²) 计算量会完全压过这些固定开销。

## 编译与运行

```bat
build.bat v0 run
build.bat v1 run
build.bat v2 run
```

每个版本带 CPU 参考实现 + 逐元素校验，输出耗时与 max|gpu-cpu|。
