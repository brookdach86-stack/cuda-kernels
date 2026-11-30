// @Author: Wain (brookdach86-stack@users.noreply.github.com)
// @GitHub: https://github.com/brookdach86-stack
// @Note: 本代码为原创，转载请注明来源。基于学习路径迭代：CSAPP Lab → CUDA Kernel → Triton → LLM Inference
//
// W4A16 GEMM v1：shared memory 分块。
// 与 v0 的本质差别：v0 里 A 被每个输出元素重读 N 次；v1 里每个 block 只把
// A 的 BM×BK 和 W 的 BK×BN 从 global 读一次，读量从 O(M*N*K) 降到 O(M*K + N*K)。
//
// 分块布局：
//   block 负责 C 的 BM×BN 一个 tile，沿 K 方向滑 K/BK 步
//   As[BM][BK] <- A[m0..m0+BM)[k0..k0+BK)          （float，直接从 global 搬）
//   Ws[BK][BN] <- W[n0..n0+BN)[k0..k0+BK) 转置    （搬运时就解包 int4 + 乘 scale）
//   每线程算 TM×TN 个输出，寄存器 acc[TM][TN] 累积

#include "common.cuh"

constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 32;
constexpr int TM = 8;
constexpr int TN = 8;

__global__ void int4_gemm_v1(const float *__restrict__ A,
                             const unsigned char *__restrict__ Wpack,
                             const float *__restrict__ scales,
                             float *__restrict__ C,
                             int M, int N, int K)
{
    __shared__ float As[BM][BK];
    __shared__ float Ws[BK][BN];

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int nthreads = blockDim.x * blockDim.y;

    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    float acc[TM][TN];
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j)
            acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK)
    {
        // 步骤 1：协作搬运 A 的 BM×BK tile（越界补 0）
        for (int idx = tid; idx < BM * BK; idx += nthreads)
        {
            int r = idx / BK;
            int c = idx % BK;
            int gr = m0 + r;
            int gc = k0 + c;
            As[r][c] = (gr < M) ? A[(size_t)gr * K + gc] : 0.0f;
        }

        // 步骤 2：协作搬运 W 的 BK×BN tile，边搬边解包 int4 并乘 scale
        // W 是 N×K 行主序，这里转成 Ws[k][n]，让内层按 k 连续读
        for (int idx = tid; idx < BK * BN; idx += nthreads)
        {
            int kk = idx / BN;
            int nn = idx % BN;
            int gn = n0 + nn;
            int gk = k0 + kk;
            float w = 0.0f;
            if (gn < N)
            {
                unsigned char byte = Wpack[(size_t)gn * (K / 2) + (gk >> 1)];
                int q = (gk & 1) ? (int)((byte >> 4) & 0xF) : (int)(byte & 0xF);
                w = (float)(q - 8) * scales[(size_t)gn * (K / GROUP_SIZE) + (gk / GROUP_SIZE)];
            }
            Ws[kk][nn] = w;
        }

        // 步骤 3：同步，保证 tile 搬完再算
        __syncthreads();

        // 步骤 4：内层 k 循环，寄存器分块累加
        // a_reg[TM] 来自 As 的一列，b_reg[TN] 来自 Ws 的一行，做 TM×TN 外积
        for (int kk = 0; kk < BK; ++kk)
        {
            float a_reg[TM];
            float b_reg[TN];
            for (int i = 0; i < TM; ++i)
                a_reg[i] = As[ty * TM + i][kk];
            for (int j = 0; j < TN; ++j)
                b_reg[j] = Ws[kk][tx * TN + j];
            for (int i = 0; i < TM; ++i)
                for (int j = 0; j < TN; ++j)
                    acc[i][j] += a_reg[i] * b_reg[j];
        }

        // 步骤 5：同步，保证所有线程算完再覆盖 tile
        __syncthreads();
    }

    // 步骤 6：写回 C
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j)
        {
            int gm = m0 + ty * TM + i;
            int gn = n0 + tx * TN + j;
            if (gm < M && gn < N)
                C[(size_t)gm * N + gn] = acc[i][j];
        }
}

int main(int argc, char **argv)
{
    int M = 512, N = 512, K = 512;
    if (argc >= 4)
    {
        M = atoi(argv[1]);
        N = atoi(argv[2]);
        K = atoi(argv[3]);
    }
    if (K % GROUP_SIZE != 0 || K % BK != 0)
    {
        fprintf(stderr, "K 必须是 %d 的倍数且是 %d 的倍数\n", GROUP_SIZE, BK);
        return 1;
    }

    printf("W4A16 GEMM v1 (shared memory tiling)  M=%d N=%d K=%d  BM=%d BN=%d BK=%d\n",
           M, N, K, BM, BN, BK);

    float *hA = (float *)malloc((size_t)M * K * sizeof(float));
    float *hW = (float *)malloc((size_t)N * K * sizeof(float));
    float *hWref = (float *)malloc((size_t)N * K * sizeof(float));
    float *hC = (float *)malloc((size_t)M * N * sizeof(float));
    float *hCref = (float *)malloc((size_t)M * N * sizeof(float));
    float *hCfp = (float *)malloc((size_t)M * N * sizeof(float));
    unsigned char *hWpack = (unsigned char *)malloc((size_t)N * (K / 2));
    float *hScales = (float *)malloc((size_t)N * (K / GROUP_SIZE) * sizeof(float));

    fill_inputs(hA, hW, M, N, K, 2026);
    quantize_pack_int4(hW, N, K, hWpack, hScales, hWref);

    cpu_gemm_ref(hA, hWref, hCref, M, N, K);
    cpu_gemm_ref(hA, hW, hCfp, M, N, K);

    float *dA, *dScales, *dC;
    unsigned char *dWpack;
    CHECK_CUDA(cudaMalloc(&dA, (size_t)M * K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dWpack, (size_t)N * (K / 2)));
    CHECK_CUDA(cudaMalloc(&dScales, (size_t)N * (K / GROUP_SIZE) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dC, (size_t)M * N * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(dA, hA, (size_t)M * K * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dWpack, hWpack, (size_t)N * (K / 2), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dScales, hScales, (size_t)N * (K / GROUP_SIZE) * sizeof(float), cudaMemcpyHostToDevice));

    dim3 block(BN / TN, BM / TM);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);

    for (int i = 0; i < WARMUP; ++i)
        int4_gemm_v1<<<grid, block>>>(dA, dWpack, dScales, dC, M, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());

    Timer t;
    t.start();
    for (int i = 0; i < REPS; ++i)
        int4_gemm_v1<<<grid, block>>>(dA, dWpack, dScales, dC, M, N, K);
    t.stop();

    CHECK_CUDA(cudaMemcpy(hC, dC, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));

    float err_kernel = max_abs_diff(hC, hCref, (size_t)M * N);
    float err_quant = max_abs_diff(hCref, hCfp, (size_t)M * N);
    float scale_ref = max_abs(hCfp, (size_t)M * N);

    printf("--- 正确性 ---\n");
    printf("kernel vs 反量化参考 max|diff| = %.4e  (应接近 0)\n", err_kernel);
    printf("量化误差 vs fp32 参考   max|diff| = %.4e  (相对 %.2f%%)\n",
           err_quant, 100.0f * err_quant / scale_ref);
    printf("--- 性能 ---\n");
    printf("单次平均 %.3f ms  (warmup=%d reps=%d)\n", t.ms / REPS, WARMUP, REPS);

    FILE *fp = fopen("bench_int4_v1.csv", "a");
    if (fp)
    {
        fprintf(fp, "M,N,K,ms,kernel_err,quant_err\n");
        fprintf(fp, "%d,%d,%d,%.3f,%.4e,%.4e\n", M, N, K, t.ms / REPS, err_kernel, err_quant);
        fclose(fp);
    }

    free(hA);
    free(hW);
    free(hWref);
    free(hC);
    free(hCref);
    free(hCfp);
    free(hWpack);
    free(hScales);
    cudaFree(dA);
    cudaFree(dWpack);
    cudaFree(dScales);
    cudaFree(dC);
    return 0;
}