// @Author: Wain (brookdach86-stack@users.noreply.github.com)
// @GitHub: https://github.com/brookdach86-stack
// @Note: 本代码为原创，转载请注明来源。基于学习路径迭代：CSAPP Lab → CUDA Kernel → Triton → LLM Inference
//
// W4A16 GEMM v2：float4 读 A + uint32 批量解包 W + shared padding
// 相对 v1：A/W 的 global 读向量化（4 个/8 个一批），shared 加 +1 列消除 bank conflict
// 向量读、标量写：float4 读 global 需 16B 对齐；写入带 padding 的 shared 后不再对齐，故拆 4 标量

#include "common.cuh"

constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 32;
constexpr int TM = 8;
constexpr int TN = 8;

__global__ void int4_gemm_v2(const float *__restrict__ A,
                             const unsigned char *__restrict__ Wpack,
                             const float *__restrict__ scales,
                             float *__restrict__ C,
                             int M, int N, int K)
{
    __shared__ float As[BM][BK + 1];
    __shared__ float Ws[BK][BN + 1];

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
        // A 的 float4 向量化搬运
        for (int v = tid; v < BM * BK / 4; v += nthreads)
        {
            int e = v * 4;
            int r = e / BK, c = e % BK;
            int gr = m0 + r, gc = k0 + c;
            if (gr < M)
            {
                float4 t = *reinterpret_cast<const float4 *>(&A[gr * K + gc]);
                As[r][c + 0] = t.x;
                As[r][c + 1] = t.y;
                As[r][c + 2] = t.z;
                As[r][c + 3] = t.w;
            }
            else
            {
                As[r][c + 0] = As[r][c + 1] = As[r][c + 2] = As[r][c + 3] = 0.0f;
            }
        }

        __syncthreads();

        // W 的 uint32 批量解包（一次 8 个 nibble）
        for (int v = tid; v < BN * (BK / 8); v += nthreads)
        {
            int nn = v / (BK / 8), kg = v % (BK / 8);
            int gn = n0 + nn, gk0 = k0 + kg * 8;
            if (gn < N)
            {
                unsigned int u = *reinterpret_cast<const unsigned int *>(
                    &Wpack[gn * (K / 2) + (gk0 >> 1)]);
                float s = scales[gn * (K / GROUP_SIZE) + gk0 / GROUP_SIZE];
                dequant8_store(u, s, &Ws[kg * 8][nn], BN + 1);
            }
            else
            {
                for (int t = 0; t < 8; ++t)
                    Ws[kg * 8 + t][nn] = 0.0f;
            }
        }

        __syncthreads();

        // 内层外积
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

        __syncthreads();
    }

    // 写回 C
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j)
        {
            int gm = m0 + ty * TM + i, gn = n0 + tx * TN + j;
            if (gm < M && gn < N)
                C[gm * N + gn] = acc[i][j];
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

    printf("W4A16 GEMM v2 (vectorized load + padding)  M=%d N=%d K=%d  BM=%d BN=%d BK=%d\n",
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
        int4_gemm_v2<<<grid, block>>>(dA, dWpack, dScales, dC, M, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());

    Timer t;
    t.start();
    for (int i = 0; i < REPS; ++i)
        int4_gemm_v2<<<grid, block>>>(dA, dWpack, dScales, dC, M, N, K);
    t.stop();

    CHECK_CUDA(cudaMemcpy(hC, dC, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));

    float err_kernel = max_abs_diff(hC, hCref, (size_t)M * N);
    float err_quant = max_abs_diff(hCref, hCfp, (size_t)M * N);
    float scale_ref = max_abs(hCfp, (size_t)M * N);

    printf("--- 正确性 ---\n");
    printf("kernel vs 反量化参考 max|diff| = %.4e\n", err_kernel);
    printf("量化误差 vs fp32 参考   max|diff| = %.4e  (相对 %.2f%%)\n",
           err_quant, 100.0f * err_quant / scale_ref);
    printf("--- 性能 ---\n");
    printf("单次平均 %.3f ms  (warmup=%d reps=%d)\n", t.ms / REPS, WARMUP, REPS);

    FILE *fp = fopen("bench_int4_v2.csv", "a");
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