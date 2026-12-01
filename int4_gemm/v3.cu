// @Author: Wain (brookdach86-stack@users.noreply.github.com)
// @GitHub: https://github.com/brookdach86-stack
// @Note: 本代码为原创，转载请注明来源。基于学习路径迭代：CSAPP Lab → CUDA Kernel → Triton → LLM Inference
//
// W4A16 GEMM v3：mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32
// 原生 int4 张量核要求 A、B 同为 int4，故 A 也必须量化

#include "common.cuh"

constexpr int V3_BM = 16;
constexpr int V3_BN = 32;
constexpr int V3_WARPS = 4;
constexpr int V3_MK = 64;

__device__ __forceinline__ unsigned int pack_load(const unsigned char *p, int row, int k, int K)
{
    return *reinterpret_cast<const unsigned int *>(p + (size_t)row * (K / 2) + (k >> 1));
}

static void offset_to_twos_complement(unsigned char *packed, size_t nbytes)
{
    for (size_t i = 0; i < nbytes; ++i)
        packed[i] ^= 0x88;
}

__device__ __forceinline__ void mma_s4(int &c0, int &c1, int &c2, int &c3,
                                       unsigned int a0, unsigned int a1,
                                       unsigned int a2, unsigned int a3,
                                       unsigned int b0, unsigned int b1)
{
#ifndef __INTELLISENSE__
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__global__ void int4_gemm_v3(const unsigned char *__restrict__ Apack,
                             const float *__restrict__ As,
                             const unsigned char *__restrict__ Wpack,
                             const float *__restrict__ Wsc,
                             float *__restrict__ C,
                             int M, int N, int K)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    const int m0 = blockIdx.y * V3_BM;
    const int n0 = blockIdx.x * V3_BN + warp * 8;
    const int G = K / GROUP_SIZE;

    const int r0 = m0 + gid;
    const int r1 = r0 + 8;
    const int cA = n0 + tig * 2;
    const int cB = cA + 1;
    const int nb = n0 + gid;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;

    for (int g = 0; g < G; ++g)
    {
        int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        for (int sub = 0; sub < GROUP_SIZE / V3_MK; ++sub)
        {
            const int kk = g * GROUP_SIZE + sub * V3_MK;
            const int ka = kk + tig * 8;
            const int kb = ka + 32;

            unsigned int a0 = (r0 < M) ? pack_load(Apack, r0, ka, K) : 0u;
            unsigned int a1 = (r1 < M) ? pack_load(Apack, r1, ka, K) : 0u;
            unsigned int a2 = (r0 < M) ? pack_load(Apack, r0, kb, K) : 0u;
            unsigned int a3 = (r1 < M) ? pack_load(Apack, r1, kb, K) : 0u;
            unsigned int b0 = (nb < N) ? pack_load(Wpack, nb, ka, K) : 0u;
            unsigned int b1 = (nb < N) ? pack_load(Wpack, nb, kb, K) : 0u;

            mma_s4(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }

        const float sa0 = (r0 < M) ? As[(size_t)r0 * G + g] : 0.0f;
        const float sa1 = (r1 < M) ? As[(size_t)r1 * G + g] : 0.0f;
        const float sw0 = (cA < N) ? Wsc[(size_t)cA * G + g] : 0.0f;
        const float sw1 = (cB < N) ? Wsc[(size_t)cB * G + g] : 0.0f;

        f0 += (float)c0 * sa0 * sw0;
        f1 += (float)c1 * sa0 * sw1;
        f2 += (float)c2 * sa1 * sw0;
        f3 += (float)c3 * sa1 * sw1;
    }

    if (r0 < M && cA < N)
        C[(size_t)r0 * N + cA] = f0;
    if (r0 < M && cB < N)
        C[(size_t)r0 * N + cB] = f1;
    if (r1 < M && cA < N)
        C[(size_t)r1 * N + cA] = f2;
    if (r1 < M && cB < N)
        C[(size_t)r1 * N + cB] = f3;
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
    if (K % GROUP_SIZE != 0)
    {
        fprintf(stderr, "K 必须是 %d 的倍数\n", GROUP_SIZE);
        return 1;
    }

    printf("W4A16 GEMM v3 (native s4 tensor core)  M=%d N=%d K=%d  m16n8k64\n", M, N, K);

    const int GA = K / GROUP_SIZE;

    float *hA = (float *)malloc((size_t)M * K * sizeof(float));
    float *hW = (float *)malloc((size_t)N * K * sizeof(float));
    float *hAref = (float *)malloc((size_t)M * K * sizeof(float));
    float *hWref = (float *)malloc((size_t)N * K * sizeof(float));
    float *hC = (float *)malloc((size_t)M * N * sizeof(float));
    float *hCref = (float *)malloc((size_t)M * N * sizeof(float));
    float *hCfp = (float *)malloc((size_t)M * N * sizeof(float));
    unsigned char *hApack = (unsigned char *)malloc((size_t)M * (K / 2));
    unsigned char *hWpack = (unsigned char *)malloc((size_t)N * (K / 2));
    float *hAsc = (float *)malloc((size_t)M * GA * sizeof(float));
    float *hWsc = (float *)malloc((size_t)N * GA * sizeof(float));

    fill_inputs(hA, hW, M, N, K, 2026);
    quantize_pack_int4(hA, M, K, hApack, hAsc, hAref);
    quantize_pack_int4(hW, N, K, hWpack, hWsc, hWref);
    offset_to_twos_complement(hApack, (size_t)M * (K / 2));
    offset_to_twos_complement(hWpack, (size_t)N * (K / 2));

    cpu_gemm_ref(hAref, hWref, hCref, M, N, K);
    cpu_gemm_ref(hA, hW, hCfp, M, N, K);

    unsigned char *dApack, *dWpack;
    float *dAsc, *dWsc, *dC;
    CHECK_CUDA(cudaMalloc(&dApack, (size_t)M * (K / 2)));
    CHECK_CUDA(cudaMalloc(&dWpack, (size_t)N * (K / 2)));
    CHECK_CUDA(cudaMalloc(&dAsc, (size_t)M * GA * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dWsc, (size_t)N * GA * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dC, (size_t)M * N * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(dApack, hApack, (size_t)M * (K / 2), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dWpack, hWpack, (size_t)N * (K / 2), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dAsc, hAsc, (size_t)M * GA * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dWsc, hWsc, (size_t)N * GA * sizeof(float), cudaMemcpyHostToDevice));

    dim3 block(32 * V3_WARPS);
    dim3 grid((N + V3_BN - 1) / V3_BN, (M + V3_BM - 1) / V3_BM);

    for (int i = 0; i < WARMUP; ++i)
        int4_gemm_v3<<<grid, block>>>(dApack, dAsc, dWpack, dWsc, dC, M, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());

    Timer t;
    t.start();
    for (int i = 0; i < REPS; ++i)
        int4_gemm_v3<<<grid, block>>>(dApack, dAsc, dWpack, dWsc, dC, M, N, K);
    t.stop();

    CHECK_CUDA(cudaMemcpy(hC, dC, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));

    float err_kernel = max_abs_diff(hC, hCref, (size_t)M * N);
    float err_quant = max_abs_diff(hCref, hCfp, (size_t)M * N);
    float scale_ref = max_abs(hCfp, (size_t)M * N);

    printf("--- 正确性 ---\n");
    printf("kernel vs A/W 反量化参考 max|diff| = %.4e\n", err_kernel);
    printf("int4(A+W) 量化误差 vs fp32   max|diff| = %.4e  (相对 %.2f%%)\n",
           err_quant, 100.0f * err_quant / scale_ref);
    printf("--- 性能 ---\n");
    printf("单次平均 %.3f ms  (warmup=%d reps=%d)\n", t.ms / REPS, WARMUP, REPS);

    FILE *fp = fopen("bench_int4_v3.csv", "a");
    if (fp)
    {
        fprintf(fp, "M,N,K,ms,kernel_err,quant_err\n");
        fprintf(fp, "%d,%d,%d,%.3f,%.4e,%.4e\n", M, N, K, t.ms / REPS, err_kernel, err_quant);
        fclose(fp);
    }

    free(hA);
    free(hW);
    free(hAref);
    free(hWref);
    free(hC);
    free(hCref);
    free(hCfp);
    free(hApack);
    free(hWpack);
    free(hAsc);
    free(hWsc);
    cudaFree(dApack);
    cudaFree(dWpack);
    cudaFree(dAsc);
    cudaFree(dWsc);
    cudaFree(dC);
    return 0;
}