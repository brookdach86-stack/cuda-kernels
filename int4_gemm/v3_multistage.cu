// @Author: Wain (brookdach86-stack@users.noreply.github.com)
// @GitHub: https://github.com/brookdach86-stack
// @Note: 本代码为原创，转载请注明来源。基于学习路径迭代：CSAPP Lab → CUDA Kernel → Triton → LLM Inference
//
// W4A16 GEMM v3：mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32
// 原生 int4 张量核要求 A、B 同为 int4，故 A 也必须量化

#include "common.cuh"
#include <cuda_pipeline.h>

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
    constexpr int STAGES = 2;
    constexpr int SUB_PER_G = GROUP_SIZE / V3_MK; // 每个 group 内的 64-k 块数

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
    const int nb_local = warp * 8 + gid;

    __shared__ unsigned int As_s[STAGES][V3_BM][V3_MK / 8];
    __shared__ unsigned int Ws_s[STAGES][V3_BN][V3_MK / 8];

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;

    const int N_SUB = G * SUB_PER_G; // 总的 64-k 块数
    const int n0_tile = blockIdx.x * V3_BN;

    // 异步搬 A/W 到第 s 个缓冲
    auto load = [&](int s, int kk)
    {
        const int tid = threadIdx.x;

        // A: 16 行, 每线程 1 个 int
        const int ar = tid >> 3;
        const int ac = tid & 7;
        const int gr_ = m0 + ar;
        if (gr_ < M)
            __pipeline_memcpy_async(&As_s[s][ar][ac],
                                    reinterpret_cast<const unsigned int *>(Apack + (size_t)gr_ * (K / 2) + (kk >> 1)) + ac, 4);
        else
            As_s[s][ar][ac] = 0u;

        // W：32 行 × 8 个 unsigned int，每线程 2 个
        const int wr = tid >> 3;
        const int wc = tid & 7;
        const int wcol0 = n0_tile + wr;
        const int wcol1 = wcol0 + 16;
        if (wcol0 < N)
            __pipeline_memcpy_async(&Ws_s[s][wr][wc],
                                    reinterpret_cast<const unsigned int *>(Wpack + (size_t)wcol0 * (K / 2) + (kk >> 1)) + wc, 4);
        else
            Ws_s[s][wr][wc] = 0u;
        if (wcol1 < N)
            __pipeline_memcpy_async(&Ws_s[s][wr + 16][wc],
                                    reinterpret_cast<const unsigned int *>(Wpack + (size_t)wcol1 * (K / 2) + (kk >> 1)) + wc, 4);
        else
            Ws_s[s][wr + 16][wc] = 0u;
    };

    // 预热: 先搬第 0 块
    load(0, 0);
    __pipeline_commit();

    for (int it = 0; it < N_SUB; ++it)
    {
        const int s = it & (STAGES - 1);

        // 预取下一块
        if (it + 1 < N_SUB)
        {
            load((it + 1) & (STAGES - 1), (it + 1) * V3_MK);
            __pipeline_commit();
        }

        // 等当前块数据就绪
        __pipeline_wait_prior(it + 1 < N_SUB ? STAGES - 1 : 0);
        __syncthreads();

        // mma 从 shared 读
        unsigned int a0 = As_s[s][gid][tig];
        unsigned int a1 = As_s[s][gid + 8][tig];
        unsigned int a2 = As_s[s][gid][tig + 4];
        unsigned int a3 = As_s[s][gid + 8][tig + 4];
        unsigned int b0 = Ws_s[s][nb_local][tig];
        unsigned int b1 = Ws_s[s][nb_local][tig + 4];
        mma_s4(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);

        // 每 SUB_PER_G 个块做完一次 scale 反量化
        if (it % SUB_PER_G == SUB_PER_G - 1)
        {
            const int g = it / SUB_PER_G;
            const float sa0 = (r0 < M) ? As[(size_t)r0 * G + g] : 0.0f;
            const float sa1 = (r1 < M) ? As[(size_t)r1 * G + g] : 0.0f;
            const float sw0 = (cA < N) ? Wsc[(size_t)cA * G + g] : 0.0f;
            const float sw1 = (cB < N) ? Wsc[(size_t)cB * G + g] : 0.0f;
            f0 += (float)c0 * sa0 * sw0;
            f1 += (float)c1 * sa0 * sw1;
            f2 += (float)c2 * sa1 * sw0;
            f3 += (float)c3 * sa1 * sw1;
            c0 = c1 = c2 = c3 = 0;
        }

        __syncthreads();
    }

    __shared__ float Cs[V3_BM][V3_BN + 1]; // 临时 C, +1 列避免 bank 冲突

    const int col = warp * 8 + tig * 2;

    Cs[gid][col] = f0;
    Cs[gid][col + 1] = f1;
    Cs[gid + 8][col] = f2;
    Cs[gid + 8][col + 1] = f3;

    __syncthreads();

    const int r = threadIdx.x / 8;
    const int c4 = threadIdx.x % 8;
    float4 v;
    v.x = Cs[r][c4 * 4 + 0];
    v.y = Cs[r][c4 * 4 + 1];
    v.z = Cs[r][c4 * 4 + 2];
    v.w = Cs[r][c4 * 4 + 3];

    const int gr = m0 + r;
    const int gc = blockIdx.x * V3_BN + c4 * 4;
    if (gr < M)
    {
        *reinterpret_cast<float4 *>(&C[(size_t)gr * N + gc]) = v;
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
    if (K % GROUP_SIZE != 0)
    {
        fprintf(stderr, "K 必须是 %d 的倍数\n", GROUP_SIZE);
        return 1;
    }

    printf("W4A16 GEMM v3_multi-stage (cp.async)  M=%d N=%d K=%d  m16n8k64\n", M, N, K);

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

    FILE *fp = fopen("bench_int4_v3_ms.csv", "a");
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