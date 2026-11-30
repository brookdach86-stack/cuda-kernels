// @Author: Wain (brookdach86-stack@users.noreply.github.com)
// @GitHub: https://github.com/brookdach86-stack
// @Note: 本代码为原创，转载请注明来源。基于学习路径迭代：CSAPP Lab → CUDA Kernel → Triton → LLM Inference
//
// W4A16 GEMM v0（地基版）：每线程算一个输出元素，边算边从 int4 解包反量化。
// 这是最慢但最容易验证正确的基线。后续 v1/v2/v3 由首席在此基础上迭代：
//   v1：shared memory 分块 + 反量化结果暂存
//   v2：向量化加载 int4（一次读 8 个 nibble）+ 寄存器复用
//   v3：mma.sync m16n8k64 s4 PTX（真正的 int4 张量核）

#include "common.cuh"

__global__ void int4_gemm_v0(const float *__restrict__ A,
                             const unsigned char *__restrict__ Wpack,
                             const float *__restrict__ scales,
                             float *__restrict__ C,
                             int M, int N, int K)
{
    int m = blockIdx.y * blockDim.y + threadIdx.y;
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || n >= N)
        return;

    const float *arow = A + (size_t)m * K;
    const unsigned char *wrow = Wpack + (size_t)n * (K / 2);
    const float *srow = scales + (size_t)n * (K / GROUP_SIZE);

    float acc = 0.0f;
    for (int k = 0; k < K; ++k)
    {
        unsigned char byte = wrow[k >> 1];
        int q = (k & 1) ? (int)((byte >> 4) & 0xF) : (int)(byte & 0xF);
        float w = (float)(q - 8) * srow[k / GROUP_SIZE];
        acc += arow[k] * w;
    }
    C[(size_t)m * N + n] = acc;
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

    printf("W4A16 GEMM v0  M=%d N=%d K=%d  group=%d\n", M, N, K, GROUP_SIZE);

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

    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);

    for (int i = 0; i < WARMUP; ++i)
        int4_gemm_v0<<<grid, block>>>(dA, dWpack, dScales, dC, M, N, K);
    CHECK_CUDA(cudaDeviceSynchronize());

    Timer t;
    t.start();
    for (int i = 0; i < REPS; ++i)
        int4_gemm_v0<<<grid, block>>>(dA, dWpack, dScales, dC, M, N, K);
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

    FILE *fp = fopen("bench_int4_v0.csv", "a");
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