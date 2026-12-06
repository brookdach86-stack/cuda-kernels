// @Author: Wain (brookdach86-stack@users.noreply.github.com)
// @GitHub: https://github.com/brookdach86-stack
// @Note: FlashAttention CUDA v1 —— S=QK^T 用 WMMA tensor core，O=PV 标量，online softmax
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;

#define D 64            // head_dim
#define BM 64           // block 管 64 行 query
#define BN 64           // K/V 块
#define BLOCK 128       // 4 warps
#define WM 16           // 每 warp 管 16 行 query
#define NW (BLOCK / 32) // warp 数

__global__ void flash_attn_v1(const half *Q, const half *K, const half *V,
                              half *O, int M, int S, float scale)
{
    extern __shared__ char smem[];
    half *Qs = (half *)smem;            // BM*D
    half *Ks = Qs + BM * D;             // BN*D
    half *Vs = Ks + BN * D;             // BN*D
    float *Ss = (float *)(Vs + BN * D); // NW*WM*BN
    float *Os = Ss + NW * WM * BN;      // NW*WM*D

    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int block_row = blockIdx.x * BM;

    // 1. 加载 Q 块进 shared
    for (int i = threadIdx.x; i < BM * D; i += BLOCK)
    {
        int r = i / D, c = i % D;
        Qs[r * D + c] = (block_row + r < M) ? Q[(size_t)(block_row + r) * D + c] : __float2half(0.0f);
    }

    // 2. 每 warp 从 Qs 读自己的 16 行 -> 4 个 A fragment
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> q_frag[4];
    for (int k = 0; k < 4; k++)
        wmma::load_matrix_sync(q_frag[k], &Qs[warp * WM * D + k * 16], D);

    // 3. 初始化 O 累加器、m、l
    float m = -INFINITY;
    float l = 0.0f;
    for (int i = lane; i < WM * D; i += 32)
        Os[warp * WM * D + i] = 0.0f;
    __syncthreads();

    int key_base = (block_row / S) * S; // 所属 (b,h) 的 key 起始

    // 4. 循环 key 块
    for (int n0 = 0; n0 < S; n0 += BN)
    {
        for (int i = threadIdx.x; i < BN * D; i += BLOCK)
        {
            int r = i / D, c = i % D;
            Ks[r * D + c] = K[(size_t)(key_base + n0 + r) * D + c];
            Vs[r * D + c] = V[(size_t)(key_base + n0 + r) * D + c];
        }
        __syncthreads();

        // 4a. S = Q @ K^T，用 WMMA
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag[4];
        for (int n = 0; n < 4; n++)
            wmma::fill_fragment(s_frag[n], 0.0f);
        for (int k = 0; k < 4; k++)
        {
            for (int n = 0; n < 4; n++)
            {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> k_frag;
                wmma::load_matrix_sync(k_frag, &Ks[n * 16 * D + k * 16], D);
                wmma::mma_sync(s_frag[n], q_frag[k], k_frag, s_frag[n]);
            }
        }
        for (int n = 0; n < 4; n++)
            wmma::store_matrix_sync(&Ss[warp * WM * BN + n * 16], s_frag[n], BN, wmma::mem_row_major);

        // 4b. online softmax + O = P @ V（每 lane 一行，16 lane 活跃）
        if (lane < WM)
        {
            int r = lane;
            float mx = -INFINITY;
            for (int j = 0; j < BN; j++)
                mx = fmaxf(mx, Ss[(warp * WM + r) * BN + j]);
            float m_new = fmaxf(m, mx);
            float alpha = expf(m - m_new);
            float *orow = &Os[(warp * WM + r) * D];
            for (int d = 0; d < D; d++)
                orow[d] *= alpha;
            float l_new = 0.0f;
            for (int j = 0; j < BN; j++)
            {
                float p = expf(Ss[(warp * WM + r) * BN + j] * scale - m_new);
                l_new += p;
                for (int d = 0; d < D; d++)
                    orow[d] += p * __half2float(Vs[j * D + d]);
            }
            l = alpha * l + l_new;
            m = m_new;
        }
        __syncthreads();
    }

    // 5. O /= l，store
    if (lane < WM)
    {
        int r = lane;
        int row = block_row + warp * WM + r;
        if (row < M)
        {
            float *orow = &Os[(warp * WM + r) * D];
            for (int d = 0; d < D; d++)
                O[(size_t)row * D + d] = __float2half(orow[d] / l);
        }
    }
}

void cpu_attention(const half *Q, const half *K, const half *V, float *O,
                   int M, int S, float scale)
{
    for (int row = 0; row < M; row++)
    {
        int key_base = (row / S) * S;
        float m = -INFINITY;
        for (int n = 0; n < S; n++)
        {
            float s = 0.0f;
            for (int d = 0; d < D; d++)
                s += __half2float(Q[row * D + d]) * __half2float(K[(key_base + n) * D + d]);
            s *= scale;
            if (s > m)
                m = s;
        }
        float l = 0.0f;
        float o[D];
        for (int d = 0; d < D; d++)
            o[d] = 0.0f;
        for (int n = 0; n < S; n++)
        {
            float s = 0.0f;
            for (int d = 0; d < D; d++)
                s += __half2float(Q[row * D + d]) * __half2float(K[(key_base + n) * D + d]);
            float p = expf(s * scale - m);
            l += p;
            for (int d = 0; d < D; d++)
                o[d] += p * __half2float(V[(key_base + n) * D + d]);
        }
        for (int d = 0; d < D; d++)
            O[row * D + d] = o[d] / l;
    }
}

int check(const half *g, const float *c, int n, float eps)
{
    float max_diff = 0.0f;
    for (int i = 0; i < n; i++)
    {
        float d = fabsf(__half2float(g[i]) - c[i]);
        if (d > max_diff)
            max_diff = d;
    }
    printf("max|gpu-cpu| = %e\n", max_diff);
    return max_diff < eps;
}

int main()
{
    int B = 1, H = 4, S = 256;
    int M = B * H * S;
    int N = M * D;
    float scale = 1.0f / sqrtf((float)D);

    half *Q = (half *)malloc(N * sizeof(half));
    half *K = (half *)malloc(N * sizeof(half));
    half *V = (half *)malloc(N * sizeof(half));
    for (int i = 0; i < N; i++)
    {
        Q[i] = __float2half(((float)rand() / RAND_MAX - 0.5f) * 0.1f);
        K[i] = __float2half(((float)rand() / RAND_MAX - 0.5f) * 0.1f);
        V[i] = __float2half(((float)rand() / RAND_MAX - 0.5f) * 0.1f);
    }

    half *dQ, *dK, *dV, *dO;
    cudaMalloc(&dQ, N * sizeof(half));
    cudaMalloc(&dK, N * sizeof(half));
    cudaMalloc(&dV, N * sizeof(half));
    cudaMalloc(&dO, N * sizeof(half));
    cudaMemcpy(dQ, Q, N * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(dK, K, N * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(dV, V, N * sizeof(half), cudaMemcpyHostToDevice);

    int grid = M / BM;
    // 精确字节数：Qs/Ks/Vs 为 half，Ss/Os 为 float
    size_t smem = (size_t)(BM + 2 * BN) * D * sizeof(half) + (size_t)NW * WM * (BN + D) * sizeof(float);

    cudaFuncSetAttribute(flash_attn_v1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);

    for (int w = 0; w < 5; w++)
        flash_attn_v1<<<grid, BLOCK, smem>>>(dQ, dK, dV, dO, M, S, scale);
    cudaDeviceSynchronize();
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        printf("KERNEL ERR: %s\n", cudaGetErrorString(err));

    cudaEvent_t s, e;
    cudaEventCreate(&s);
    cudaEventCreate(&e);
    cudaEventRecord(s);
    for (int w = 0; w < 20; w++)
        flash_attn_v1<<<grid, BLOCK, smem>>>(dQ, dK, dV, dO, M, S, scale);
    cudaEventRecord(e);
    cudaEventSynchronize(e);
    float t;
    cudaEventElapsedTime(&t, s, e);
    printf("GPU v1: %.3f ms (20 reps, avg)\n", t / 20.0);

    half *gpuO = (half *)malloc(N * sizeof(half));
    cudaMemcpy(gpuO, dO, N * sizeof(half), cudaMemcpyDeviceToHost);
    float *cpuO = (float *)malloc(N * sizeof(float));
    cpu_attention(Q, K, V, cpuO, M, S, scale);
    printf(check(gpuO, cpuO, N, 5e-2f) ? "PASS\n" : "FAIL\n");

    free(Q);
    free(K);
    free(V);
    free(gpuO);
    free(cpuO);
    cudaFree(dQ);
    cudaFree(dK);
    cudaFree(dV);
    cudaFree(dO);
    return 0;
}