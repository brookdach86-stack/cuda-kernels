// @Author: Wain (brookdach86-stack@users.noreply.github.com)
// @GitHub: https://github.com/brookdach86-stack
// @Note: FlashAttention CUDA v2 —— S=QK^T 与 O=PV 都用 WMMA tensor core，online softmax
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

__global__ void flash_attn_v2(const half *Q, const half *K, const half *V,
                              half *O, int M, int S, float scale)
{
    extern __shared__ char smem[];
    half *Qs = (half *)smem;                   // BM*D
    half *Ks = Qs + BM * D;                    // BN*D
    half *Vs = Ks + BN * D;                    // BN*D
    float *Ss = (float *)(Vs + BN * D);        // NW*WM*BN
    half *Ps = (half *)(Ss + NW * WM * BN);    // NW*WM*BN
    float *Osh = (float *)(Ps + NW * WM * BN); // NW*WM*D
    float *alpha_sh = Osh + NW * WM * D;       // NW*WM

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

    // 3. 初始化 O fragment、m、l
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag[4];
    for (int n = 0; n < 4; n++)
        wmma::fill_fragment(o_frag[n], 0.0f);
    float m = -INFINITY;
    float l = 0.0f;
    __syncthreads();

    int key_base = (block_row / S) * S;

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

        // 4a. S = Q @ K^T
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
        __syncwarp();

        // 4b. online softmax（每 lane 一行），P 转 f16 存 Ps
        if (lane < WM)
        {
            int r = lane;
            float mx = -INFINITY;
            for (int j = 0; j < BN; j++)
                mx = fmaxf(mx, Ss[(warp * WM + r) * BN + j]);
            float m_new = fmaxf(m, mx);
            float alpha = expf(m - m_new);
            alpha_sh[warp * WM + r] = alpha;
            float l_new = 0.0f;
            for (int j = 0; j < BN; j++)
            {
                float p = expf(Ss[(warp * WM + r) * BN + j] * scale - m_new);
                Ps[(warp * WM + r) * BN + j] = __float2half(p);
                l_new += p;
            }
            l = alpha * l + l_new;
            m = m_new;
        }
        __syncwarp();

        // 4c. rescale O：store -> 按行乘 alpha -> load 回
        for (int n = 0; n < 4; n++)
            wmma::store_matrix_sync(&Osh[warp * WM * D + n * 16], o_frag[n], D, wmma::mem_row_major);
        __syncwarp();
        if (lane < WM)
        {
            int r = lane;
            float a = alpha_sh[warp * WM + r];
            for (int d = 0; d < D; d++)
                Osh[(warp * WM + r) * D + d] *= a;
        }
        __syncwarp();
        for (int n = 0; n < 4; n++)
            wmma::load_matrix_sync(o_frag[n], &Osh[warp * WM * D + n * 16], D, wmma::mem_row_major);
        __syncwarp();

        // 4d. O += P @ V
        for (int k = 0; k < 4; k++)
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> p_frag;
            wmma::load_matrix_sync(p_frag, &Ps[warp * WM * BN + k * 16], BN);
            for (int d = 0; d < 4; d++)
            {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> v_frag;
                wmma::load_matrix_sync(v_frag, &Vs[k * 16 * D + d * 16], D);
                wmma::mma_sync(o_frag[d], p_frag, v_frag, o_frag[d]);
            }
        }
        __syncthreads();
    }

    // 5. O /= l，store
    for (int n = 0; n < 4; n++)
        wmma::store_matrix_sync(&Osh[warp * WM * D + n * 16], o_frag[n], D, wmma::mem_row_major);
    __syncwarp();
    if (lane < WM)
    {
        int r = lane;
        int row = block_row + warp * WM + r;
        if (row < M)
        {
            for (int d = 0; d < D; d++)
                O[(size_t)row * D + d] = __float2half(Osh[(warp * WM + r) * D + d] / l);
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
    size_t smem = (size_t)(BM + 2 * BN) * D * sizeof(half) +
                  (size_t)NW * WM * (BN * sizeof(float) + BN * sizeof(half) + D * sizeof(float) + sizeof(float));

    cudaFuncSetAttribute(flash_attn_v2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);

    for (int w = 0; w < 5; w++)
        flash_attn_v2<<<grid, BLOCK, smem>>>(dQ, dK, dV, dO, M, S, scale);
    cudaDeviceSynchronize();
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        printf("KERNEL ERR: %s\n", cudaGetErrorString(err));

    cudaEvent_t s, e;
    cudaEventCreate(&s);
    cudaEventCreate(&e);
    cudaEventRecord(s);
    for (int w = 0; w < 20; w++)
        flash_attn_v2<<<grid, BLOCK, smem>>>(dQ, dK, dV, dO, M, S, scale);
    cudaEventRecord(e);
    cudaEventSynchronize(e);
    float t;
    cudaEventElapsedTime(&t, s, e);
    printf("GPU v2: %.3f ms (20 reps, avg)\n", t / 20.0);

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