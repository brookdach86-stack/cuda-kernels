// @Author: Wain (brookdach86-stack@users.noreply.github.com)
// @GitHub: https://github.com/brookdach86-stack
// @Note: FlashAttention CUDA v0 —— 每线程一行 query + K/V 分块进 shared + online softmax
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

#define D 64      // head_dim
#define BN 64     // K/V 块大小
#define BLOCK 256 // 每 block 线程数

__global__ void flash_attn_v0(const float *Q, const float *K, const float *V,
                              float *O, int M, int S, float scale)
{
    __shared__ float Ks[BN][D];
    __shared__ float Vs[BN][D];

    int row = blockIdx.x * BLOCK + threadIdx.x;
    if (row >= M)
        return;

    int key_base = (row / S) * S; // 该 query 行所属 (b,h) 的 key 起始行
    const float *qrow = Q + (size_t)row * D;

    float q[D];
    for (int d = 0; d < D; d++)
        q[d] = qrow[d];

    float m = -INFINITY;
    float l = 0.0f;
    float o[D];
    for (int d = 0; d < D; d++)
        o[d] = 0.0f;

    for (int n0 = 0; n0 < S; n0 += BN)
    {
        // 合作加载 K/V 块进 shared
        for (int i = threadIdx.x; i < BN * D; i += BLOCK)
        {
            int r = i / D, c = i % D;
            int gn = key_base + n0 + r;
            int valid = (n0 + r < S);
            Ks[r][c] = valid ? K[(size_t)gn * D + c] : 0.0f;
            Vs[r][c] = valid ? V[(size_t)gn * D + c] : 0.0f;
        }
        __syncthreads();

        int bn = (S - n0 < BN) ? (S - n0) : BN;

        // 第一遍：找当前块的行 max
        float m_new = m;
        for (int j = 0; j < bn; j++)
        {
            float s = 0.0f;
            for (int k = 0; k < D; k++)
                s += q[k] * Ks[j][k];
            s *= scale;
            if (s > m_new)
                m_new = s;
        }

        // 第二遍：rescale + 累加
        float alpha = expf(m - m_new);
        for (int d = 0; d < D; d++)
            o[d] *= alpha;
        float l_new = 0.0f;
        for (int j = 0; j < bn; j++)
        {
            float s = 0.0f;
            for (int k = 0; k < D; k++)
                s += q[k] * Ks[j][k];
            float p = expf(s * scale - m_new);
            l_new += p;
            for (int d = 0; d < D; d++)
                o[d] += p * Vs[j][d];
        }
        l = alpha * l + l_new;
        m = m_new;
        __syncthreads();
    }

    for (int d = 0; d < D; d++)
        o[d] /= l;
    float *orow = O + (size_t)row * D;
    for (int d = 0; d < D; d++)
        orow[d] = o[d];
}

void cpu_attention(const float *Q, const float *K, const float *V, float *O,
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
                s += Q[row * D + d] * K[(key_base + n) * D + d];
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
                s += Q[row * D + d] * K[(key_base + n) * D + d];
            float p = expf(s * scale - m);
            l += p;
            for (int d = 0; d < D; d++)
                o[d] += p * V[(key_base + n) * D + d];
        }
        for (int d = 0; d < D; d++)
            O[row * D + d] = o[d] / l;
    }
}

int check(const float *g, const float *c, int n, float eps)
{
    float max_diff = 0.0f;
    for (int i = 0; i < n; i++)
    {
        float d = fabsf(g[i] - c[i]);
        if (d > max_diff)
            max_diff = d;
    }
    printf("max|gpu-cpu| = %e\n", max_diff);
    return max_diff < eps;
}

int main()
{
    int B = 1, H = 4, S = 256;
    int M = B * H * S; // 总 query 行
    int N = M * D;     // 总元素
    float scale = 1.0f / sqrtf((float)D);

    float *Q = (float *)malloc(N * sizeof(float));
    float *K = (float *)malloc(N * sizeof(float));
    float *V = (float *)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++)
    {
        Q[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.1f;
        K[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.1f;
        V[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.1f;
    }

    float *dQ, *dK, *dV, *dO;
    cudaMalloc(&dQ, N * sizeof(float));
    cudaMalloc(&dK, N * sizeof(float));
    cudaMalloc(&dV, N * sizeof(float));
    cudaMalloc(&dO, N * sizeof(float));
    cudaMemcpy(dQ, Q, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dK, K, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dV, V, N * sizeof(float), cudaMemcpyHostToDevice);

    int grid = (M + BLOCK - 1) / BLOCK;

    for (int w = 0; w < 5; w++)
        flash_attn_v0<<<grid, BLOCK>>>(dQ, dK, dV, dO, M, S, scale);
    cudaDeviceSynchronize();
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        printf("KERNEL ERR: %s\n", cudaGetErrorString(err));

    cudaEvent_t s, e;
    cudaEventCreate(&s);
    cudaEventCreate(&e);
    cudaEventRecord(s);
    for (int w = 0; w < 20; w++)
        flash_attn_v0<<<grid, BLOCK>>>(dQ, dK, dV, dO, M, S, scale);
    cudaEventRecord(e);
    cudaEventSynchronize(e);
    float t;
    cudaEventElapsedTime(&t, s, e);
    printf("GPU: %.3f ms (20 reps, avg)\n", t / 20.0);

    float *gpuO = (float *)malloc(N * sizeof(float));
    cudaMemcpy(gpuO, dO, N * sizeof(float), cudaMemcpyDeviceToHost);
    float *cpuO = (float *)malloc(N * sizeof(float));
    cpu_attention(Q, K, V, cpuO, M, S, scale);
    printf(check(gpuO, cpuO, N, 1e-3f) ? "PASS\n" : "FAIL\n");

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